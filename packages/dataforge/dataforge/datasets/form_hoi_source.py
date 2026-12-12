"""Typed FORM-HOI episode boundary: calibration (``edex``), metadata, poses, quality flags, floor plane and stream paths."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from jaxtyping import Bool, Float64, Int64
from numpy import ndarray
from serde import coerce, serde
from simplecv.camera_parameters import Extrinsics, Intrinsics, PinholeParameters

from dataforge.clocks import frame_times
from dataforge.records import decode, decode_values

FRAME_RATE: int = 30
VIEWS: tuple[str, ...] = ("front", "back", "left", "right")
CLOCK_SOURCE: str = "no per-frame timestamps shipped; frame index at the 30 Hz of every stream (videos, depth sidecar frame_pts in ms)"
SOURCE_REPO: str = "nvidia/form-hoi"
SOURCE_REVISION: str = "46e25c0583db24d3d95e01a126170e8032f84bf5"
DEPTH_SCALE: Literal[2] = 2


def camera_name(view: str) -> str:
    return f"{view}_stereo_camera_left"


def _check_rotation(rot: Float64[ndarray, "*batch 3 3"], what: str) -> None:
    ident: Float64[ndarray, "3 3"] = np.eye(3, dtype=np.float64)
    if not np.allclose(rot @ np.swapaxes(rot, -1, -2), ident, atol=1e-4) or not np.all(np.linalg.det(rot) > 0.99):
        raise ValueError(f"{what}: rotation is not proper orthonormal")


@serde
@dataclass(frozen=True, slots=True)
class EdexIntrinsics:
    distortion_model: Literal["pinhole"]
    distortion_params: list[float]
    focal: tuple[float, float]
    principal: tuple[float, float]
    resolution: tuple[int, int]

    def __post_init__(self) -> None:
        if self.distortion_params:
            raise ValueError(f"a pinhole edex camera has no distortion terms; got {self.distortion_params}")
        w, h = self.resolution
        if not all(np.isfinite(v) and v > 0 for v in self.focal) or not all(np.isfinite(v) for v in self.principal):
            raise ValueError(f"invalid edex intrinsics: focal={self.focal}, principal={self.principal}")
        if w <= 0 or h <= 0 or w % DEPTH_SCALE != 0 or h % DEPTH_SCALE != 0:
            raise ValueError(f"edex resolution {self.resolution} must be positive and divisible by {DEPTH_SCALE}")


@serde
@dataclass(frozen=True, slots=True)
class EdexCamera:
    intrinsics: EdexIntrinsics
    transform: Float64[ndarray, "3 4"]

    def __post_init__(self) -> None:
        if self.transform.shape != (3, 4) or not np.isfinite(self.transform).all():
            raise ValueError("an edex transform must be finite and 3x4")
        _check_rotation(self.transform[:, :3], "edex transform")


@serde
@dataclass(frozen=True, slots=True)
class EdexRig:
    cameras: list[EdexCamera]


@serde
@dataclass(frozen=True, slots=True)
class EdexSequence:
    sequence: list[str]


@serde
@dataclass(frozen=True, slots=True)
class FailureSegment:
    id: str
    failure_category: str
    reason: str
    start_frame: int
    end_frame: int

    def __post_init__(self) -> None:
        if not 0 <= self.start_frame < self.end_frame:
            raise ValueError(f"{self.id}: failure interval [{self.start_frame}, {self.end_frame}) is empty or negative")


@serde
@dataclass(frozen=True, slots=True)
class FootPlaneStats:
    median: float


@serde
@dataclass(frozen=True, slots=True)
class GroundPlane:
    plane: tuple[float, float, float, float]
    foot_plane_dist_stats: FootPlaneStats

    def __post_init__(self) -> None:
        if not np.isfinite(self.plane).all() or not np.isfinite(self.foot_plane_dist_stats.median):
            raise ValueError(f"non-finite ground plane or stats: {self}")
        if float(np.linalg.norm(self.plane[:3])) <= 1e-6:
            raise ValueError(f"degenerate ground plane normal: {self.plane[:3]}")


@serde
@dataclass(frozen=True, slots=True)
class HoiObject:
    id: str
    prompt: str


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class HoiPerson:
    id: str


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class HoiMetadata:
    action_desc: str
    calib_seq_name: str
    object: HoiObject
    person: HoiPerson
    rig_name: str
    session_id: str
    frame_count: int
    record_datetime: str | None = None

    def __post_init__(self) -> None:
        if self.frame_count <= 0:
            raise ValueError(f"{self.session_id}: frame_count must be positive, got {self.frame_count}")


@dataclass(frozen=True, slots=True)
class FormHoiCamera:
    view: str
    rig: int
    edex_index: int
    K: Float64[ndarray, "3 3"]
    width: int
    height: int
    world_T_cam: Float64[ndarray, "4 4"]

    @property
    def name(self) -> str:
        return camera_name(self.view)

    @property
    def cam_T_world(self) -> Float64[ndarray, "4 4"]:
        return np.linalg.inv(self.world_T_cam)

    @property
    def depth_K(self) -> Float64[ndarray, "3 3"]:
        scaled: Float64[ndarray, "3 3"] = self.K.copy()
        scaled[:2, :2] /= DEPTH_SCALE
        scaled[:2, 2] = (scaled[:2, 2] + 0.5) / DEPTH_SCALE - 0.5  # half-res OpenCV pixel centres
        return scaled

    def pinhole(self, *, scale: Literal[1, 2] = 1, name: str | None = None) -> PinholeParameters:
        if scale not in (1, 2):
            raise ValueError(f"unsupported camera scale {scale}; expected 1 or 2")
        return PinholeParameters(
            name=name or self.name,
            extrinsics=Extrinsics(world_R_cam=self.world_T_cam[:3, :3], world_t_cam=self.world_T_cam[:3, 3]),
            intrinsics=Intrinsics.from_k_matrix(
                camera_conventions="RDF", k_matrix=self.K if scale == 1 else self.depth_K, width=self.width // scale, height=self.height // scale
            ),
        )


def read_cameras(path: Path) -> tuple[FormHoiCamera, ...]:
    """Identify the four released views by the edex file's own camera list, never by position."""
    rig, order = decode(tuple[EdexRig, EdexSequence], path.read_text(), source=str(path))
    names: list[str] = ["_".join(p.split("/")[1:3]) for p in order.sequence]
    if len(names) != len(rig.cameras):
        raise ValueError(f"{path}: {len(rig.cameras)} cameras but {len(names)} names")
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicate camera names in {names}")
    cameras: list[FormHoiCamera] = []
    for index, view in enumerate(VIEWS):
        stem: str = camera_name(view)
        if stem not in names:
            raise ValueError(f"{path}: no {stem} among {names}")
        edex_index: int = names.index(stem)
        cam: EdexCamera = rig.cameras[edex_index]
        world_T_cam: Float64[ndarray, "4 4"] = np.eye(4)
        world_T_cam[:3] = cam.transform
        (fx, fy), (cx, cy) = cam.intrinsics.focal, cam.intrinsics.principal
        k_matrix: Float64[ndarray, "3 3"] = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
        cameras.append(FormHoiCamera(view, index, edex_index, k_matrix, *cam.intrinsics.resolution, world_T_cam))
    if not np.allclose(cameras[0].world_T_cam, np.eye(4)):
        raise ValueError(f"{path}: the front camera is not the world frame (its transform is not the identity)")
    return tuple(cameras)


@dataclass(frozen=True, slots=True)
class FormHoiEpisode:
    root: Path
    metadata: HoiMetadata
    cameras: tuple[FormHoiCamera, ...]
    object_poses: Float64[ndarray, "n 4 4"]
    pose_valid: Bool[ndarray, "n"]
    failure_segments: tuple[FailureSegment, ...]
    ground_plane: GroundPlane

    @property
    def sequence_id(self) -> str:
        return self.root.name

    @property
    def count(self) -> int:
        return self.metadata.frame_count

    @property
    def frame_indices(self) -> Int64[ndarray, "n"]:
        return np.arange(self.count, dtype=np.int64)

    @property
    def times_ns(self) -> Int64[ndarray, "n"]:
        return frame_times(self.frame_indices, FRAME_RATE)

    @property
    def object_mesh_path(self) -> Path:
        return self.root / "object_mesh" / "output_aligned.glb"

    @property
    def soma_params_path(self) -> Path:
        return self.root / "soma_params.npz"

    @property
    def mhr_params_path(self) -> Path:
        return self.root / "mhr_params_mv.pt"

    @property
    def mhr_mesh_path(self) -> Path:
        return self.root / "mhr_mesh_mv.pt"

    def video_path(self, view: str) -> Path:
        return self.root / "videos" / f"{camera_name(view)}.mp4"

    def depth_sidecar_path(self, view: str) -> Path:
        return self.root / "depth" / f"{camera_name(view)}.h5"

    def human_mask_path(self, view: str) -> Path:
        return self.root / "human_masks" / f"{camera_name(view)}.h5"

    def object_mask_path(self, view: str) -> Path:
        return self.root / "object_masks" / f"{camera_name(view)}.h5"

    def depth_video_path(self, view: str) -> Path:
        found: list[Path] = sorted((self.root / "depth").glob(f"{camera_name(view)}.ffv1.*.mkv"))
        if len(found) != 1:
            raise FileNotFoundError(f"{self.root}/depth: expected one {camera_name(view)}.ffv1.*.mkv, found {len(found)}")
        return found[0]

    def failure_mask(self) -> Bool[ndarray, "n"]:
        flagged: Bool[ndarray, "n"] = np.zeros(self.count, dtype=bool)
        for seg in self.failure_segments:
            flagged[seg.start_frame : seg.end_frame] = True
        return flagged


RELEASE_FILES: tuple[str, ...] = (
    "hoi_metadata.yaml", "edex", "poses.npy", "pose_valid_mask.npy", "failure_segments.json", "ground_plane.json",
    "soma_params.npz", "mhr_params_mv.pt", "mhr_mesh_mv.pt", "object_mesh/output_aligned.glb",
)


def episode_files(root: Path, *, require_depth_mkv: bool = False) -> list[Path]:
    """Known release files for one FORM-HOI episode directory."""
    files: list[Path] = [root / name for name in RELEASE_FILES]
    for view in VIEWS:
        cam: str = camera_name(view)
        files += [root / f"videos/{cam}.mp4", root / f"human_masks/{cam}.h5", root / f"object_masks/{cam}.h5", root / f"depth/{cam}.h5"]
        mkvs: list[Path] = sorted((root / "depth").glob(f"{cam}.ffv1.*.mkv"))
        if require_depth_mkv and len(mkvs) != 1:
            raise FileNotFoundError(f"{root}/depth: expected one {cam}.ffv1.*.mkv, found {len(mkvs)}")
        files += mkvs
    return files


def read_episode(root: Path) -> FormHoiEpisode:
    """Validate one extracted episode: frame counts agree and every required stream exists."""
    # BaseLoader keeps scalars as written: YAML 1.1 turns unquoted ``person.id: 003`` into octal 3 and dates into datetimes.
    meta_path: Path = root / "hoi_metadata.yaml"
    metadata: HoiMetadata = decode_values(HoiMetadata, yaml.load(meta_path.read_text(), Loader=yaml.BaseLoader), source=meta_path)
    if metadata.session_id != root.name:
        raise ValueError(f"{root}: session_id {metadata.session_id!r} is not the directory name")
    poses: ndarray = np.load(root / "poses.npy", allow_pickle=False)
    valid: ndarray = np.load(root / "pose_valid_mask.npy", allow_pickle=False)
    if poses.shape != (metadata.frame_count, 4, 4) or valid.shape != (metadata.frame_count,):
        raise ValueError(f"{root}: poses {poses.shape} / pose_valid_mask {valid.shape} disagree with frame_count={metadata.frame_count}")
    if not np.issubdtype(poses.dtype, np.floating):
        raise ValueError(f"{root}: poses.npy must be floating-point, got {poses.dtype}")
    if valid.dtype == np.bool_:
        pose_valid: Bool[ndarray, "n"] = valid
    elif np.issubdtype(valid.dtype, np.integer) and np.isin(valid, (0, 1)).all():
        pose_valid = valid.astype(bool)
    else:
        raise ValueError(f"{root}: pose_valid_mask.npy must be bool or 0/1 integer, got {valid.dtype}")
    poses_f64: Float64[ndarray, "n 4 4"] = poses.astype(np.float64)
    if pose_valid.any():
        valid_poses: Float64[ndarray, "m 4 4"] = poses_f64[pose_valid]
        if not np.isfinite(valid_poses).all() or not np.allclose(valid_poses[:, 3], [0.0, 0.0, 0.0, 1.0], atol=1e-5):
            raise ValueError(f"{root}: valid object poses contain non-finite entries or invalid homogeneous row")
        _check_rotation(valid_poses[:, :3, :3], f"{root}: valid object poses")
    seg_path: Path = root / "failure_segments.json"
    segments: list[FailureSegment] = decode(list[FailureSegment], seg_path.read_text(), source=str(seg_path))
    if any(seg.end_frame > metadata.frame_count for seg in segments):
        raise ValueError(f"{root}: a failure segment ends after frame_count={metadata.frame_count}")
    plane_path: Path = root / "ground_plane.json"
    plane: GroundPlane = decode(GroundPlane, plane_path.read_text(), source=str(plane_path))
    episode: FormHoiEpisode = FormHoiEpisode(root, metadata, read_cameras(root / "edex"), poses_f64, pose_valid, tuple(segments), plane)
    if missing := [str(p.relative_to(root)) for p in episode_files(root, require_depth_mkv=True) if not p.is_file()]:
        raise FileNotFoundError(f"{root}: missing {missing}")
    return episode
