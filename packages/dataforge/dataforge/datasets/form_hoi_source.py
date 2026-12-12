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
DEPTH_SCALE: int = 2


def camera_name(view: str) -> str:
    return f"{view}_stereo_camera_left"


@serde(type_check=coerce)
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


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class EdexCamera:
    intrinsics: EdexIntrinsics
    transform: Float64[ndarray, "3 4"]

    def __post_init__(self) -> None:
        if self.transform.shape != (3, 4):
            raise ValueError("an edex transform is 3x4")


@serde(type_check=coerce)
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

    def pinhole(self, *, scale: int = 1, name: str | None = None) -> PinholeParameters:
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
        cameras.append(FormHoiCamera(view, index, edex_index, np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]), *cam.intrinsics.resolution, world_T_cam))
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


def read_episode(root: Path) -> FormHoiEpisode:
    """Validate one extracted episode: frame counts agree and every required stream exists."""
    # BaseLoader keeps scalars as written: YAML 1.1 turns unquoted ``person.id: 003`` into octal 3 and dates into datetimes.
    metadata: HoiMetadata = decode_values(HoiMetadata, yaml.load((root / "hoi_metadata.yaml").read_text(), Loader=yaml.BaseLoader), source=root / "hoi_metadata.yaml")
    if metadata.session_id != root.name:
        raise ValueError(f"{root}: session_id {metadata.session_id!r} is not the directory name")
    poses: ndarray = np.load(root / "poses.npy", allow_pickle=False)
    valid: ndarray = np.load(root / "pose_valid_mask.npy", allow_pickle=False)
    if poses.shape != (metadata.frame_count, 4, 4) or valid.shape != (metadata.frame_count,):
        raise ValueError(f"{root}: poses {poses.shape} / pose_valid_mask {valid.shape} disagree with frame_count={metadata.frame_count}")
    segments: list[FailureSegment] = decode(list[FailureSegment], (root / "failure_segments.json").read_text(), source=str(root / "failure_segments.json"))
    if any(seg.end_frame > metadata.frame_count for seg in segments):
        raise ValueError(f"{root}: a failure segment ends after frame_count={metadata.frame_count}")
    plane: GroundPlane = decode(GroundPlane, (root / "ground_plane.json").read_text(), source=str(root / "ground_plane.json"))
    episode: FormHoiEpisode = FormHoiEpisode(root, metadata, read_cameras(root / "edex"), poses.astype(np.float64), valid.astype(bool), tuple(segments), plane)
    required: list[Path] = [episode.object_mesh_path, episode.soma_params_path, episode.mhr_params_path, episode.mhr_mesh_path]
    for view in VIEWS:
        required += [episode.video_path(view), episode.human_mask_path(view), episode.object_mask_path(view), episode.depth_video_path(view), episode.depth_sidecar_path(view)]
    if missing := [str(p.relative_to(root)) for p in required if not p.is_file()]:
        raise FileNotFoundError(f"{root}: missing {missing}")
    return episode
