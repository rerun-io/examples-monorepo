"""FORM-HOI dataset adapter: read-only boundary from raw FORM-HOI episodes into simtwin types.

Reuses the exact FORM-HOI conventions documented in `packages/dataforge/docs/form-hoi.md`
without pulling CUDA-only `dataforge` runtime dependencies into the CPU `simtwin` env.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import av
import h5py
import numpy as np
import yaml
from jaxtyping import Bool, Float32, Float64, Int64, UInt8, UInt16
from numpy import ndarray
from serde import SerdeError, coerce, serde
from serde.json import from_json

from simtwin.coords import RoomFrame, build_room_frame
from simtwin.paths import DEFAULT_FORM_HOI_RAW_ROOT
from simtwin.types import CameraSpec

VIEWS: tuple[str, ...] = ("front", "back", "left", "right")
FRAME_RATE: int = 30
DEPTH_SCALE: int = 2


def camera_stem(view: str) -> str:
    """Return the FORM-HOI filename stem for one view."""
    return f"{view}_stereo_camera_left"


@serde
@dataclass(frozen=True, slots=True)
class _EdexIntrinsics:
    distortion_model: Literal["pinhole"]
    distortion_params: list[float]
    focal: tuple[float, float]
    principal: tuple[float, float]
    resolution: tuple[int, int]


@serde
@dataclass(frozen=True, slots=True)
class _EdexCamera:
    intrinsics: _EdexIntrinsics
    transform: Float64[ndarray, "3 4"]


@serde
@dataclass(frozen=True, slots=True)
class _EdexRig:
    cameras: list[_EdexCamera]


@serde
@dataclass(frozen=True, slots=True)
class _EdexSequence:
    sequence: list[str]


@serde
@dataclass(frozen=True, slots=True)
class _FootPlaneStats:
    median: float


@serde
@dataclass(frozen=True, slots=True)
class _GroundPlane:
    plane: tuple[float, float, float, float]
    foot_plane_dist_stats: _FootPlaneStats


@serde
@dataclass(frozen=True, slots=True)
class _HoiObject:
    id: str
    prompt: str


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class _HoiPerson:
    id: str


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class FormHoiMetadata:
    """Validated episode metadata from `hoi_metadata.yaml`."""

    action_desc: str
    calib_seq_name: str
    object: _HoiObject
    person: _HoiPerson
    rig_name: str
    session_id: str
    frame_count: int
    record_datetime: str | None = None


@serde
@dataclass(frozen=True, slots=True)
class FormHoiFailureSegment:
    """One upstream QA failure interval from `failure_segments.json`."""

    id: str
    failure_category: str
    reason: str
    start_frame: int
    end_frame: int


@dataclass(frozen=True, slots=True)
class FormHoiEpisodeData:
    """Read-only typed handle to a single FORM-HOI episode."""

    root: Path
    """Episode directory under dataforge-raw/form-hoi."""
    episode_id: str
    """Episode directory name / session_id."""
    metadata: FormHoiMetadata
    """Parsed episode metadata."""
    cameras: tuple[CameraSpec, ...]
    """Four calibrated static pinhole cameras (front, back, left, right)."""
    room_frame: RoomFrame
    """Canonical Z-up room frame derived from floor plane and cameras."""
    object_poses_world: Float64[ndarray, "n 4 4"]
    """Per-frame 6-DoF handled object poses (world_T_obj)."""
    pose_valid: Bool[ndarray, "n"]
    """Boolean validity flag per frame."""
    failure_segments: tuple[FormHoiFailureSegment, ...]
    """Upstream QA failure intervals."""

    @property
    def frame_count(self) -> int:
        return self.metadata.frame_count

    @property
    def frame_indices(self) -> Int64[ndarray, "n"]:
        return np.arange(self.frame_count, dtype=np.int64)

    @property
    def times_ns(self) -> Int64[ndarray, "n"]:
        """30 Hz duration timestamps in nanoseconds matching dataforge's `video_time`."""
        return (self.frame_indices * 1_000_000_000) // FRAME_RATE

    @property
    def object_id(self) -> str:
        return self.metadata.object.id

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
        return self.root / "videos" / f"{camera_stem(view)}.mp4"

    def depth_mkv_path(self, view: str) -> Path:
        matches: list[Path] = sorted((self.root / "depth").glob(f"{camera_stem(view)}.ffv1.*.mkv"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected 1 depth mkv for {view} in {self.root / 'depth'}, found {len(matches)}")
        return matches[0]

    def human_mask_path(self, view: str) -> Path:
        return self.root / "human_masks" / f"{camera_stem(view)}.h5"

    def object_mask_path(self, view: str) -> Path:
        return self.root / "object_masks" / f"{camera_stem(view)}.h5"

    def camera_by_name(self, view: str) -> CameraSpec:
        for cam in self.cameras:
            if cam.name == view:
                return cam
        raise KeyError(f"Unknown camera view: {view!r}")


def read_form_hoi_cameras(edex_path: Path) -> tuple[CameraSpec, ...]:
    """Parse FORM-HOI `edex` JSON into 4 ordered CameraSpec entries."""
    try:
        rig, order = from_json(tuple[_EdexRig, _EdexSequence], edex_path.read_text(encoding="utf-8"))
    except (SerdeError, ValueError, OSError) as exc:
        raise ValueError(f"Failed to parse edex file {edex_path}: {exc}") from exc
    names: list[str] = ["_".join(p.split("/")[1:3]) for p in order.sequence]
    cameras: list[CameraSpec] = []
    for rig_index, view in enumerate(VIEWS):
        stem: str = camera_stem(view)
        if stem not in names:
            raise ValueError(f"{edex_path}: missing {stem} in {names}")
        idx: int = names.index(stem)
        cam: _EdexCamera = rig.cameras[idx]
        fx, fy = cam.intrinsics.focal
        cx, cy = cam.intrinsics.principal
        width, height = cam.intrinsics.resolution
        K: Float64[ndarray, "3 3"] = np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        world_T_cam: Float64[ndarray, "4 4"] = np.vstack([cam.transform, np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64)])
        cameras.append(
            CameraSpec(
                name=view,
                rig_index=rig_index,
                width=width,
                height=height,
                K=K,
                world_T_cam=world_T_cam,
                depth_scale=DEPTH_SCALE,
            )
        )
    return tuple(cameras)


def read_form_hoi_metadata(episode_dir: Path) -> FormHoiMetadata:
    """Parse `hoi_metadata.yaml` using BaseLoader (preserving zero-padded IDs)."""
    meta_path: Path = episode_dir / "hoi_metadata.yaml"
    try:
        raw_obj: object = yaml.load(meta_path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
        if not isinstance(raw_obj, dict):
            raise ValueError("metadata root is not a mapping")
        from serde import from_dict

        return from_dict(FormHoiMetadata, raw_obj)
    except (SerdeError, ValueError, OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Failed to read metadata {meta_path}: {exc}") from exc


def load_form_hoi_episode(
    episode_id: str,
    raw_root: Path = DEFAULT_FORM_HOI_RAW_ROOT,
) -> FormHoiEpisodeData:
    """Load all static metadata, cameras, room frame, and poses for a FORM-HOI episode."""
    root: Path = raw_root / episode_id
    if not root.is_dir():
        raise FileNotFoundError(f"FORM-HOI episode directory not found: {root}")
    metadata: FormHoiMetadata = read_form_hoi_metadata(root)
    cameras: tuple[CameraSpec, ...] = read_form_hoi_cameras(root / "edex")
    ground_path: Path = root / "ground_plane.json"
    try:
        ground: _GroundPlane = from_json(_GroundPlane, ground_path.read_text(encoding="utf-8"))
        segments: list[FormHoiFailureSegment] = from_json(
            list[FormHoiFailureSegment],
            (root / "failure_segments.json").read_text(encoding="utf-8"),
        )
    except (SerdeError, ValueError, OSError) as exc:
        raise ValueError(f"Failed to read episode JSON files in {root}: {exc}") from exc

    poses: Float64[ndarray, "n 4 4"] = np.load(root / "poses.npy", allow_pickle=False).astype(np.float64)
    pose_valid: Bool[ndarray, "n"] = np.load(root / "pose_valid_mask.npy", allow_pickle=False).astype(bool)
    room_frame: RoomFrame = build_room_frame(ground.plane, cameras)
    return FormHoiEpisodeData(
        root=root,
        episode_id=episode_id,
        metadata=metadata,
        cameras=cameras,
        room_frame=room_frame,
        object_poses_world=poses,
        pose_valid=pose_valid,
        failure_segments=tuple(segments),
    )


def decode_depth_meters(pixels: UInt16[ndarray, "h w"]) -> Float32[ndarray, "h w"]:
    """Decode FORM-HOI gray16le FFV1 depth pixels to Z-depth in metres (0 -> NaN)."""
    with np.errstate(divide="ignore"):
        depth: Float32[ndarray, "h w"] = np.float32(65535.0) / pixels.astype(np.float32) - np.float32(1.0)
    depth[pixels == 0] = np.nan
    return depth


def iter_rgb_frames(
    video_path: Path,
    frame_indices: set[int] | None = None,
) -> Iterator[tuple[int, UInt8[ndarray, "h w 3"]]]:
    """Stream selected (or all) RGB frames from an MP4 video on CPU."""
    max_idx: int = max(frame_indices) if frame_indices else -1
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.thread_count = 2
        for idx, frame in enumerate(container.decode(stream)):
            if frame_indices is not None and idx > max_idx:
                break
            if frame_indices is None or idx in frame_indices:
                rgb: UInt8[ndarray, "h w 3"] = frame.to_ndarray(format="rgb24")
                yield idx, rgb


def iter_depth_frames_m(
    depth_mkv_path: Path,
    frame_indices: set[int] | None = None,
) -> Iterator[tuple[int, Float32[ndarray, "h w"]]]:
    """Stream selected (or all) decoded Z-depth frames (metres) from an FFV1 MKV on CPU."""
    max_idx: int = max(frame_indices) if frame_indices else -1
    with av.open(str(depth_mkv_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.thread_count = 2
        for idx, frame in enumerate(container.decode(stream)):
            if frame_indices is not None and idx > max_idx:
                break
            if frame_indices is None or idx in frame_indices:
                raw: UInt16[ndarray, "h w"] = frame.to_ndarray()
                yield idx, decode_depth_meters(raw)


def read_h5_masks(
    h5_path: Path,
    frame_indices: list[int] | None = None,
) -> dict[int, Bool[ndarray, "h w"]]:
    """Read boolean segmentation masks from a FORM-HOI HDF5 mask file.

    Supports both `(T, H, W)` array datasets and flat `(T, H*W)` / chunked datasets.
    """
    with h5py.File(h5_path, "r") as f:
        ds = f["frames"]
        height: int = int(f.attrs["height"]) if "height" in f.attrs else int(ds.shape[1])
        width: int = int(f.attrs["width"]) if "width" in f.attrs else int(ds.shape[2])
        indices: list[int] = list(range(len(ds))) if frame_indices is None else list(frame_indices)
        out: dict[int, Bool[ndarray, "h w"]] = {}
        for idx in indices:
            arr: ndarray = np.asarray(ds[idx])
            out[idx] = (arr.reshape(height, width) >= 128)
        return out
