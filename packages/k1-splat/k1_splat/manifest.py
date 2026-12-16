"""Shared dataset manifest records and PyAV video decoder for `k1-splat` adapters."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np
from jaxtyping import UInt8, UInt16
from serde import field, serde

from k1_splat.config import CameraCalibConfig


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Frame:
    """Single synchronized RGB-D frame entry in a `k1-splat` dataset manifest."""

    frame_id: int
    """Zero-based index in the source camera stream."""
    seq_index: int
    """Position in timestamp order across selected train and holdout frames."""
    timestamp_ns: int
    """Capture timestamp in nanoseconds."""
    split: Literal["train", "holdout"]
    """Only training frames contribute to the map."""
    image_path: str
    """Left camera PNG path relative to the dataset directory."""
    depth_path: str
    """Metric depth PNG in millimeters, or zero placeholder for unseen holdouts."""
    world_T_cam: list[float]
    """Row-major 4x4 left camera pose (`camera -> world`, RDF convention)."""
    pose_source: str
    """Pose provenance identifier."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Manifest:
    """Top-level `manifest.json` consumed by the Rust `k1-splat` trainer."""

    dataset: str
    """Dataset or recording segment identifier."""
    camera: CameraCalibConfig = field(flatten=True)
    """Left camera intrinsics and distortion model."""
    baseline_m: float
    """Stereo baseline between optical centers in meters."""
    pose_source: str
    """Pose provenance identifier."""
    depth_source: str
    """Depth estimation or decoding source."""
    num_train: int
    """Number of training keyframes."""
    num_holdout: int
    """Number of strictly unseen evaluation views."""
    frames: list[Frame]
    """Time-ordered frame records."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class ExoegoPrepMeta:
    """Summary metadata written alongside an adapted `exoego:v2` dataset."""

    rrd_path: str
    """Source `.rrd` recording path."""
    dataset: str
    """Dataset identifier derived from the recording stem."""
    width: int
    """Left image width in pixels."""
    height: int
    """Left image height in pixels."""
    fx: float
    """Left horizontal focal length in pixels."""
    baseline_mm: float
    """Stereo baseline in millimeters."""
    duration_s: float
    """Duration spanned by matched frames in seconds."""
    total_decoded_frames: int
    """Total decoded left RGB frames."""
    num_train: int
    """Selected training keyframes."""
    num_holdout: int
    """Selected unseen holdout views."""
    depth_source: Literal["las2s", "logged"]
    """Depth source used for training keyframes."""
    mean_depth_valid_pct: float
    """Mean percentage of valid depth pixels across training keyframes."""


def decode_video_samples(
    samples: Iterable[bytes],
    codec_name: str,
    pixel_format: Literal["rgb24", "bgr24", "gray16le"],
    thread_count: int = 4,
) -> Iterator[UInt8[np.ndarray, "h w 3"] | UInt16[np.ndarray, "h w"]]:
    """Decode raw compressed video packets in presentation order via PyAV."""
    import av
    from av.video.codeccontext import VideoCodecContext

    codec: av.CodecContext = av.CodecContext.create(codec_name, "r")
    if not isinstance(codec, VideoCodecContext):
        raise ValueError(f"Expected a video decoder for codec {codec_name!r}")
    codec.thread_count = thread_count
    for raw in samples:
        for frame in codec.decode(av.Packet(raw)):
            arr: UInt8[np.ndarray, "h w 3"] | UInt16[np.ndarray, "h w"] = frame.to_ndarray(format=pixel_format)
            yield arr
    for frame in codec.decode(None):
        arr_flush: UInt8[np.ndarray, "h w 3"] | UInt16[np.ndarray, "h w"] = frame.to_ndarray(format=pixel_format)
        yield arr_flush
