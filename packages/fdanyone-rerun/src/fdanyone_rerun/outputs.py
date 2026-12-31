"""Typed readers for the output directory upstream 4DAnyone writes.

Upstream owns these files (``cameras.json``, ``metadata.json``); we read the fields we use and allow the rest.
"""

import json
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from jaxtyping import Float64
from numpy import ndarray
from serde import SerdeError, serde
from serde.json import from_json


@serde
@dataclass(frozen=True, slots=True)
class CameraRecord:
    """One generated view's OpenCV camera in the canonical human world."""

    camera_id: int
    """View index; the video is ``videos/<camera_id:02d>.mp4``."""
    layer_index: int
    """Pitch ring of the view."""
    pitch: int
    """Ring pitch, degrees; positive is above the subject."""
    yaw: float
    """Yaw on the ring, degrees; 0 faces the person."""
    K: list[list[float]]
    """3x3 pixel intrinsics."""
    camera_to_world: list[list[float]]
    """4x4 pose, OpenCV camera axes (RDF)."""
    image_width: int
    """Video width, pixels."""
    image_height: int
    """Video height, pixels."""
    video: str
    """Generated video, relative to the output directory."""
    skeleton_video: str
    """Pose-conditioning video, relative to the output directory."""

    @property
    def intrinsics(self) -> Float64[ndarray, "3 3"]:
        """``K`` as an array."""
        return np.asarray(self.K, dtype=np.float64)

    @property
    def world_T_cam(self) -> Float64[ndarray, "4 4"]:
        """``camera_to_world`` as an array."""
        return np.asarray(self.camera_to_world, dtype=np.float64)


@serde
@dataclass(frozen=True, slots=True)
class CameraRig:
    """``cameras.json``: the N-camera rig of the generated views."""

    camera_model: str
    """Always ``OPENCV``."""
    cameras: list[CameraRecord]
    """One record per generated view, in view order."""
    front_camera_ids: list[int]
    """Views that face the person."""

    def __post_init__(self) -> None:
        if self.camera_model != "OPENCV":
            raise ValueError(f"expected an OPENCV camera rig, got {self.camera_model}")
        if [camera.camera_id for camera in self.cameras] != list(range(len(self.cameras))):
            raise ValueError("cameras are not in view order")

    def nearest_view(self, yaw_deg: float, pitch_deg: float = 15.0) -> int:
        """The view that looks from closest to ``yaw_deg`` (0 faces the person), then closest to ``pitch_deg``. View 0 is
        the front one only when the first ring starts there."""

        def distance(camera: CameraRecord) -> tuple[float, float]:
            return abs((camera.yaw - yaw_deg + 180.0) % 360.0 - 180.0), abs(camera.pitch - pitch_deg)

        return min(self.cameras, key=distance).camera_id


@serde
@dataclass(frozen=True, slots=True)
class InputRecord:
    """``metadata.json`` ``input``: the canonical clip cut from the input video."""

    filename: str
    """Input video file name."""
    fps: str
    """Canonical clip rate, ``num/den``."""
    start_time_seconds: float
    """Clip start on the input timeline."""
    num_frames: int
    """Canonical clip length (121)."""
    width: int
    """Input width, pixels."""
    height: int
    """Input height, pixels."""

    @property
    def frame_rate(self) -> Fraction:
        """``fps`` as a fraction."""
        return Fraction(self.fps)


@serde
@dataclass(frozen=True, slots=True)
class GenerationRecord:
    """``metadata.json`` ``generation``: what the denoiser ran and how long it took."""

    seed: int
    """Noise seed."""
    attention_backend: str
    """Resolved attention backend (``sageattention``, ``sdpa``, ``flash_attn_3``)."""
    inference_steps: int
    """Denoising steps (4 for Turbo)."""
    elapsed_seconds: dict[str, float]
    """Wall time per generation stage."""
    total_elapsed_seconds: float
    """Wall time of the whole pipeline, from the start of run_pipeline."""
    peak_vram_allocated_bytes: int
    """Peak CUDA memory allocated during generation."""
    peak_vram_reserved_bytes: int
    """Peak CUDA memory reserved during generation."""


@serde
@dataclass(frozen=True, slots=True)
class MotionRecord:
    """``metadata.json`` ``motion``: where the body motion came from."""

    method: str
    """``GVHMR``, or ``external: `` and an external motion file's ``source``."""


@serde
@dataclass(frozen=True, slots=True)
class RunMetadata:
    """``metadata.json``: the fields of upstream's run summary that we read."""

    input: InputRecord
    """The canonical clip."""
    motion: MotionRecord
    """The body motion."""
    generation: GenerationRecord
    """The generation stage."""


def read_camera_rig(output_dir: Path) -> CameraRig:
    """Read ``<output_dir>/cameras.json``."""
    path: Path = output_dir / "cameras.json"
    try:
        return from_json(CameraRig, path.read_text(encoding="utf-8"))
    except (SerdeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"{path}: not a 4DAnyone camera rig: {error}") from error


def read_run_metadata(output_dir: Path) -> RunMetadata:
    """Read ``<output_dir>/metadata.json``."""
    path: Path = output_dir / "metadata.json"
    try:
        return from_json(RunMetadata, path.read_text(encoding="utf-8"))
    except (SerdeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"{path}: not a 4DAnyone run summary: {error}") from error


@serde
@dataclass(frozen=True, slots=True)
class ConditioningCamera:
    """One camera of the skeleton stage's ``cameras.json`` (a target view or an RCP reference)."""

    camera_id: int
    layer_index: int
    pitch_degrees: float
    yaw_degrees: float
    K: list[list[float]]
    camera_to_world: list[list[float]]
    image_width: int
    image_height: int
    skeleton_video: str
    """Its skeleton conditioning video, relative to the conditioning directory."""

    @property
    def yaw(self) -> float:
        """Yaw on the ring, degrees."""
        return self.yaw_degrees

    @property
    def intrinsics(self) -> Float64[ndarray, "3 3"]:
        """``K`` as an array."""
        return np.asarray(self.K, dtype=np.float64)

    @property
    def world_T_cam(self) -> Float64[ndarray, "4 4"]:
        """``camera_to_world`` as an array."""
        return np.asarray(self.camera_to_world, dtype=np.float64)


@serde
@dataclass(frozen=True, slots=True)
class ConditioningRig:
    """The skeleton stage's ``cameras.json``: the planned ring, known before generation starts."""

    cameras: list[ConditioningCamera]
    rcp_cameras: list[ConditioningCamera]
    """The reference (RCP) proposals' cameras; empty when the run has no reference pass."""
    front_camera_ids: list[int]


@serde
@dataclass(frozen=True, slots=True)
class SourceCrop:
    """The fixed crop of the source the model copies the look from, in source pixels."""

    left: int
    top: int
    width: int
    height: int


@serde
@dataclass(frozen=True, slots=True)
class ReferenceVideo:
    """One synchronized input video beside the source."""

    filename: str
    """Input video file name."""
    preview: str
    """What the model sees of it (its crop, half size), relative to the conditioning directory."""


@serde
@dataclass(frozen=True, slots=True)
class ConditioningMetadata:
    """The skeleton stage's ``metadata.json``: the fields we read."""

    fps_num: int
    fps_den: int
    source_crop: SourceCrop
    references: list[ReferenceVideo] = field(default_factory=list)
    """The synchronized input videos beside the source, in input order."""

    @property
    def fps(self) -> Fraction:
        """The clip's frame rate."""
        return Fraction(self.fps_num, self.fps_den)


def read_conditioning(root: Path) -> tuple[ConditioningRig, ConditioningMetadata]:
    """Read the skeleton stage's ``cameras.json`` and ``metadata.json`` in ``root``."""
    rig_path: Path = root / "cameras.json"
    metadata_path: Path = root / "metadata.json"
    try:
        return from_json(ConditioningRig, rig_path.read_text(encoding="utf-8")), from_json(ConditioningMetadata, metadata_path.read_text(encoding="utf-8"))
    except (SerdeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"{root}: not a 4DAnyone conditioning directory: {error}") from error



@runtime_checkable
class CameraGeometry(Protocol):
    """Where a camera sits and what it sees: what the planned ring and the published rig share."""

    @property
    def camera_id(self) -> int: ...
    @property
    def yaw(self) -> float: ...
    @property
    def image_width(self) -> int: ...
    @property
    def image_height(self) -> int: ...
    @property
    def intrinsics(self) -> Float64[ndarray, "3 3"]: ...
    @property
    def world_T_cam(self) -> Float64[ndarray, "4 4"]: ...
