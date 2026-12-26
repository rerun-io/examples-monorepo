"""Typed pyserde records: the cameras payload we send, the job the Space returns, and the run summary we write."""

from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

from serde import serde

JobStatus: TypeAlias = Literal["IN_PROGRESS", "COMPLETED", "FAILED"]


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class CameraInput:
    """Single reference view entry inside ``cameras.json``."""

    image: str
    """Relative path of the reference image."""
    name: str
    """Display name of the reference camera."""
    c2w: list[list[float]]
    """OpenCV camera-to-world 4x4 transform (world = first input view)."""
    K: list[list[float]]
    """3x3 pixel intrinsics matrix."""
    width: int
    """Reference image width in pixels."""
    height: int
    """Reference image height in pixels."""
    scale: float | None = None
    """Optional metric scale factor."""
    model: str | None = None
    """Optional geometry estimator identifier."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class TargetPath:
    """Target camera trajectory specification inside ``cameras.json``."""

    kind: str
    """Trajectory kind (typically ``views``)."""
    width: int
    """Target render width in pixels."""
    height: int
    """Target render height in pixels."""
    c2w: list[list[list[float]]]
    """Sequence of 4x4 OpenCV camera-to-world poses."""
    K: list[list[list[float]]]
    """Sequence of 3x3 pixel intrinsics matrices."""
    guide: list[str] = field(default_factory=list)
    """Relative guide image paths per target frame."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class CameraTargets:
    """Container for target trajectories."""

    path: TargetPath
    """Primary camera path."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class KeyframePose:
    """Authoring keyframe camera pose and vertical field of view."""

    c2w: list[list[float]]
    """4x4 OpenCV camera-to-world pose."""
    vfov: float
    """Vertical field of view in degrees."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class CamerasPayload:
    """``cameras.json``: sent to ``/v1/generate`` and saved with the outputs."""

    convention: str
    """Coordinate system and scale description."""
    fps: int
    """Target video frame rate in frames per second."""
    inputs: list[CameraInput]
    """Conditioning input views."""
    targets: CameraTargets
    """Requested novel views or video trajectory."""
    keyframes: list[KeyframePose] = field(default_factory=list)
    """Authored studio keyframes."""


@serde
@dataclass(frozen=True, slots=True)
class GeneratedAsset:
    """A rendered file in the Space's job view."""

    url: str
    """Download URL relative to the server."""
    content_type: str | None = None
    """MIME type the Space reports."""


@serde
@dataclass(frozen=True, slots=True)
class GenerateResult:
    """The Space's job view from ``/v1/generate`` and ``/v1/requests/{request_id}``; fields we do not read are ignored."""

    request_id: str
    """Unique job identifier."""
    status: JobStatus
    """Execution status."""
    phase: str | None = None
    """Current pipeline stage while in progress."""
    prompt: str | None = None
    """Scene caption used to condition generation."""
    error: str | None = None
    """Error message when status is ``FAILED``."""
    images: list[GeneratedAsset] = field(default_factory=list)
    """Rendered novel views in image mode."""
    video: GeneratedAsset | None = None
    """Rendered MP4 in video mode."""
    timings: dict[str, Any] | None = None
    """Per-stage timings reported by the server (nested: a profile and per-window entries)."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class RenderSummary:
    """``summary.json``: run metadata saved beside the rendered outputs."""

    example: str
    """Example name."""
    template: str
    """Studio template the cameras and inputs come from; `photos` for a scene made from photo files."""
    mode: Literal["image", "video"]
    """Render mode."""
    resolution: str
    """Resolution preset."""
    request_id: str
    """ViewNeXt job identifier."""
    status: JobStatus
    """Final job status."""
    wall_s: float
    """End-to-end client wall time in seconds."""
    prompt: str | None
    """Scene caption the server used."""
    error: str | None
    """Error message when status is ``FAILED``."""
    timings: dict[str, Any] | None
    """Per-stage timings reported by the server."""
    geometry: str | None = None
    """The model that placed the input photos; None for a single photo."""
    min_mem_available_gib: float | None = None
    """Lowest host MemAvailable during the run, when sampled."""
    gpu_used_peak_mib: int | None = None
    """Peak GPU memory used during the run, when sampled."""
