"""Typed pyserde records for ViewNeXt cameras payloads, HTTP API responses, and run summaries."""

from dataclasses import field

from serde import serde


@serde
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


@serde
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


@serde
class CameraTargets:
    """Container for target trajectories."""

    path: TargetPath
    """Primary camera path."""


@serde
class KeyframePose:
    """Authoring keyframe camera pose and vertical field of view."""

    c2w: list[list[float]]
    """4x4 OpenCV camera-to-world pose."""
    vfov: float
    """Vertical field of view in degrees."""


@serde
class CamerasPayload:
    """Parsed ``cameras.json`` sent to ``/v1/generate`` and saved with outputs."""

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
class GeneratedAsset:
    """Rendered output file descriptor returned by ``/v1/requests/{id}``."""

    url: str
    """Relative download URL on the ViewNeXt server."""
    file_name: str | None = None
    """Optional original filename."""


@serde
class GenerateResult:
    """Response payload from ``/v1/requests/{request_id}``."""

    request_id: str
    """Unique job identifier."""
    status: str
    """Execution status (``IN_PROGRESS``, ``COMPLETED``, or ``FAILED``)."""
    phase: str | None = None
    """Current pipeline stage while in progress."""
    prompt: str | None = None
    """Scene caption used to condition generation."""
    error: str | None = None
    """Error message when status is ``FAILED``."""
    images: list[GeneratedAsset] = field(default_factory=list)
    """Rendered novel view descriptors in image mode."""
    video: GeneratedAsset | None = None
    """Rendered MP4 descriptor in video mode."""
    timings: dict[str, float] = field(default_factory=dict)
    """Per-stage wall timings reported by the server."""


@serde
class RenderSummary:
    """Run metadata saved alongside rendered outputs."""

    template: str
    """Template name used for camera trajectory and conditioning views."""
    mode: str
    """Render mode (``image`` or ``video``)."""
    request_id: str
    """Unique ViewNeXt job identifier."""
    status: str
    """Completion status."""
    wall_s: float
    """End-to-end client wall time in seconds."""
    outputs: list[str]
    """Generated media file paths relative to the output directory."""
