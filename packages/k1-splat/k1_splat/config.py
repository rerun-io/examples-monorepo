"""Strict configuration and run records shared with K1 experiments."""

from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path
from typing import Literal

from serde import SerdeError, serde
from serde.json import JsonDeserializer, from_json


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class ThermalBudgetSpec:
    """Splat budget for a single GPU window."""

    max_duty_cycle: float = 0.20
    """Fraction of wall time available to splatting."""
    max_gaussians: int = 25_000
    """Maximum live Gaussian count."""
    window_ms: int = 1000
    """Nominal period including cooldown."""

    def __post_init__(self) -> None:
        if not 0.0 < self.max_duty_cycle <= 1.0 or min(self.max_gaussians, self.window_ms) <= 0:
            raise ValueError("Expected duty in (0, 1] and positive count and window")


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class SplatTrainConfig:
    """Requested training work before thermal limits."""

    steps_per_keyframe: int = 10
    """Maximum optimizer steps per keyframe."""
    thermal: ThermalBudgetSpec = ThermalBudgetSpec()
    """Limits shared across all keyframes."""

    def __post_init__(self) -> None:
        if self.steps_per_keyframe <= 0:
            raise ValueError("Expected positive steps per keyframe")


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class CameraCalibConfig:
    """Camera intrinsics in the dataset manifest convention."""

    camera_model: Literal["pinhole", "kb4", "rt8"]
    """Lens model."""
    width: int
    """Image columns."""
    height: int
    """Image rows."""
    fx: float
    """Horizontal focal length in pixels."""
    fy: float
    """Vertical focal length in pixels."""
    cx: float
    """Principal point column."""
    cy: float
    """Principal point row."""
    dist: tuple[float, ...] = ()
    """OpenCV order, RT8 uses k1, k2, p1, p2, k3, k4, k5, k6."""

    def __post_init__(self) -> None:
        if len(self.dist) != {"pinhole": 0, "kb4": 4, "rt8": 8}[self.camera_model]:
            raise ValueError(f"Wrong coefficient count for {self.camera_model}")
        if min(self.width, self.height, self.fx, self.fy) <= 0 or not all(map(isfinite, (self.fx, self.fy, self.cx, self.cy, *self.dist))):
            raise ValueError("Expected finite intrinsics with positive image size and focal lengths")

    @property
    def brush_dist(self) -> tuple[float, ...]:
        """Brush places both tangential terms after all six radial terms."""
        if self.camera_model == "rt8":
            return self.dist[:2] + self.dist[4:] + self.dist[2:4]
        return self.dist


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class RunMetricsReport:
    """One entry in results/runs.json."""

    machine: str
    """Proxy host identifier."""
    input: str
    """Dataset identifier."""
    poses: str
    """Pose source."""
    depth: str
    """Depth source."""
    frames: int
    """Processed frames."""
    gaussians: int
    """Live Gaussian count."""
    train_ms_per_step: float
    """Measured time per optimizer step."""
    map_fps: float
    """Mapping frames per second."""
    psnr: float | None
    """Holdout PSNR in dB."""
    ssim: float | None
    """Holdout structural similarity."""
    lpips: float | None
    """Holdout perceptual distance."""
    holdout_frames: int
    """Number of frames reserved for evaluation."""
    commit: str
    """Source revision."""

    def __post_init__(self) -> None:
        if min(self.frames, self.gaussians, self.holdout_frames) < 0 or self.train_ms_per_step <= 0 or self.map_fps < 0:
            raise ValueError("Expected nonnegative counts and rate, and positive step latency")
        if any(x is not None and not isfinite(x) for x in (self.train_ms_per_step, self.map_fps, self.psnr, self.ssim, self.lpips)):
            raise ValueError("Use null for missing scores")


class _RunsJson(JsonDeserializer):
    """Pyserde otherwise accepts an empty object as a list and omits nullable fields."""

    @classmethod
    def deserialize(cls, data: str | bytes, **opts: object) -> list[object]:
        rows: object = super(cls, cls).deserialize(data, **opts)
        if not isinstance(rows, list):
            raise ValueError("Expected a JSON array of run records")
        required: set[str] = {field.name for field in fields(RunMetricsReport)}
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or not required.issubset(row):
                raise ValueError(f"Incomplete run record at index {index}")
        return rows


def load_runs(path: Path) -> list[RunMetricsReport]:
    """Validate each record in a runs.json array."""
    try:
        return from_json(list[RunMetricsReport], path.read_text(), de=_RunsJson)
    except (SerdeError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
