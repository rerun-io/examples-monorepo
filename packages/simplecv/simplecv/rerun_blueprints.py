"""Write named Rerun blueprints and frame metric trajectories."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Float64
from numpy import ndarray
from rerun import bindings
from rerun.error_utils import catch_and_log_exceptions
from rerun.recording_stream import RecordingStream

from simplecv.catalog_layers import atomic_write

ELEVATION_RAD: float = float(np.radians(48.0))
NORMALIZED_EYE: tuple[float, float, float] = (0, -float(np.cos(ELEVATION_RAD)), float(np.sin(ELEVATION_RAD)))


@contextmanager
def blueprint_stream(blueprint: rrb.Blueprint, application_id: str, path: Path) -> Iterator[RecordingStream]:
    """Write a blueprint store with no activation command and allow extra blueprint entities."""
    with catch_and_log_exceptions(strict=True), atomic_write(path) as temp_path, RecordingStream._from_native(
        bindings.new_blueprint(application_id=application_id, make_default=False, make_thread_default=False, default_enabled=True)
    ) as stream:
        stream.save(temp_path)
        stream.set_time("blueprint", sequence=0)
        blueprint._log_to_stream(stream)
        yield stream


def save_named_blueprint(blueprint: rrb.Blueprint, application_id: str, path: Path) -> None:
    """Save layout data only, so the catalog decides which blueprint activates."""
    with blueprint_stream(blueprint, application_id, path):
        pass


@dataclass(frozen=True, slots=True)
class TrajectoryFrame:
    """A z-up frame centered on the walk, with one unit of scale equal to its eye distance."""

    center: Float64[ndarray, " 3"]
    world_from_view: Float64[ndarray, "3 3"]

    def transform(self) -> rr.Transform3D:
        """Place a normalized blueprint eye in this recording's world."""
        return rr.Transform3D(translation=self.center, mat3x3=self.world_from_view)

    def eye(self, *, spin_speed: float) -> rrb.EyeControls3D:
        """Express the eye directly in world coordinates."""
        position: Float64[ndarray, " 3"] = self.center + self.world_from_view @ np.asarray(NORMALIZED_EYE)
        return rrb.EyeControls3D(
            kind=rrb.Eye3DKind.Orbital, position=position, look_target=self.center, eye_up=(0, 0, 1), spin_speed=spin_speed,
        )


def trajectory_frame(walk: Float64[ndarray, "n 3"], *, aspect: float, padding_m: float = 2.0) -> TrajectoryFrame:
    """Frame the walk instead of distant map outliers, facing its long axis."""
    center: Float64[ndarray, " 3"] = (walk.min(axis=0) + walk.max(axis=0)) * 0.5
    ground: Float64[ndarray, "n 2"] = walk[:, :2] - center[:2]
    axes: Float64[ndarray, "2 2"] = np.linalg.svd(ground, full_matrices=False)[2] if len(walk) > 1 else np.eye(2)
    half_long: float = float(np.abs(ground @ axes[0]).max()) + padding_m
    half_short: float = float(np.abs(ground @ axes[1]).max()) + padding_m
    tan_half_fov: float = float(np.tan(np.radians(55.0) / 2))
    zenith: float = float(np.sin(ELEVATION_RAD))
    near: float = half_short * float(np.cos(ELEVATION_RAD))
    distance: float = max(half_long / (aspect * tan_half_fov), half_short * zenith / tan_half_fov) + near
    north: Float64[ndarray, " 2"] = axes[1]
    rotation: Float64[ndarray, "3 3"] = np.array([[north[1], north[0], 0], [-north[0], north[1], 0], [0, 0, 1]])
    return TrajectoryFrame(center, distance * rotation)
