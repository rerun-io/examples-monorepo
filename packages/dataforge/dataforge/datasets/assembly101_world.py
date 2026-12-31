"""Assembly101's world frame: most calibration sessions share one, with +Y up; that of 2021-02-08 is turned by 134 degrees.

The eight exo cameras are one fixed rig, so their centres tell how a recording's world lies. A turned world keeps its shipped
poses, and a static ``Transform3D`` on ``/world`` carries it into the common rig frame: the viewer applies it to everything
below, and it is not part of ``world_T_cam`` (exoego_schema.md, section 2). No signed axis could state such a world's up.
"""

from dataclasses import dataclass

import numpy as np
import rerun as rr
from jaxtyping import Float64
from numpy import ndarray
from simplecv.ops.umeyama import SimilarityTransform, umeyama_alignment

RIG_CENTRES: Float64[ndarray, "8 3"] = np.array(
    [
        [0.595, 0.730, 0.605], [0.122, 1.208, 0.084], [0.689, 0.180, 0.174], [0.604, 0.728, -0.226],
        [-0.012, -0.002, -0.788], [0.131, 0.992, 0.890], [-0.109, 0.002, 1.041], [0.242, 1.001, -0.602],
    ]
)  # fmt: skip
"""Camera centres of 9012-c07c in ``EXO_SERIALS`` order, world metres: the common rig frame, +Y up."""
TURNED_DEG: float = 10.0
"""A world turned by more than this gets the transform. Of the 337 recordings with poses, 18 (all of 2021-02-08) are turned by
134.3 degrees and the others by at most 3.5 (2026-12-31)."""
MAX_RESIDUAL_M: float = 0.1
"""Largest distance of a camera from its place in the rig after the fit; more means another rig, whose up is unknown.
The recordings reach 0.05."""


@dataclass(frozen=True, slots=True)
class TurnedWorld:
    """How a recording's world lies in the common rig frame."""

    rig_T_world: SimilarityTransform
    """Rigid (scale 1): recording's world to the common rig frame, metres."""
    angle_deg: float
    """Rotation angle."""
    residual_m: float
    """Largest distance of a camera centre from its place after the fit."""


def turned_world(centres: Float64[ndarray, "8 3"]) -> TurnedWorld | None:
    """The turn of a recording's world, from its exo camera centres; None for a world that lies as usual.

    Args:
        centres: Float64[ndarray, "8 3"] camera centres in ``EXO_SERIALS`` order, world metres.

    Raises:
        ValueError: The cameras do not form the known rig.
    """
    fit: SimilarityTransform = umeyama_alignment(centres, RIG_CENTRES)
    residual_m: float = float(np.linalg.norm(centres @ fit.dst_R_src.T + fit.dst_t_src - RIG_CENTRES, axis=1).max())
    if residual_m > MAX_RESIDUAL_M:
        raise ValueError(f"the exo cameras do not form the known rig: one is {residual_m:.2f} m from its place")
    angle_deg: float = float(np.degrees(np.arccos(np.clip((np.trace(fit.dst_R_src) - 1.0) / 2.0, -1.0, 1.0))))
    return TurnedWorld(fit, angle_deg, residual_m) if angle_deg > TURNED_DEG else None


def log_turned_world(recording: rr.RecordingStream, turned: TurnedWorld) -> None:
    """The static transform on ``/world``, and ``property:world:*`` for a reader of the poses below it."""
    rr.log("/world", rr.Transform3D(translation=turned.rig_T_world.dst_t_src, mat3x3=turned.rig_T_world.dst_R_src), static=True, recording=recording)
    recording.send_property(
        "world",
        rr.AnyValues(
            note="poses below /world are as shipped, in a world turned against the common rig frame (+Y up); the Transform3D on /world carries them into it",
            turned_deg=turned.angle_deg,
            fit_residual_mm=turned.residual_m * 1000.0,
        ),
    )
