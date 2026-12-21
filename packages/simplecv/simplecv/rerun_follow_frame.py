"""The level follow frame of a handheld or worn camera: its position, turned about the world's up axis to its heading.

A chase view rooted here (``rerun_eye_controls.follow_eye_controls`` with ``FOLLOW_FORWARD`` and ``FOLLOW_UP``) turns
with the camera and keeps the horizon level. Rooting it at the camera itself would roll and pitch with the hand, and the
viewer's ``tracking_entity`` moves the eye with an entity's position only, so a scan that is mostly rotation leaves a
tracking eye aimed at one wall.

The frame's x is the heading, z the world's up, y = z × x. slam-rs writes the same axes for a walked rig from its
direction of travel (``slam_rs.follow_frame``); a handheld scan turns more than it walks, so here the heading is where the
camera looks (``look_headings``), low-passed with the same first-order filter so hand jitter does not swing the eye.
"""

import numpy as np
from jaxtyping import Bool, Float64, Int64
from numpy import ndarray

FOLLOW_FORWARD: tuple[float, float, float] = (1.0, 0.0, 0.0)
"""The heading in the follow frame: an eye placed in it looks along +x."""
FOLLOW_UP: tuple[float, float, float] = (0.0, 0.0, 1.0)
"""The world's up in the follow frame."""
MIN_LEVEL_FORWARD: float = 0.1
"""Shortest ground-plane projection of a unit forward that still names a heading (the camera within ~6 degrees of
straight down or up names none, and the last heading is held)."""
LOOK_TAU_S: float = 0.5
"""Time constant of the look heading's low-pass. A third of slam-rs's walk filter (1.5 s): a scan pans on purpose and
the view must keep up with it (a 90-degree pan in 2 s); 0.5 s still damps hand jitter and quick glances."""


def look_headings(
    forward_xyz: Float64[ndarray, "n 3"], up: tuple[float, float, float], times_ns: Int64[ndarray, "n"], *, tau_s: float = LOOK_TAU_S
) -> Float64[ndarray, "n 3"]:
    """Where the camera looks on the ground plane at each pose, low-passed (causal, so a replay could log it as it goes).

    Args:
        forward_xyz: Where the camera looks at each pose, in the world (an RDF camera's ``world_R_cam[:, :, 2]``).
        up: The world's up axis; normalized here.
        times_ns: Pose stamps, increasing.
        tau_s: Time constant of the low-pass, seconds; 0 follows the camera exactly.

    Returns:
        Unit headings perpendicular to ``up``. A pose looking straight down or up holds the previous heading, and poses
        before the first heading take it.
    """
    up_xyz: Float64[ndarray, "3"] = np.asarray(up, dtype=np.float64) / np.linalg.norm(up)
    level: Float64[ndarray, "n 3"] = forward_xyz - np.outer(forward_xyz @ up_xyz, up_xyz)
    norms: Float64[ndarray, "n"] = np.linalg.norm(level, axis=1)
    named: Bool[ndarray, "n"] = norms > MIN_LEVEL_FORWARD * np.linalg.norm(forward_xyz, axis=1)
    headings: Float64[ndarray, "n 3"] = np.full_like(level, np.nan)
    # Like slam-rs's HeadingFilter: low-pass the vector, read the heading off it, so a filtered turn follows exp(-t/tau).
    state: Float64[ndarray, "3"] | None = None
    heading: Float64[ndarray, "3"] | None = None
    previous_ns: int = int(times_ns[0]) if times_ns.size else 0
    for index in range(level.shape[0]):
        dt_s: float = (int(times_ns[index]) - previous_ns) * 1e-9
        previous_ns = int(times_ns[index])
        if named[index]:
            unit: Float64[ndarray, "3"] = level[index] / norms[index]
            state = unit if state is None or tau_s <= 0.0 else state + (1.0 - float(np.exp(-dt_s / tau_s))) * (unit - state)
            # A turn of about 180 degrees can cancel the filtered vector: hold the heading until it has a direction.
            if float(np.linalg.norm(state)) > 1e-6:
                heading = state / np.linalg.norm(state)
        if heading is not None:
            headings[index] = heading
    if heading is None:
        # No heading anywhere: any level axis keeps the frame valid.
        fallback: Float64[ndarray, "3"] = np.cross(up_xyz, [1.0, 0.0, 0.0] if abs(up_xyz[0]) < 0.9 else [0.0, 1.0, 0.0])
        return np.tile(fallback / np.linalg.norm(fallback), (level.shape[0], 1))
    first: int = int(np.argmax(np.isfinite(headings[:, 0])))
    headings[:first] = headings[first]
    return headings


def level_follow_rotations(heading_xyz: Float64[ndarray, "n 3"], up: tuple[float, float, float]) -> Float64[ndarray, "n 3 3"]:
    """world_R_follow at each pose: x along ``heading_xyz``, z along ``up`` (normalized here), y = z × x.

    Args:
        heading_xyz: Unit headings perpendicular to ``up`` (``look_headings``).
        up: The world's up axis.
    """
    up_xyz: Float64[ndarray, "3"] = np.asarray(up, dtype=np.float64) / np.linalg.norm(up)
    ups: Float64[ndarray, "n 3"] = np.broadcast_to(up_xyz, heading_xyz.shape)
    return np.stack([heading_xyz, np.cross(ups, heading_xyz), ups], axis=2)
