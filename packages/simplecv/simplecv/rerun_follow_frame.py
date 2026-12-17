"""The level follow frame of a handheld or worn camera: its position, turned about the world's up axis to its heading.

A chase view rooted here (``rerun_eye_controls.follow_eye_controls``) turns with the camera and keeps the horizon level.
Rooting it at the camera itself would roll and pitch with the hand, and the viewer's ``tracking_entity`` moves the eye
with an entity's position only, so a scan that is mostly rotation leaves a tracking eye aimed at one wall.

The frame's x is the heading (the camera's forward on the ground plane), z the world's up, y = z × x. slam-rs writes the
same axes for a walked rig from its direction of travel (``slam_rs.follow_frame``); a handheld scan turns more than it
walks, so here the heading is where the camera looks.
"""

import numpy as np
from jaxtyping import Bool, Float64, Int64
from numpy import ndarray

MIN_LEVEL_FORWARD: float = 0.1
"""Shortest ground-plane projection of a unit forward that still names a heading (the camera within ~6 degrees of
straight down or up names none, and the last heading is held)."""


def level_follow_rotations(forward_xyz: Float64[ndarray, "n 3"], up: tuple[float, float, float]) -> Float64[ndarray, "n 3 3"]:
    """world_R_follow at each pose: x along the camera's heading, z along ``up``.

    Args:
        forward_xyz: Where the camera looks at each pose, in the world (an RDF camera's ``world_R_cam[:, :, 2]``).
        up: The world's up axis, unit length.

    Returns:
        Rotation matrices; a pose looking straight down or up keeps the previous heading (the first heading before it).
    """
    up_xyz: Float64[ndarray, "3"] = np.asarray(up, dtype=np.float64)
    level: Float64[ndarray, "n 3"] = forward_xyz - np.outer(forward_xyz @ up_xyz, up_xyz)
    norms: Float64[ndarray, "n"] = np.linalg.norm(level, axis=1)
    named: Bool[ndarray, "n"] = norms > MIN_LEVEL_FORWARD * np.linalg.norm(forward_xyz, axis=1)
    if not named.any():
        # No heading anywhere: any level axis keeps the frame valid.
        fallback: Float64[ndarray, "3"] = np.cross(up_xyz, [1.0, 0.0, 0.0] if abs(up_xyz[0]) < 0.9 else [0.0, 1.0, 0.0])
        level = np.tile(fallback, (len(forward_xyz), 1))
        norms = np.full(len(forward_xyz), float(np.linalg.norm(fallback)))
        named = np.ones(len(forward_xyz), dtype=bool)
    # Hold the last named heading forward in time, and the first one back to the start.
    last_named: Int64[ndarray, "n"] = np.maximum.accumulate(np.where(named, np.arange(len(named)), -1))
    held: Int64[ndarray, "n"] = np.where(last_named >= 0, last_named, int(np.argmax(named)))
    heading: Float64[ndarray, "n 3"] = level[held] / norms[held, None]
    side: Float64[ndarray, "n 3"] = np.cross(np.broadcast_to(up_xyz, heading.shape), heading)
    return np.stack([heading, side, np.broadcast_to(up_xyz, heading.shape)], axis=2)
