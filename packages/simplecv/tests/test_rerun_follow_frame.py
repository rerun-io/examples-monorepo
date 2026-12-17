"""level_follow_rotations: a follow frame that turns with a handheld camera's heading and never rolls or pitches."""

from __future__ import annotations

import numpy as np
from jaxtyping import Float64
from numpy import ndarray


def camera_rotations(yaw_rad: Float64[ndarray, "n"], pitch_rad: float, roll_rad: float) -> Float64[ndarray, "n 3 3"]:
    """world_R_cam of an RDF camera in a z-up world, looking along ``yaw`` from +x, tilted by ``pitch`` and rolled by ``roll``."""
    rotations: list[Float64[ndarray, "3 3"]] = []
    for yaw in yaw_rad:
        forward: Float64[ndarray, "3"] = np.array([np.cos(yaw) * np.cos(pitch_rad), np.sin(yaw) * np.cos(pitch_rad), np.sin(pitch_rad)])
        right: Float64[ndarray, "3"] = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
        down: Float64[ndarray, "3"] = np.cross(forward, right)
        level: Float64[ndarray, "3 3"] = np.column_stack([right, down, forward])
        about_forward: Float64[ndarray, "3 3"] = np.array(
            [[np.cos(roll_rad), -np.sin(roll_rad), 0.0], [np.sin(roll_rad), np.cos(roll_rad), 0.0], [0.0, 0.0, 1.0]]
        )
        rotations.append(level @ about_forward)
    return np.stack(rotations)


def test_the_follow_frame_turns_with_the_camera_and_stays_level() -> None:
    from simplecv.rerun_follow_frame import level_follow_rotations

    yaw_rad: Float64[ndarray, "n"] = np.deg2rad(np.array([0.0, 40.0, 95.0, 180.0, -120.0]))
    world_R_cam: Float64[ndarray, "n 3 3"] = camera_rotations(yaw_rad, pitch_rad=np.deg2rad(-35.0), roll_rad=np.deg2rad(20.0))
    world_R_follow: Float64[ndarray, "n 3 3"] = level_follow_rotations(world_R_cam[:, :, 2], up=(0.0, 0.0, 1.0))

    follow_yaw_rad: Float64[ndarray, "n"] = np.arctan2(world_R_follow[:, 1, 0], world_R_follow[:, 0, 0])
    np.testing.assert_allclose(np.angle(np.exp(1j * (follow_yaw_rad - yaw_rad))), 0.0, atol=1e-9, err_msg="x looks where the camera looks")
    np.testing.assert_allclose(
        world_R_follow[:, :, 2], np.tile([0.0, 0.0, 1.0], (5, 1)), atol=1e-12, err_msg="z is the world's up: no pitch, no roll"
    )
    np.testing.assert_allclose(world_R_follow @ world_R_follow.transpose(0, 2, 1), np.tile(np.eye(3), (5, 1, 1)), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(world_R_follow), 1.0, atol=1e-12)


def test_a_y_up_world_keeps_its_own_up() -> None:
    from simplecv.rerun_follow_frame import level_follow_rotations

    forward: Float64[ndarray, "1 3"] = np.array([[0.0, -0.6, -0.8]])
    world_R_follow: Float64[ndarray, "1 3 3"] = level_follow_rotations(forward, up=(0.0, 1.0, 0.0))
    np.testing.assert_allclose(world_R_follow[0, :, 2], [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(world_R_follow[0, :, 0], [0.0, 0.0, -1.0], atol=1e-12)


def test_a_camera_pointing_straight_down_keeps_the_last_heading() -> None:
    from simplecv.rerun_follow_frame import level_follow_rotations

    forward: Float64[ndarray, "3 3"] = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    world_R_follow: Float64[ndarray, "3 3 3"] = level_follow_rotations(forward, up=(0.0, 0.0, 1.0))
    np.testing.assert_allclose(
        world_R_follow[:, :, 0], np.tile([0.0, 1.0, 0.0], (3, 1)), atol=1e-12, err_msg="before and after the first heading: that heading"
    )
