"""The level follow frame of a handheld camera: it turns with the camera's look heading, low-passed, and never rolls or pitches."""

from __future__ import annotations

import numpy as np
from jaxtyping import Float64, Int64
from numpy import ndarray

from simplecv.rerun_follow_frame import level_follow_rotations, look_headings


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


def yaw_of(world_R_follow: Float64[ndarray, "n 3 3"]) -> Float64[ndarray, "n"]:
    return np.arctan2(world_R_follow[:, 1, 0], world_R_follow[:, 0, 0])


def test_without_smoothing_the_frame_turns_with_the_camera_and_stays_level() -> None:
    yaw_rad: Float64[ndarray, "n"] = np.deg2rad(np.array([0.0, 40.0, 95.0, 180.0, -120.0]))
    world_R_cam: Float64[ndarray, "n 3 3"] = camera_rotations(yaw_rad, pitch_rad=np.deg2rad(-35.0), roll_rad=np.deg2rad(20.0))
    times_ns: Int64[ndarray, "n"] = np.arange(5, dtype=np.int64) * 1_000_000_000
    headings: Float64[ndarray, "n 3"] = look_headings(world_R_cam[:, :, 2], (0.0, 0.0, 1.0), times_ns, tau_s=0.0)
    world_R_follow: Float64[ndarray, "n 3 3"] = level_follow_rotations(headings, (0.0, 0.0, 1.0))

    np.testing.assert_allclose(np.angle(np.exp(1j * (yaw_of(world_R_follow) - yaw_rad))), 0.0, atol=1e-9, err_msg="x looks where the camera looks")
    np.testing.assert_allclose(
        world_R_follow[:, :, 2], np.tile([0.0, 0.0, 1.0], (5, 1)), atol=1e-12, err_msg="z is the world's up: no pitch, no roll"
    )
    np.testing.assert_allclose(world_R_follow @ world_R_follow.transpose(0, 2, 1), np.tile(np.eye(3), (5, 1, 1)), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(world_R_follow), 1.0, atol=1e-12)


def test_the_heading_is_low_passed_like_a_first_order_filter() -> None:
    """A 90-degree turn at t=0 reaches 1 - 1/e of the way (in direction) after one time constant; hand jitter is damped."""
    times_ns: Int64[ndarray, "n"] = np.arange(0, 3_000_000_000, 10_000_000, dtype=np.int64)
    forward: Float64[ndarray, "n 3"] = np.tile([0.0, 1.0, 0.0], (times_ns.size, 1))
    forward[0] = [1.0, 0.0, 0.0]
    headings: Float64[ndarray, "n 3"] = look_headings(forward, (0.0, 0.0, 1.0), times_ns, tau_s=0.5)
    at_tau: Float64[ndarray, "3"] = headings[np.searchsorted(times_ns, 500_000_000)]
    # The low-pass moves the vector (1,0) toward (0,1): after one tau it is (1/e, 1 - 1/e) before renormalizing.
    expected: Float64[ndarray, "2"] = np.array([np.exp(-1.0), 1.0 - np.exp(-1.0)])
    np.testing.assert_allclose(at_tau[:2], expected / np.linalg.norm(expected), atol=2e-2)
    np.testing.assert_allclose(headings[-1], [0.0, 1.0, 0.0], atol=1e-2, err_msg="it settles on the new heading")

    rng: np.random.Generator = np.random.default_rng(0)
    jitter_rad: Float64[ndarray, "n"] = np.deg2rad(rng.normal(0.0, 5.0, times_ns.size))
    shaky: Float64[ndarray, "n 3"] = np.column_stack([np.cos(jitter_rad), np.sin(jitter_rad), np.zeros(times_ns.size)])
    steady: Float64[ndarray, "n 3"] = look_headings(shaky, (0.0, 0.0, 1.0), times_ns, tau_s=0.5)
    assert np.std(np.arctan2(steady[:, 1], steady[:, 0])) < 0.2 * np.std(jitter_rad)


def test_a_y_up_world_keeps_its_own_up_and_a_non_unit_up_is_normalized() -> None:
    forward: Float64[ndarray, "1 3"] = np.array([[0.0, -0.6, -0.8]])
    headings: Float64[ndarray, "1 3"] = look_headings(forward, (0.0, 2.0, 0.0), np.zeros(1, dtype=np.int64), tau_s=0.5)
    world_R_follow: Float64[ndarray, "1 3 3"] = level_follow_rotations(headings, (0.0, 2.0, 0.0))
    np.testing.assert_allclose(world_R_follow[0, :, 2], [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(world_R_follow[0, :, 0], [0.0, 0.0, -1.0], atol=1e-12)


def test_a_camera_pointing_straight_down_keeps_the_last_heading() -> None:
    forward: Float64[ndarray, "3 3"] = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    headings: Float64[ndarray, "3 3"] = look_headings(forward, (0.0, 0.0, 1.0), np.arange(3, dtype=np.int64), tau_s=0.5)
    np.testing.assert_allclose(headings, np.tile([0.0, 1.0, 0.0], (3, 1)), atol=1e-12, err_msg="before and after the first heading: that heading")
