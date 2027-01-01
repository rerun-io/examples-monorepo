"""Unit tests for the SelfCap reader helpers and the mesh-free init helpers (no catalog, no GPU)."""

import numpy as np
import pytest
import torch

from open4dgs.catalog_clip import MultiViewClip
from open4dgs.init_cloud import InitCloud
from open4dgs.selfcap_clip import ClipJoints, nearest_frames, rigid_from_columns
from open4dgs.selfcap_init import joint_box_points, moge_lift_init, robust_affine


def test_rigid_from_columns_reads_column_major() -> None:
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    transform = rigid_from_columns(rotation.T.reshape(-1), np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(transform[:3, :3], rotation)
    np.testing.assert_allclose(transform[:3, 3], [1.0, 2.0, 3.0])


def test_nearest_frames_picks_and_limits() -> None:
    times = np.arange(10) * 0.04 + 0.0189
    np.testing.assert_array_equal(nearest_frames(times, np.array([0.0, 0.08, 0.36]), 0.0201), [0, 2, 9])
    with pytest.raises(ValueError):
        nearest_frames(times, np.array([1.0]), 0.02)


def test_joints_interpolate_and_gap() -> None:
    positions = np.zeros((3, 1, 3), dtype=np.float32)
    positions[:, 0, 0] = [0.0, 1.0, 2.0]
    joints = ClipJoints("j", np.array([0.0, 0.04, 0.5]), positions)
    out = joints.at(np.array([0.02, 0.3, 0.6]))
    assert out[0, 0, 0] == pytest.approx(0.5)
    assert np.isnan(out[1]).all()  # 0.46 s gap
    assert np.isnan(out[2]).all()  # past the end


def test_robust_affine_ignores_outlier() -> None:
    d = np.linspace(1.0, 2.0, 12)
    z = 0.7 * d + 0.5
    z[3] += 1.0
    a, b = robust_affine(d, z)
    assert a == pytest.approx(0.7, abs=0.02)
    assert b == pytest.approx(0.5, abs=0.03)


def test_joint_box_points_adds_head_above_shoulders() -> None:
    joints = np.full((1, 133, 3), np.nan, dtype=np.float32)
    joints[0, 5] = [-0.2, 1.4, 0.0]
    joints[0, 6] = [0.2, 1.4, 0.0]
    points = joint_box_points(joints, np.array([0.0, 1.0, 0.0]))
    assert points.shape == (1, 12 + 48 + 3, 3)
    assert np.nanmax(points[0, :, 1]) == pytest.approx(1.72)


def test_a_camera_without_enough_joints_gives_no_points_and_carves_none() -> None:
    """Two cameras face each other over a flat person; the second one's mask is empty although it sees the person."""
    size = 64
    behind = torch.diag(torch.tensor([-1.0, 1.0, -1.0, 1.0]))
    behind[2, 3] = 4.0
    clip = MultiViewClip(
        camera_names=("a", "b"),
        frames=(torch.full((2, size, size, 3), 200, dtype=torch.uint8),) * 2,
        valid=(torch.ones((size, size), dtype=torch.bool),) * 2,
        K=torch.tensor([[64.0, 0.0, 31.5], [0.0, 64.0, 31.5], [0.0, 0.0, 1.0]]).expand(2, 3, 3),
        world_T_cam=torch.stack([torch.eye(4), behind]),
        fps=30.0,
        frame_indices=torch.arange(2),
        people=None,
    )
    person = torch.zeros((2, size, size))
    person[:, 16:48, 16:48] = 1.0
    grid = np.random.default_rng(0).uniform(-0.4, 0.4, (2, 2, 133, 2)).astype(np.float32)
    joints = np.concatenate([grid, np.full((2, 2, 133, 1), 2.0, dtype=np.float32)], axis=-1)

    def lift(min_pairs: int) -> InitCloud:
        depths = {name: torch.full((2, size, size), 2.0) for name in ("a", "b")}
        return moge_lift_init(
            clip, ("a", "b"), (person, torch.zeros_like(person)), depths, joints,
            dataset="", segment_id="", keyframe_step=1, min_pairs=min_pairs, device=torch.device("cpu"),
        )[0]  # fmt: skip

    assert lift(0).num_rows == 0  # the empty mask of b carves everything
    kept = lift(20)
    assert kept.keyframes.tolist() == [0, 1]
    np.testing.assert_allclose(kept.positions[:, 2], 2.0, atol=1e-3)
    assert lift(1000).num_rows == 0
