import numpy as np

from simtwin.room_evidence import fuse_depth


def test_depth_rejects_invalid_and_spike() -> None:
    depth, std = fuse_depth(np.array([[[2]], [[2]], [[9]], [[np.nan]], [[0]]], np.float32))
    assert depth.item() == 2
    assert std.item() > 3


def test_rgb_excludes_foreground_and_preserves_white() -> None:
    from simtwin.room_evidence import fuse_rgb

    frames = np.array([[[[255, 255, 255], [9, 11, 7]]], [[[5, 7, 9], [8, 14, 7]]], [[[8, 9, 11], [4, 12, 0]]]], np.uint8)
    mask = np.array([[[0, 0]], [[1, 0]], [[1, 0]]], np.uint8)
    np.testing.assert_array_equal(fuse_rgb(frames, mask), [[[255, 255, 255], [8, 12, 7]]])


def test_no_depth_support_stays_missing() -> None:
    depth, std = fuse_depth(np.array([[[0]], [[np.nan]], [[np.inf]]], np.float32))
    assert np.isnan(depth.item()) and np.isnan(std.item())


def test_rig_alignment_removes_frame_change_but_preserves_local_motion() -> None:
    from simtwin.room_evidence import align_rig

    poses = np.tile(np.eye(4), (4, 1, 1))
    poses[:, 0, 3] = np.arange(4)
    change = np.array([[0.0, -1, 0, 2], [1, 0, 0, 3], [0, 0, 1, 1], [0, 0, 0, 1]])
    np.testing.assert_allclose(align_rig(poses, change @ poses), poses, atol=1e-10)
    moved = poses.copy()
    moved[0, 0, 3] += 0.1
    assert align_rig(poses, moved)[0, 0, 3] > 0.05


def test_alignment_uses_axes_when_centres_are_coincident() -> None:
    from simtwin.room_evidence import align_rig

    poses = np.tile(np.eye(4), (4, 1, 1))
    rotated = poses.copy()
    rotated[:, :2, :2] *= -1
    np.testing.assert_allclose(align_rig(poses, rotated), poses)
