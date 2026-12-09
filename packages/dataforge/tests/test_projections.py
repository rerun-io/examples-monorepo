"""Tests for shared vectorised camera projections and columnar projections-layer writing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from conftest import column_rows, read_back
from simplecv.camera_parameters import BrownConradyDistortion, Fisheye624Parameters
from simplecv.se3 import SE3
from simplecv.sensors.camera import fisheye624

from dataforge import projections, writing


def _cv2_project_world(
    cam_T_world: np.ndarray, K: np.ndarray, dist: BrownConradyDistortion | None, pts_world: np.ndarray
) -> np.ndarray:
    """Independent OpenCV world-to-pixel reference via ``cv2.projectPoints``."""
    rvec, _ = cv2.Rodrigues(cam_T_world[:3, :3])
    tvec = cam_T_world[:3, 3].reshape(3, 1)
    coeffs = (
        np.zeros(5, dtype=np.float64)
        if dist is None
        else np.array([dist.k1, dist.k2, dist.p1, dist.p2, dist.k3, dist.k4, dist.k5, dist.k6], dtype=np.float64)
    )
    uv, _ = cv2.projectPoints(pts_world.astype(np.float64), rvec, tvec, K, coeffs)
    return uv.reshape(-1, 2).astype(np.float32)


def test_project_points_moving_pose_matches_opencv() -> None:
    """Moving SE(3) pose projection matches independent cv2.projectPoints and preserves NaN poses/joints."""
    angles = np.array([0.0, 0.3, -0.25], dtype=np.float64)
    world_T_cam = np.tile(np.eye(4), (4, 1, 1))
    for i, a in enumerate(angles):
        c, s = float(np.cos(a)), float(np.sin(a))
        world_T_cam[i, :3, :3] = [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
        world_T_cam[i, :3, 3] = [0.1 * i, -0.05 * i, 0.2 * i]
    world_T_cam[3] = np.nan

    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = BrownConradyDistortion(k1=-0.12, k2=0.04, p1=0.001, p2=-0.002, k3=-0.01)
    pts = np.full((4, 10, 3), np.nan, dtype=np.float32)
    pts[:, 2] = [[0.1, -0.1, 2.0], [0.2, 0.0, 2.5], [-0.1, 0.2, 1.8], [0.0, 0.0, 2.0]]
    pts[1, 5] = [0.0, 0.0, -1.0]  # behind camera

    cam = projections.ProjectionCamera(
        pose=projections.MovingPose(world_T_cam=world_T_cam),
        lens=projections.BrownConradyLens(K=K, distortion=dist, size=(640, 480)),
    )
    uv = projections.project_points(cam, pts)
    assert np.isnan(uv[3]).all()
    assert np.isnan(uv[1, 5]).all()
    for i in range(3):
        expected = _cv2_project_world(np.linalg.inv(world_T_cam[i]), K, dist, pts[i, 2:3])[0]
        assert np.isfinite(uv[i, 2]).all()
        np.testing.assert_allclose(uv[i, 2], expected, atol=1e-4)


def test_project_points_clips_float32_upper_edge_rounding() -> None:
    """A float64 coordinate just below width that rounds to float32(width) must clip to NaN."""
    K = np.array([[1000.0, 0.0, 0.0], [0.0, 1000.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam = projections.ProjectionCamera(
        pose=projections.StaticPose(cam_T_world=np.eye(4)),
        lens=projections.BrownConradyLens(K=K, distortion=None, size=(1280, 720)),
    )
    # 1.27999999 * 1000 = 1279.99999 in float64, rounds to 1280.0 in float32 -> out of [0, 1280).
    pts = np.array([[[1.27999999, 0.1, 1.0]]], dtype=np.float64)
    uv = projections.project_points(cam, pts)
    assert np.isnan(uv[0, 0]).all()


def test_moving_world_T_cam_uses_exact_matrix_inverse() -> None:
    """Moving world_T_cam must invert via 4x4 inverse so slightly non-orthonormal poses match np.linalg.inv."""
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    lens = projections.BrownConradyLens(K=K, distortion=None, size=(640, 480))
    # Perturb upper-left 3x3 by 1e-3 (simulating text-rounded / Sim(3) poses where R^T != R^-1).
    world_T_cam = np.eye(4)[None, :, :].repeat(2, axis=0)
    world_T_cam[0, :3, :3] = np.array([[1.001, 0.002, 0.0], [-0.001, 0.999, 0.002], [0.0, -0.001, 1.002]])
    world_T_cam[0, :3, 3] = np.array([0.1, -0.2, 0.3])
    world_T_cam[1] = np.nan
    pts = np.array([[[0.2, -0.1, 2.0]], [[0.2, -0.1, 2.0]]], dtype=np.float64)
    cam_moving = projections.ProjectionCamera(pose=projections.MovingPose(world_T_cam=world_T_cam), lens=lens)
    cam_static = projections.ProjectionCamera(pose=projections.StaticPose.from_world_T_cam(world_T_cam[0]), lens=lens)
    uv_m = projections.project_points(cam_moving, pts)
    uv_s = projections.project_points(cam_static, pts[:1])
    np.testing.assert_array_equal(uv_m[0], uv_s[0])
    assert np.isnan(uv_m[1]).all()


def test_write_projections_layer_mixed_static_moving_and_per_frame_fisheye(tmp_path: Path) -> None:
    """write_projections_layer projects mixed static, moving (with NaN dropout), and static+per-frame Fisheye624 targets."""
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = BrownConradyDistortion(k1=-0.08, k2=0.02, p1=0.001, p2=-0.001, k3=0.0)

    # Static camera rotated 10 deg around Y and shifted in X.
    angle_s = np.deg2rad(10.0)
    cam_T_world_s = np.eye(4, dtype=np.float64)
    cam_T_world_s[:3, :3] = [[np.cos(angle_s), 0.0, np.sin(angle_s)], [0.0, 1.0, 0.0], [-np.sin(angle_s), 0.0, np.cos(angle_s)]]
    cam_T_world_s[:3, 3] = [0.05, -0.02, 0.1]
    static_cam = projections.ProjectionCamera(
        pose=projections.StaticPose(cam_T_world=cam_T_world_s),
        lens=projections.BrownConradyLens(K=K, distortion=dist, size=(640, 480)),
    )

    # Moving camera over 3 frames with a pose dropout on frame 1.
    world_T_cam_m = np.tile(np.eye(4, dtype=np.float64), (3, 1, 1))
    world_T_cam_m[0, :3, 3] = [0.0, 0.0, 0.0]
    world_T_cam_m[1] = np.nan
    angle_m = np.deg2rad(-12.0)
    world_T_cam_m[2, :3, :3] = [[np.cos(angle_m), 0.0, np.sin(angle_m)], [0.0, 1.0, 0.0], [-np.sin(angle_m), 0.0, np.cos(angle_m)]]
    world_T_cam_m[2, :3, 3] = [-0.1, 0.05, 0.15]
    moving_cam = projections.ProjectionCamera(
        pose=projections.MovingPose(world_T_cam=world_T_cam_m),
        lens=projections.BrownConradyLens(K=K, distortion=None, size=(640, 480)),
    )

    # Static pose + per-frame FISHEYE624 parameters (exercises frame_idx = flat_idx // 133 on StaticPose).
    base_params = np.array([300.0, 320.0, 240.0, 0.01, -0.005, 0.0, 0.0, 0.0, 0.0, 0.001, -0.001, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    frame_params = np.stack([base_params, base_params + [20.0, 5.0, -3.0, *([0.0] * 12)], base_params + [-15.0, -4.0, 6.0, *([0.0] * 12)]])
    base_f624 = Fisheye624Parameters(
        name="aria_test",
        width=640,
        height=480,
        params=base_params,
        rig_T_cam=SE3(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
        max_solid_angle=1.4,
        valid_radius=300.0,
    )
    fisheye_cam = projections.ProjectionCamera(
        pose=projections.StaticPose(cam_T_world=np.eye(4, dtype=np.float64)),
        lens=projections.Fisheye624Lens(base_f624, frame_params=frame_params),
    )
    static_fisheye_cam = projections.ProjectionCamera(
        pose=projections.StaticPose(cam_T_world=np.eye(4, dtype=np.float64)),
        lens=projections.Fisheye624Lens(base_f624),
    )

    # 3 frames of COCO-133: joint 91 visible on all frames, joint 92 behind camera on frame 0, rest NaN.
    points = np.full((3, 133, 3), np.nan, dtype=np.float32)
    points[:, 91] = [[0.15, -0.1, 2.0], [-0.1, 0.08, 1.8], [0.05, 0.12, 2.2]]
    points[0, 92] = [0.0, 0.0, -1.5]
    times_ns = np.array([0, 33_333_333, 66_666_666], dtype=np.int64)
    frames = np.array([0, 1, 2], dtype=np.int64)

    static_path = "/world/rig_00/cam_00/pinhole/coco133_uv_projected"
    moving_path = "/world/rig_01/cam_00/pinhole/coco133_uv_projected"
    fisheye_path = "/world/rig_02/cam_00/pinhole/coco133_uv_projected"
    static_fisheye_path = "/world/rig_03/cam_00/pinhole/coco133_uv_projected"
    target_rrd = tmp_path / "projections.rrd"
    with writing.atomic_recording(target_rrd, recording_id="proj-test", send_properties=False) as rec:
        projections.write_projections_layer(
            rec,
            [
                (static_path, static_cam),
                (moving_path, moving_cam),
                (fisheye_path, fisheye_cam),
                (static_fisheye_path, static_fisheye_cam),
            ],
            points,
            times_ns=times_ns,
            frame_indices=frames,
            confidence=None,
        )

    store = read_back(target_rrd)
    for path in (static_path, moving_path, fisheye_path, static_fisheye_path):
        pos_rows = np.asarray(column_rows(store, f"{path}:Points2D:positions").column(1).to_pylist(), dtype=np.float32)
        conf_rows = np.asarray(column_rows(store, f"{path}:simplecv.KeypointConfidence2D:confidences").column(1).to_pylist(), dtype=np.float32)
        assert pos_rows.shape == (3, 133, 2)
        assert conf_rows.shape == (3, 133)
        assert np.isnan(pos_rows[0, 92]).all() and conf_rows[0, 92] == 0.0
        for t in range(3):
            if path == static_path:
                expected = _cv2_project_world(cam_T_world_s, K, dist, points[t, 91:92])[0]
                np.testing.assert_allclose(pos_rows[t, 91], expected, atol=1e-4)
                assert conf_rows[t, 91] == 1.0
            elif path == moving_path:
                if t == 1:
                    assert np.isnan(pos_rows[t]).all() and (conf_rows[t] == 0.0).all()
                else:
                    expected = _cv2_project_world(np.linalg.inv(world_T_cam_m[t]), K, None, points[t, 91:92])[0]
                    np.testing.assert_allclose(pos_rows[t, 91], expected, atol=1e-4)
                    assert conf_rows[t, 91] == 1.0
            elif path == static_fisheye_path:
                expected = fisheye624.project(base_f624, points[t, 91:92].astype(np.float64)).astype(np.float32)[0]
                np.testing.assert_array_equal(pos_rows[t, 91], expected)
                assert conf_rows[t, 91] == 1.0
            else:
                cam_t = Fisheye624Parameters(
                    name=base_f624.name,
                    width=base_f624.width,
                    height=base_f624.height,
                    params=frame_params[t],
                    rig_T_cam=base_f624.rig_T_cam,
                    max_solid_angle=base_f624.max_solid_angle,
                    valid_radius=base_f624.valid_radius,
                )
                expected = fisheye624.project(cam_t, points[t, 91:92].astype(np.float64)).astype(np.float32)[0]
                np.testing.assert_array_equal(pos_rows[t, 91], expected)
                assert conf_rows[t, 91] == 1.0


def test_a_moving_pose_transforms_each_point_by_its_own_frame_across_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chunks of 7 points, a frame that comes back after another and an unposed frame: every kept point is the reference
    ``inv(world_T_cam[frame])`` transform of itself, bit for bit."""
    from dataforge import projections

    rng = np.random.default_rng(3)
    world_T_cam = np.tile(np.eye(4), (5, 1, 1))
    world_T_cam[:, :3, 3] = rng.normal(size=(5, 3))
    world_T_cam[:, :3, :3] = np.linalg.qr(rng.normal(size=(5, 3, 3)))[0]
    world_T_cam[3] = np.nan  # frame 3 has no pose
    frames = np.array([0] * 9 + [1] * 8 + [3] * 4 + [2] * 10 + [0] * 6, dtype=np.int64)
    points = rng.normal(size=(len(frames), 3))
    monkeypatch.setattr(projections, "MOVING_CHUNK_POINTS", 7)
    got, keep = projections._to_camera(projections.MovingPose(world_T_cam=world_T_cam), points, frames)
    assert keep is not None and np.array_equal(keep, np.flatnonzero(frames != 3))
    cam_T_world = np.linalg.inv(world_T_cam[[0, 1, 2]])
    expected = np.stack([(points[i][None, None, :] @ cam_T_world[frames[i], :3, :3].swapaxes(-1, -2))[0, 0] + cam_T_world[frames[i], :3, 3] for i in keep])
    np.testing.assert_array_equal(got, expected)
