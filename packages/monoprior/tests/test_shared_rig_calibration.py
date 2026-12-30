"""Synthetic CPU tests for multi-timestamp shared-rig DMap calibration."""

import numpy as np
import pytest
from jaxtyping import Float64, Int64
from numpy import ndarray
from scipy.spatial.transform import Rotation

pytest.importorskip("dmap", reason="DMap is installed only in the monoprior environments")

from dmap.ba import DenseInputs, build_dense_inputs  # noqa: E402
from dsolve import CameraRows  # noqa: E402
from dsolve.geometry import se3_rows_from_matrix  # noqa: E402

from monopriors.apis.calibrate_synced_videos import CalibConfig, sample_sync_indices  # noqa: E402
from monopriors.models.multiview.dmap_refinement import RigCalibrationResult, robust_average_rig, solve_shared_rig_ba  # noqa: E402
from monopriors.models.multiview.multiview_predictor import MultiviewPredictorConfig  # noqa: E402


def _make_synthetic_timestamp(
    *,
    poses_true: Float64[ndarray, "c 4 4"],
    ks_true: Float64[ndarray, "c 3 3"],
    img_wh: tuple[int, int],
    grid_hw: tuple[int, int],
    depth_base_m: float,
    slope_x: float,
    slope_y: float,
    loopmap_scale: float,
    t_idx: int,
) -> DenseInputs:
    """Build synthetic exact intra-timestamp DenseInputs for a non-planar 3D scene."""
    num_cams: int = poses_true.shape[0]
    img_w, img_h = img_wh
    grid_h, grid_w = grid_hw
    ys, xs = np.meshgrid(np.arange(grid_h) + 0.5, np.arange(grid_w) + 0.5, indexing="ij")
    u_src: Float64[ndarray, "gh gw"] = xs * img_w / grid_w
    v_src: Float64[ndarray, "gh gw"] = ys * img_h / grid_h

    # True 3D surface: Z_world = depth_base_m + slope_x * X_world + slope_y * Y_world + 0.25 * sin(2*X)
    # Solve along each camera ray via 3 fixed-point iterations so every camera sees the EXACT same 3D surface.
    edges = np.array([[i, j] for i in range(num_cams) for j in range(num_cams) if i != j], dtype=np.int64)
    warp = np.zeros((len(edges), grid_h, grid_w, 2), dtype=np.float32)
    cert = np.zeros((len(edges), grid_h, grid_w), dtype=np.float32)
    depths = np.empty((num_cams, grid_h, grid_w), dtype=np.float32)

    pts_world_per_cam: list[Float64[ndarray, "gh gw 3"]] = []
    for c in range(num_cams):
        fx, fy, cx, cy = ks_true[c, 0, 0], ks_true[c, 1, 1], ks_true[c, 0, 2], ks_true[c, 1, 2]
        r_cw: Float64[ndarray, "3 3"] = poses_true[c, :3, :3]
        t_cw: Float64[ndarray, "3"] = poses_true[c, :3, 3]
        ray_cam: Float64[ndarray, "gh gw 3"] = np.stack([(u_src - cx) / fx, (v_src - cy) / fy, np.ones_like(u_src)], axis=-1)
        ray_w: Float64[ndarray, "gh gw 3"] = ray_cam @ r_cw.T
        z_c: Float64[ndarray, "gh gw"] = np.full((grid_h, grid_w), depth_base_m, dtype=np.float64)
        for _ in range(8):
            pw = t_cw[None, None, :] + z_c[..., None] * ray_w
            target_zw = depth_base_m + slope_x * pw[..., 0] + slope_y * pw[..., 1] + 0.25 * np.sin(1.8 * pw[..., 0] + t_idx)
            # Adjust z_c along ray_w so pw[..., 2] hits target_zw.
            z_c = np.clip(z_c + (target_zw - pw[..., 2]) / np.maximum(ray_w[..., 2], 0.2), 0.5, 10.0)
        pw = t_cw[None, None, :] + z_c[..., None] * ray_w
        pts_world_per_cam.append(pw)
        depths[c] = (z_c / loopmap_scale).astype(np.float32)

    for e_idx, (src, tgt) in enumerate(edges):
        pw = pts_world_per_cam[src]
        r_t: Float64[ndarray, "3 3"] = poses_true[tgt, :3, :3]
        t_t: Float64[ndarray, "3"] = poses_true[tgt, :3, 3]
        pc = (pw - t_t[None, None, :]) @ r_t  # world -> cam_tgt
        z_t = pc[..., 2]
        fx, fy, cx, cy = ks_true[tgt, 0, 0], ks_true[tgt, 1, 1], ks_true[tgt, 0, 2], ks_true[tgt, 1, 2]
        u_t = fx * pc[..., 0] / np.maximum(z_t, 1e-4) + cx
        v_t = fy * pc[..., 1] / np.maximum(z_t, 1e-4) + cy
        warp[e_idx, ..., 0] = (2.0 * u_t / img_w - 1.0).astype(np.float32)
        warp[e_idx, ..., 1] = (2.0 * v_t / img_h - 1.0).astype(np.float32)
        inside = (z_t > 0.2) & (u_t >= 0) & (u_t < img_w) & (v_t >= 0) & (v_t < img_h)
        cert[e_idx] = np.where(inside, 0.95, 0.0).astype(np.float32)

    cam_params = np.column_stack([ks_true[:, 0, 0], ks_true[:, 1, 1], ks_true[:, 0, 2], ks_true[:, 1, 2]])
    cams = CameraRows(cam_params, np.tile(np.array([[float(img_w), float(img_h)]]), (num_cams, 1)))
    return build_dense_inputs(
        names=tuple(f"t{t_idx}_c{c}" for c in range(num_cams)),
        world_from_cam=se3_rows_from_matrix(poses_true),
        camera_model="PINHOLE",
        cameras=cams,
        camera_of_view=np.arange(num_cams, dtype=np.int64),
        edges=edges,
        warp=warp,
        certainty=cert,
        depth=depths,
        depth_conf=np.ones_like(depths),
        codec_floor=None,
        min_certainty=0.05,
        device=None,
    )


def test_solve_shared_rig_ba_recovers_poses_and_focals_across_moving_timestamps() -> None:
    """Shared-rig BA over 3 timestamps with different 3D scenes recovers exact shared cameras and poses."""
    num_cams = 3
    img_wh = (120, 96)
    grid_hw = (10, 12)
    poses_true: Float64[ndarray, "3 4 4"] = np.tile(np.eye(4, dtype=np.float64), (num_cams, 1, 1))
    poses_true[1, :3, :3] = Rotation.from_euler("y", -10.0, degrees=True).as_matrix()
    poses_true[1, :3, 3] = np.array([0.45, 0.05, 0.05])
    poses_true[2, :3, :3] = Rotation.from_euler("y", -20.0, degrees=True).as_matrix()
    poses_true[2, :3, 3] = np.array([0.90, -0.05, 0.15])

    ks_true: Float64[ndarray, "3 3 3"] = np.array(
        [
            [[92.0, 0.0, 60.0], [0.0, 92.0, 48.0], [0.0, 0.0, 1.0]],
            [[98.0, 0.0, 60.0], [0.0, 98.0, 48.0], [0.0, 0.0, 1.0]],
            [[88.0, 0.0, 60.0], [0.0, 88.0, 48.0], [0.0, 0.0, 1.0]],
        ],
        dtype=np.float64,
    )

    # 3 distinct timestamps with different scene depths, slopes, and arbitrary LoopMap scales.
    ts_inputs = [
        _make_synthetic_timestamp(
            poses_true=poses_true,
            ks_true=ks_true,
            img_wh=img_wh,
            grid_hw=grid_hw,
            depth_base_m=base,
            slope_x=sx,
            slope_y=sy,
            loopmap_scale=sc,
            t_idx=idx,
        )
        for idx, (base, sx, sy, sc) in enumerate([(2.0, 0.3, -0.2, 1.4), (2.7, -0.25, 0.35, 0.7), (3.3, 0.2, 0.15, 2.1)])
    ]
    cam_indices = [np.arange(num_cams, dtype=np.int64) for _ in ts_inputs]

    # Perturb initial poses (rot + translation) and focal lengths by ~8-10%.
    poses_init: Float64[ndarray, "3 4 4"] = poses_true.copy()
    poses_init[1, :3, :3] = poses_true[1, :3, :3] @ Rotation.from_euler("xyz", [2.5, -3.0, 1.5], degrees=True).as_matrix()
    poses_init[1, :3, 3] += np.array([0.07, -0.04, 0.05])
    poses_init[2, :3, :3] = poses_true[2, :3, :3] @ Rotation.from_euler("xyz", [-2.0, 3.0, -1.5], degrees=True).as_matrix()
    poses_init[2, :3, 3] += np.array([-0.06, 0.05, -0.04])
    ks_init: Float64[ndarray, "3 3 3"] = ks_true.copy()
    ks_init[:, 0, 0] *= np.array([0.92, 1.08, 0.94])
    ks_init[:, 1, 1] = ks_init[:, 0, 0]

    result: RigCalibrationResult = solve_shared_rig_ba(
        ts_inputs,
        cam_indices,
        init_world_T_cam=poses_init,
        init_intrinsics=ks_init,
        image_size_wh=np.tile(np.array([[img_wh[0], img_wh[1]]], dtype=np.int64), (num_cams, 1)),
        focal="per-photo",
        device="cpu",
        max_iterations=40,
    )

    assert result.num_timestamps == 3
    assert result.refined.all()
    assert result.final_cost < result.initial_cost * 0.01

    # Check recovered relative rotations (< 0.2 deg) and baseline ratio (< 0.5%) and focal lengths (< 1%).
    for c in range(num_cams):
        r_err_mat = result.world_T_cam[c, :3, :3].T @ poses_true[c, :3, :3]
        angle_deg = float(np.degrees(Rotation.from_matrix(r_err_mat).magnitude()))
        assert angle_deg < 0.2, f"camera {c} rotation error {angle_deg:.3f} deg"
        f_rel_err = abs(float(result.intrinsics[c, 0, 0]) - float(ks_true[c, 0, 0])) / float(ks_true[c, 0, 0])
        assert f_rel_err < 0.01, f"camera {c} focal rel error {f_rel_err:.4f}"

    b1_true = float(np.linalg.norm(poses_true[1, :3, 3] - poses_true[0, :3, 3]))
    b2_true = float(np.linalg.norm(poses_true[2, :3, 3] - poses_true[0, :3, 3]))
    b1_est = float(np.linalg.norm(result.world_T_cam[1, :3, 3] - result.world_T_cam[0, :3, 3]))
    b2_est = float(np.linalg.norm(result.world_T_cam[2, :3, 3] - result.world_T_cam[0, :3, 3]))
    assert (b2_est / b1_est) == pytest.approx(b2_true / b1_true, rel=5e-3)

    # Also verify focal="held" locks intrinsics while still recovering poses accurately.
    result_held: RigCalibrationResult = solve_shared_rig_ba(
        ts_inputs,
        cam_indices,
        init_world_T_cam=poses_init,
        init_intrinsics=ks_true,
        image_size_wh=np.tile(np.array([[img_wh[0], img_wh[1]]], dtype=np.int64), (num_cams, 1)),
        focal="held",
        device="cpu",
        max_iterations=40,
    )
    np.testing.assert_allclose(result_held.intrinsics, ks_true, atol=1e-9)
    for c in range(num_cams):
        angle_deg = float(np.degrees(Rotation.from_matrix(result_held.world_T_cam[c, :3, :3].T @ poses_true[c, :3, :3]).magnitude()))
        assert angle_deg < 0.15


def test_a_camera_without_links_keeps_its_start_and_does_not_disturb_the_others() -> None:
    """Camera 0 is the usual anchor of the world, so without links it would leave the linked cameras with no anchor and no scale."""
    linked_poses: Float64[ndarray, "3 4 4"] = np.tile(np.eye(4, dtype=np.float64), (3, 1, 1))
    linked_poses[1, :3, :3] = Rotation.from_euler("y", -10.0, degrees=True).as_matrix()
    linked_poses[1, :3, 3] = np.array([0.45, 0.05, 0.05])
    linked_poses[2, :3, :3] = Rotation.from_euler("y", -20.0, degrees=True).as_matrix()
    linked_poses[2, :3, 3] = np.array([0.90, -0.05, 0.15])
    k: Float64[ndarray, "3 3"] = np.array([[92.0, 0.0, 60.0], [0.0, 92.0, 48.0], [0.0, 0.0, 1.0]])
    inputs: DenseInputs = _make_synthetic_timestamp(
        poses_true=linked_poses, ks_true=np.tile(k, (3, 1, 1)), img_wh=(120, 96), grid_hw=(10, 12),
        depth_base_m=2.0, slope_x=0.3, slope_y=-0.2, loopmap_scale=1.0, t_idx=0,
    )  # fmt: skip
    start: Float64[ndarray, "3 4 4"] = linked_poses.copy()
    start[1:, :3, 3] += np.array([[0.07, -0.04, 0.05], [-0.06, 0.05, -0.04]])
    stray: Float64[ndarray, "1 4 4"] = np.eye(4)[None].copy()
    stray[0, :3, 3] = np.array([-7.0, 3.0, 5.0])

    def solve(poses: Float64[ndarray, "c 4 4"], cameras: Int64[ndarray, "3"]) -> RigCalibrationResult:
        return solve_shared_rig_ba(
            [inputs], [cameras], init_world_T_cam=poses, init_intrinsics=np.tile(k, (len(poses), 1, 1)),
            image_size_wh=np.tile(np.array([[120, 96]]), (len(poses), 1)), device="cpu",
        )  # fmt: skip

    without: RigCalibrationResult = solve(start, np.array([0, 1, 2]))
    result: RigCalibrationResult = solve(np.concatenate([stray, start]), np.array([1, 2, 3]))

    assert result.refined.tolist() == [False, True, True, True]
    np.testing.assert_array_equal(result.world_T_cam[0], stray[0])
    np.testing.assert_allclose(result.world_T_cam[1:], without.world_T_cam, atol=1e-12)
    np.testing.assert_allclose(result.intrinsics, np.tile(k, (4, 1, 1)))


def test_robust_average_rig_recovers_true_rig_across_sim3_gauges_and_outlier() -> None:
    """Robust Sim(3)-aligned multi-timestamp averaging rejects an outlier timestamp and reduces noise."""
    rng = np.random.default_rng(42)
    num_cams = 4
    poses_true: Float64[ndarray, "4 4 4"] = np.tile(np.eye(4, dtype=np.float64), (num_cams, 1, 1))
    for c in range(num_cams):
        poses_true[c, :3, :3] = Rotation.from_euler("yx", [15.0 * c - 22.5, 5.0 * (c % 2)], degrees=True).as_matrix()
        poses_true[c, :3, 3] = np.array([0.8 * c, 0.2 * (c % 2), 0.15 * c])
    ks_true: Float64[ndarray, "4 3 3"] = np.array(
        [[[500.0 + 10.0 * c, 0.0, 320.0], [0.0, 500.0 + 10.0 * c, 240.0], [0.0, 0.0, 1.0]] for c in range(num_cams)],
        dtype=np.float64,
    )

    n_ts = 11
    poses_ts = np.zeros((n_ts, num_cams, 4, 4), dtype=np.float64)
    ks_ts = np.zeros((n_ts, num_cams, 3, 3), dtype=np.float64)
    for t in range(n_ts):
        s_g = float(rng.uniform(0.5, 2.5))
        r_g = Rotation.random(random_state=rng).as_matrix()
        t_g = rng.uniform(-3.0, 3.0, size=3)
        for c in range(num_cams):
            noise_r = Rotation.from_rotvec(rng.normal(0.0, np.deg2rad(0.4), size=3)).as_matrix()
            noise_t = rng.normal(0.0, 0.005, size=3)
            poses_ts[t, c] = np.eye(4)
            poses_ts[t, c, :3, :3] = r_g @ poses_true[c, :3, :3] @ noise_r
            poses_ts[t, c, :3, 3] = s_g * (r_g @ (poses_true[c, :3, 3] + noise_t)) + t_g
            ks_ts[t, c] = ks_true[c].copy()
            f_noise = float(rng.normal(0.0, 2.0))
            ks_ts[t, c, 0, 0] += f_noise
            ks_ts[t, c, 1, 1] += f_noise
    # Corrupt one outlier timestamp heavily and collapse another timestamp to a single point.
    poses_ts[5, 2, :3, 3] += np.array([4.0, -3.0, 2.0])
    ks_ts[5, :, 0, 0] *= 2.0
    ks_ts[5, :, 1, 1] *= 2.0
    poses_ts[9, :, :3, 3] = 0.0

    avg_poses, avg_ks = robust_average_rig(poses_ts, ks_ts)
    np.testing.assert_allclose(avg_ks[:, 0, 0], ks_true[:, 0, 0], atol=2.5)
    # Check pairwise baseline ratios match ground truth to < 0.3%.
    b_true = np.linalg.norm(poses_true[:, None, :3, 3] - poses_true[None, :, :3, 3], axis=-1)
    b_est = np.linalg.norm(avg_poses[:, None, :3, 3] - avg_poses[None, :, :3, 3], axis=-1)
    tri = np.triu_indices(num_cams, k=1)
    ratios = b_est[tri] / b_true[tri]
    assert float(np.std(ratios) / np.mean(ratios)) < 0.003


def test_robust_average_rig_preserves_stereo_roll_under_independent_sim3() -> None:
    """Two-camera stereo rigs use camera orientations to resolve baseline-axis roll."""
    rng = np.random.default_rng(7)
    poses_true: Float64[ndarray, "2 4 4"] = np.tile(np.eye(4, dtype=np.float64), (2, 1, 1))
    poses_true[1, :3, :3] = Rotation.from_euler("y", -15.0, degrees=True).as_matrix()
    poses_true[1, :3, 3] = np.array([0.6, 0.0, 0.0])
    ks_true: Float64[ndarray, "2 3 3"] = np.tile(
        np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]]), (2, 1, 1)
    )
    poses_ts = np.zeros((5, 2, 4, 4), dtype=np.float64)
    ks_ts = np.tile(ks_true[None], (5, 1, 1, 1))
    for t in range(5):
        s_g = float(rng.uniform(0.5, 2.0))
        r_g = Rotation.random(random_state=rng).as_matrix()
        t_g = rng.uniform(-2.0, 2.0, size=3)
        for c in range(2):
            poses_ts[t, c] = np.eye(4)
            poses_ts[t, c, :3, :3] = r_g @ poses_true[c, :3, :3]
            poses_ts[t, c, :3, 3] = s_g * (r_g @ poses_true[c, :3, 3]) + t_g

    avg_poses, _ = robust_average_rig(poses_ts, ks_ts)
    rel_est = avg_poses[0, :3, :3].T @ avg_poses[1, :3, :3]
    rel_true = poses_true[0, :3, :3].T @ poses_true[1, :3, :3]
    err_deg = float(np.degrees(Rotation.from_matrix(rel_est.T @ rel_true).magnitude()))
    assert err_deg < 1e-4


def test_solve_shared_rig_ba_rejects_disconnected_groups_and_asymmetric_shared_pp() -> None:
    """Disconnected camera components and incompatible principal points under focal='shared' raise ValueError."""
    poses_2: Float64[ndarray, "2 4 4"] = np.tile(np.eye(4, dtype=np.float64), (2, 1, 1))
    poses_2[1, :3, 3] = np.array([0.4, 0.0, 0.0])
    ks_2: Float64[ndarray, "2 3 3"] = np.tile(np.array([[90.0, 0.0, 60.0], [0.0, 90.0, 48.0], [0.0, 0.0, 1.0]]), (2, 1, 1))
    d_ab = _make_synthetic_timestamp(
        poses_true=poses_2, ks_true=ks_2, img_wh=(120, 96), grid_hw=(6, 8), depth_base_m=2.0, slope_x=0.1, slope_y=0.0, loopmap_scale=1.0, t_idx=0
    )
    poses_4: Float64[ndarray, "4 4 4"] = np.tile(np.eye(4, dtype=np.float64), (4, 1, 1))
    ks_4: Float64[ndarray, "4 3 3"] = np.tile(ks_2[0:1], (4, 1, 1))
    with pytest.raises(ValueError, match="disconnected"):
        solve_shared_rig_ba(
            [d_ab, d_ab],
            [np.array([0, 1], dtype=np.int64), np.array([2, 3], dtype=np.int64)],
            init_world_T_cam=poses_4,
            init_intrinsics=ks_4,
            image_size_wh=np.tile(np.array([[120, 96]], dtype=np.int64), (4, 1)),
            focal="held",
            device="cpu",
        )

    ks_asym = ks_2.copy()
    ks_asym[1, 0, 2] = 75.0
    with pytest.raises(ValueError, match="principal points"):
        solve_shared_rig_ba(
            [d_ab],
            [np.array([0, 1], dtype=np.int64)],
            init_world_T_cam=poses_2,
            init_intrinsics=ks_asym,
            image_size_wh=np.tile(np.array([[120, 96]], dtype=np.int64), (2, 1)),
            focal="shared",
            device="cpu",
        )


def test_calibrate_rig_enforces_square_pixels_on_anisotropic_trunk_grid() -> None:
    """Anisotropic patch-16 trunk grid rescaling must enforce fx == fy == sqrt(fx * fy)."""
    from monopriors.models.multiview.dmap_refinement import _rescale_trunk_intrinsics_square

    # Simulate 640x480 image resized to a patch-16 trunk grid of 480x368 (aspect 1.3043 vs 1.3333).
    img_wh = np.array([[640, 480]], dtype=np.int64)
    k_trunk = np.array([[[280.0, 0.0, 240.0], [0.0, 280.0, 184.0], [0.0, 0.0, 1.0]]], dtype=np.float64)
    ks_full = _rescale_trunk_intrinsics_square(k_trunk, grid_hw=(368, 480), image_size_wh=img_wh)
    expected_f = float(np.sqrt((280.0 * 640.0 / 480.0) * (280.0 * 480.0 / 368.0)))
    assert ks_full[0, 0, 0] == pytest.approx(expected_f)
    assert ks_full[0, 1, 1] == pytest.approx(expected_f)
    assert ks_full[0, 0, 2] == pytest.approx(320.0)
    assert ks_full[0, 1, 2] == pytest.approx(240.0)


def test_sample_sync_indices_and_calib_config_validation(tmp_path) -> None:
    assert sample_sync_indices(frame_count=100, num_frames=1, ts_idx=7) == [7]
    indices = sample_sync_indices(frame_count=100, num_frames=15, ts_idx=0)
    assert len(indices) == 15
    assert indices == sorted(set(indices))
    assert indices[0] >= 0 and indices[-1] < 100

    with pytest.raises(ValueError, match="dmap"):
        CalibConfig(
            videos_dir=tmp_path,
            num_calib_frames=15,
            predictor_config=MultiviewPredictorConfig(model_name="loopmap"),
        )
