from __future__ import annotations

from pathlib import Path

import numpy as np
import pycolmap as c
import pytest
from serde.json import to_json
from test_imu import BA, BG, G, motion  # pyrefly: ignore[missing-import]

from colsfm.reconstruction import RigReference, camera_sensor_id, vehicle_sensor_id
from colsfm.run_config import PipelineOptions
from colsfm.vi_ba import refine_visual_inertial


@pytest.mark.parametrize(
    ("model", "count", "camera_reference"),
    [
        ("PINHOLE", 1, False),
        ("PINHOLE", 1, True),
        ("PINHOLE", 2, True),
        ("OPENCV_FISHEYE", 2, False),
        ("OPENCV_FISHEYE", 2, True),
    ],
)
def test_joint_solve(camera_reference: bool, model: str, count: int) -> None:
    track, truth = motion()
    rng = np.random.default_rng(32)
    rec = c.Reconstruction()
    rig = c.Rig(rig_id=1)
    cameras = [c.Camera.create_from_model_name(k, model, 350, 640, 480) for k in range(1, count + 1)]
    mounts = [c.Rigid3d(c.Rotation3d(np.array([0.0, 0.0, 0.0, 1.0])), np.array([0.12 * k, 0.02, 0.0])) for k in range(1, count + 1)]
    shared = count == 2 and model == "PINHOLE"
    if shared:
        mounts[1] = mounts[0]
    ref = RigReference(1, mounts[0]) if camera_reference else RigReference(None, c.Rigid3d())
    rig.add_ref_sensor(camera_sensor_id(1) if camera_reference else vehicle_sensor_id())
    for cam, mount in zip(cameras, mounts, strict=True):
        rec.add_camera(cam)
        if cam.camera_id != ref.camera_params_id:
            rig.add_sensor(camera_sensor_id(cam.camera_id), mount.inverse() * ref.vehicle_T_reference)
    rec.add_rig(rig)
    xyz = rng.uniform([-1, -0.6, 4], [1, 0.6, 6], (50, 3))
    tracks = [c.Track() for _ in xyz]
    for i, pose in truth.items():
        frame = c.Frame(frame_id=i, rig_id=1, rig_from_world=(pose * ref.vehicle_T_reference).inverse())
        images = []
        for cam, mount in zip(cameras, mounts, strict=True):
            k = i * count + cam.camera_id
            frame.add_data_id(c.data_t(camera_sensor_id(cam.camera_id), k))
            uv = cam.img_from_cam((pose * mount).inverse() * xyz)
            assert uv is not None
            images.append(c.Image(name=str(k), camera_id=cam.camera_id, image_id=k, keypoints=uv + rng.normal(0, 0.15, uv.shape)))
            for j, point in enumerate(tracks):
                point.add_element(k, j)
        if i:
            assert frame.rig_from_world is not None
            frame.rig_from_world.translation += rng.normal(0, 0.025, 3)
        rec.add_frame(frame)
        rec.register_frame(i)
        for image in images:
            image.frame_id = i
            rec.add_image(image)
    for point, obs in zip(xyz, tracks, strict=True):
        rec.add_point3D(point, obs)

    def ate() -> float:
        poses = ref.world_T_vehicle_by_frame_id(rec)
        return float(np.sqrt(np.mean([np.linalg.norm(poses[i].translation - p.translation) ** 2 for i, p in truth.items()])))

    before = ate()
    stamps = {i: i * 200_000_000 for i in truth}
    before_sensors = {
        (rig_id, sensor): (pose.rotation.quat.copy(), pose.translation.copy())
        for rig_id, rig in rec.rigs.items()
        for sensor, pose in rig.non_ref_sensors.items()
        if pose is not None
    }
    limited = refine_visual_inertial(c.Reconstruction(rec), ref, track, stamps, depth_threshold=300.0, max_num_iterations=1)
    assert limited and limited.termination == "NO_CONVERGENCE"
    assert limited.iterations == 1
    report = refine_visual_inertial(rec, ref, track, stamps, depth_threshold=300.0, refine_camera_model=shared)
    assert report and report.termination == "CONVERGENCE" and report.iterations > 0
    for (rig_id, sensor), (quat, trans) in before_sensors.items():
        after_pose = rec.rig(rig_id).sensor_from_rig(sensor)
        assert after_pose is not None
        if not shared:
            np.testing.assert_array_equal(after_pose.rotation.quat, quat)
        np.testing.assert_array_equal(after_pose.translation, trans)
    assert ate() < min(0.02, before * 0.5)
    np.testing.assert_allclose(report.gravity, G / 9.81, atol=0.003)
    np.testing.assert_allclose(report.gyro_bias, BG, atol=0.001)
    np.testing.assert_allclose(report.accel_bias, BA, atol=0.022)


def test_monocular_scale_warm_start_and_subsampling_recover_metric_scale() -> None:
    """Shared-centre rigs recover large initial scale error (1.20x) and stay accurate under track subsampling."""
    track, truth = motion()
    rng = np.random.default_rng(19)
    rec = c.Reconstruction()
    rig = c.Rig(rig_id=1)
    cam = c.Camera.create_from_model_name(1, "PINHOLE", 350, 640, 480)
    mount = c.Rigid3d(c.Rotation3d(np.array([0.0, 0.0, 0.0, 1.0])), np.array([0.12, 0.02, 0.0]))
    ref = RigReference(1, mount)
    rig.add_ref_sensor(camera_sensor_id(1))
    rec.add_camera(cam)
    rec.add_rig(rig)
    xyz = rng.uniform([-1, -0.6, 4], [1, 0.6, 6], (80, 3))
    tracks = [c.Track() for _ in xyz]
    for i, pose in truth.items():
        frame = c.Frame(frame_id=i, rig_id=1, rig_from_world=(pose * ref.vehicle_T_reference).inverse())
        k = i + 1
        frame.add_data_id(c.data_t(camera_sensor_id(1), k))
        uv = cam.img_from_cam((pose * mount).inverse() * xyz)
        assert uv is not None
        rec.add_frame(frame)
        rec.register_frame(i)
        image = c.Image(name=str(k), camera_id=1, image_id=k, keypoints=uv + rng.normal(0, 0.15, uv.shape))
        image.frame_id = i
        rec.add_image(image)
        for j, point in enumerate(tracks):
            point.add_element(k, j)
    for point, obs in zip(xyz, tracks, strict=True):
        rec.add_point3D(point, obs)

    # Corrupt visual reconstruction scale by +20% (like drifted monocular VIO prior).
    rec.transform(c.Sim3d(1.20, c.Rotation3d(), np.zeros(3)))
    stamps = {i: i * 200_000_000 for i in truth}
    report = refine_visual_inertial(rec, ref, track, stamps, depth_threshold=300.0, subsample_threshold_points=40)
    assert report is not None and report.termination == "CONVERGENCE"
    from colsfm.rigid_fit import align_rigid

    poses = ref.world_T_vehicle_by_frame_id(rec)
    fids = sorted(truth)
    est = np.asarray([poses[i].translation for i in fids], dtype=np.float64)
    gt = np.asarray([truth[i].translation for i in fids], dtype=np.float64)
    fit = align_rigid(est, gt, estimate_scale=False)
    assert fit.rmse_meters < 0.02
    assert abs(fit.would_be_scale - 1.0) < 0.015
    assert rec.compute_mean_reprojection_error() < 0.5


def test_vi_ba_solver_options_selects_sparse_schur_above_1000_frames() -> None:
    """VI-BA explicitly uses SPARSE_SCHUR + TRADITIONAL_DOGLEG even past COLMAP's 1,000-image iterative fallback."""
    import pyceres

    from colsfm.vi_ba import vi_ba_solver_options

    cfg = c.BundleAdjustmentConfig()
    for image_id in range(1, 1051):
        cfg.add_image(image_id)
    ba = c.BundleAdjustmentOptions()
    problem = pyceres.Problem()
    default_solver = pyceres.SolverOptions(ba.ceres.create_solver_options(cfg, problem))
    assert default_solver.linear_solver_type == pyceres.LinearSolverType.ITERATIVE_SCHUR

    solver = vi_ba_solver_options(ba, cfg, problem, num_threads=8, max_num_iterations=60)
    assert solver.linear_solver_type == pyceres.LinearSolverType.SPARSE_SCHUR
    assert solver.sparse_linear_algebra_library_type == pyceres.SparseLinearAlgebraLibraryType.SUITE_SPARSE
    assert solver.trust_region_strategy_type == pyceres.TrustRegionStrategyType.DOGLEG
    assert solver.dogleg_type == pyceres.DoglegType.TRADITIONAL_DOGLEG
    assert not solver.update_state_every_iteration


def test_pyceres_abi_matches_pycolmap_bundle_adjuster() -> None:
    """Catch pybind11 ABI mismatches between pyceres and pycolmap before VI-BA runs."""
    import pyceres

    rec = c.synthesize_dataset(c.SyntheticDatasetOptions())
    cfg = c.BundleAdjustmentConfig()
    for image_id in rec.reg_image_ids():
        cfg.add_image(image_id)
    ba = c.BundleAdjustmentOptions()
    problem = c.create_default_ceres_bundle_adjuster(ba, cfg, rec).problem
    assert isinstance(problem, pyceres.Problem)
    solver = pyceres.SolverOptions(ba.ceres.create_solver_options(cfg, problem))
    assert isinstance(solver, pyceres.SolverOptions)


def test_legacy_options_bytes() -> None:
    options = PipelineOptions(input_dir=Path("in"), output_dir=Path("out"))
    assert options.imu == "auto"
    assert options.matching_backend == "hybrid"
    assert '"imu"' in to_json(options) and '"vi_ba"' not in to_json(options)


@pytest.mark.parametrize("disabled", [True, False])
def test_visual_only_runs_resolve_no_track(capsys: pytest.CaptureFixture[str], tmp_path: Path, disabled: bool) -> None:
    """`off` never opens the frame source; `auto` on a non-catalog input says why it stays visual."""
    from dataclasses import replace

    from colsfm.run_config import resolve_imu

    if disabled:
        (tmp_path / "frame_source.json").write_text("must never be opened")
    assert resolve_imu(replace(PipelineOptions(input_dir=tmp_path, output_dir=tmp_path / "out"), imu="off" if disabled else "auto")) is None
    expected = "off: disabled (--options.imu off)" if disabled else "off (auto): not a catalog input"
    assert f"[colsfm] IMU {expected}" in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize(
    ("missing", "reason"),
    [
        ("samples", "no IMU samples"),
        ("transform", "no rig_T_imu"),
        ("noise", "no noise model (ImuCalibration)"),
        ("shift", "no time shift (ImuTimeShift)"),
        ("nothing", ""),
        ("legacy", ""),
    ],
)
def test_imu_track_decision(missing: str, reason: str) -> None:
    """`auto` needs every static record; `on` falls back to the default noise model; statics are read before samples."""
    import pyarrow as pa

    from colsfm.imu import DEFAULT_NOISE, IMU, ImuTrack, imu_track

    vectors = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    samples = pa.table({"video_time": [0, 1], f"{IMU}/gyro:Scalars:scalars": vectors, f"{IMU}/accel:Scalars:scalars": vectors})
    if missing == "samples":
        samples = pa.table({})
    columns: dict[str, pa.Array] = {}
    if missing != "transform":
        columns[f"{IMU}:Transform3D:translation"] = pa.array([[[0.0, 0.0, 0.0]]])
    for name in ("gyro_noise_density", "accel_noise_density", "gyro_bias_random_walk", "accel_bias_random_walk"):
        if missing != "noise" or name != "gyro_bias_random_walk":
            columns[f"{IMU}:simplecv.ImuCalibration:{name}"] = pa.array([[0.01]])
    if missing == "legacy":
        columns[f"{IMU}:applied_time_shift_ns"] = pa.array([[-12]])
    elif missing != "shift":
        columns[f"{IMU}:simplecv.ImuTimeShift:applied_ns"] = pa.array([[0]])
    statics = pa.table(columns)
    reads: list[int] = []

    def read_samples() -> pa.Table:
        reads.append(1)
        return samples

    auto = imu_track(statics, read_samples)
    if not reason:
        assert isinstance(auto, ImuTrack)
        assert auto.description == f"2 samples, rig_T_imu, ImuCalibration, applied_ns={-12 if missing == 'legacy' else 0}"
        return
    assert auto == reason
    assert reads == ([1] if missing == "samples" else [])
    forced = imu_track(statics, read_samples, require_full_metadata=False)
    if missing in ("samples", "transform"):
        assert forced == reason
    else:
        assert isinstance(forced, ImuTrack)
        if missing == "noise":
            assert forced.noise == DEFAULT_NOISE
            assert forced.description == "2 samples, rig_T_imu, default noise model, applied_ns=0"


def test_resolve_run_rejects_imu_on_before_creating_workspace(tmp_path: Path) -> None:
    """`--options.imu on` fails inside `resolve_run`, before any workspace or visual stage starts."""
    from colsfm.run_config import resolve_run

    output_dir = tmp_path / "never_created"
    options = PipelineOptions(
        input_dir=tmp_path,
        output_dir=output_dir,
        features_backend="pycolmap",
        matching_backend="pycolmap",
        imu="on",
    )
    with pytest.raises(ValueError, match="unavailable: not a catalog input"):
        resolve_run(options)
    assert not output_dir.exists()


def test_shared_centre_pinhole_rig_refines_principal_point_and_focal_with_subsampling() -> None:
    """Shared-centre >=4-camera pinhole rigs recover perturbed (fx, cx) and keep unselected points clean."""
    from scipy.spatial.transform import Rotation

    track, truth = motion()
    rng = np.random.default_rng(77)
    rec = c.Reconstruction()
    rig = c.Rig(rig_id=1)
    yaws_deg: list[float] = [0.0, 90.0, 180.0, 270.0]
    true_cams = [c.Camera.create_from_model_name(k + 1, "PINHOLE", 350.0, 640, 480) for k in range(4)]
    perturbed_cams = [c.Camera.create_from_model_name(k + 1, "PINHOLE", 350.0, 640, 480) for k in range(4)]
    perturbed_cams[0].params = np.array([356.0, 350.0, 324.0, 240.0], dtype=np.float64)
    perturbed_cams[2].params = np.array([345.0, 350.0, 316.0, 242.0], dtype=np.float64)
    origin = np.array([0.05, 0.01, 0.0], dtype=np.float64)
    mounts = [
        c.Rigid3d(c.Rotation3d(Rotation.from_euler("y", yaw, degrees=True).as_quat()), origin.copy())
        for yaw in yaws_deg
    ]
    ref = RigReference(1, mounts[0])
    rig.add_ref_sensor(camera_sensor_id(1))
    for cam, mount in zip(perturbed_cams, mounts, strict=True):
        rec.add_camera(cam)
        if cam.camera_id != 1:
            rig.add_sensor(camera_sensor_id(cam.camera_id), mount.inverse() * ref.vehicle_T_reference)
    rec.add_rig(rig)

    # Create 3D points surrounding the rig on all 4 sides.
    pts_list: list[np.ndarray] = []
    for yaw in yaws_deg:
        r_mat = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
        local = rng.uniform([-1.5, -0.8, 3.5], [1.5, 0.8, 6.0], (30, 3))
        pts_list.append(local @ r_mat.T)
    xyz = np.vstack(pts_list)
    tracks = [c.Track() for _ in xyz]

    for i, pose in truth.items():
        frame = c.Frame(frame_id=i, rig_id=1, rig_from_world=(pose * ref.vehicle_T_reference).inverse())
        images: list[c.Image] = []
        for tcam, mount in zip(true_cams, mounts, strict=True):
            img_id = i * 4 + tcam.camera_id
            frame.add_data_id(c.data_t(camera_sensor_id(tcam.camera_id), img_id))
            cam_pts = (pose * mount).inverse() * xyz
            in_front = cam_pts[:, 2] > 0.5
            uv_all = tcam.img_from_cam(cam_pts[in_front])
            assert uv_all is not None
            in_img = (uv_all[:, 0] >= 10) & (uv_all[:, 0] <= 630) & (uv_all[:, 1] >= 10) & (uv_all[:, 1] <= 470)
            pt_indices = np.flatnonzero(in_front)[in_img]
            kps = uv_all[in_img] + rng.normal(0.0, 0.1, (int(np.sum(in_img)), 2))
            img = c.Image(name=str(img_id), camera_id=tcam.camera_id, image_id=img_id, keypoints=kps)
            img.frame_id = i
            images.append(img)
            for kp_idx, pt_idx in enumerate(pt_indices.tolist()):
                tracks[pt_idx].add_element(img_id, kp_idx)
        rec.add_frame(frame)
        rec.register_frame(i)
        for img in images:
            rec.add_image(img)
    for pt, tr in zip(xyz, tracks, strict=True):
        if tr.length() >= 2:
            rec.add_point3D(pt, tr)

    # Perturb global scale by +15% to exercise both warm-start and unselected-point rigid sync.
    rec.transform(c.Sim3d(1.15, c.Rotation3d(), np.zeros(3)))
    stamps = {i: i * 200_000_000 for i in truth}
    report = refine_visual_inertial(rec, ref, track, stamps, depth_threshold=300.0, subsample_threshold_points=40)
    assert report is not None and report.termination == "CONVERGENCE"
    # Perturbed cx/fx should move strongly back toward truth (350, 320), and all points stay clean.
    assert abs(float(rec.camera(1).params[2]) - 320.0) < 1.5
    assert abs(float(rec.camera(1).params[0]) - 350.0) < 2.0
    assert rec.compute_mean_reprojection_error() < 1.0
    # Shared-centre translations must remain zero.
    for _sensor, pose in rec.rig(1).non_ref_sensors.items():
        assert pose is not None
        np.testing.assert_allclose(pose.translation, np.zeros(3), atol=1e-9)


def test_has_usable_sqrt_info_rejects_near_zero_and_non_finite() -> None:
    """Guard rejects matrices Eigen's `isZero()` would reject as well as NaN/Inf."""
    import pycolmap.inertial as inertial

    from colsfm.imu import has_usable_sqrt_info

    data = inertial.PreintegratedImuData()
    data.sqrt_info = np.zeros((15, 15), dtype=np.float64)
    assert not has_usable_sqrt_info(data)
    data.sqrt_info = np.full((15, 15), 1e-13, dtype=np.float64)
    assert not has_usable_sqrt_info(data)
    data.sqrt_info = np.eye(15, dtype=np.float64)
    assert has_usable_sqrt_info(data)
    bad = np.eye(15, dtype=np.float64)
    bad[0, 0] = np.nan
    data.sqrt_info = bad
    assert not has_usable_sqrt_info(data)
