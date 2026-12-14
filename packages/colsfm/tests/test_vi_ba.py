from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pycolmap as c
import pytest
from serde.json import to_json

if TYPE_CHECKING:
    from mapping_helpers import SyntheticRig  # pyrefly: ignore[missing-import]

from test_imu import BA, BG, G, motion  # pyrefly: ignore[missing-import]

from colsfm.reconstruction import RigReference, camera_sensor_id, vehicle_sensor_id
from colsfm.run_config import PipelineOptions
from colsfm.vi_ba import refine_visual_inertial


@pytest.mark.parametrize(
    ("model", "count", "camera_reference"),
    [
        ("PINHOLE", 1, False),
        ("PINHOLE", 1, True),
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
    report = refine_visual_inertial(rec, ref, track, stamps, depth_threshold=300.0)
    assert report and report.termination == "CONVERGENCE" and report.iterations > 0
    for (rig_id, sensor), (quat, trans) in before_sensors.items():
        after_pose = rec.rig(rig_id).sensor_from_rig(sensor)
        assert after_pose is not None
        np.testing.assert_array_equal(after_pose.rotation.quat, quat)
        np.testing.assert_array_equal(after_pose.translation, trans)
    assert ate() < min(0.02, before * 0.5)
    np.testing.assert_allclose(report.gravity, G / 9.81, atol=0.003)
    np.testing.assert_allclose(report.gyro_bias, BG, atol=0.001)
    np.testing.assert_allclose(report.accel_bias, BA, atol=0.022)


def test_subsampled_landmarks_matches_full_solve() -> None:
    """Observation-budgeted VI-BA with scaled IMU weights, rigid point transport, and point refinement agrees with full VI-BA."""
    track, truth = motion()
    rng = np.random.default_rng(7)
    rec = c.Reconstruction()
    rig = c.Rig(rig_id=1)
    cam = c.Camera.create_from_model_name(1, "PINHOLE", 350, 640, 480)
    mount = c.Rigid3d(c.Rotation3d(np.array([0.0, 0.0, 0.0, 1.0])), np.array([0.12, 0.02, 0.0]))
    ref = RigReference(1, mount)
    rig.add_ref_sensor(camera_sensor_id(1))
    rec.add_camera(cam)
    rec.add_rig(rig)
    xyz = rng.uniform([-1, -0.6, 4], [1, 0.6, 6], (120, 3))
    tracks = [c.Track() for _ in xyz]
    for i, pose in truth.items():
        frame = c.Frame(frame_id=i, rig_id=1, rig_from_world=(pose * ref.vehicle_T_reference).inverse())
        k = i + 1
        frame.add_data_id(c.data_t(camera_sensor_id(1), k))
        uv = cam.img_from_cam((pose * mount).inverse() * xyz)
        assert uv is not None
        image = c.Image(name=str(k), camera_id=1, image_id=k, keypoints=uv + rng.normal(0, 0.15, uv.shape))
        for j, point in enumerate(tracks):
            point.add_element(k, j)
        if i:
            assert frame.rig_from_world is not None
            frame.rig_from_world.translation += rng.normal(0, 0.025, 3)
        rec.add_frame(frame)
        rec.register_frame(i)
        image.frame_id = i
        rec.add_image(image)
    for point, obs in zip(xyz, tracks, strict=True):
        rec.add_point3D(point, obs)

    stamps = {i: i * 200_000_000 for i in truth}
    rec_full = c.Reconstruction(rec)
    rec_sub = c.Reconstruction(rec)
    full_report = refine_visual_inertial(rec_full, ref, track, stamps, depth_threshold=300.0)
    sub_report = refine_visual_inertial(rec_sub, ref, track, stamps, depth_threshold=300.0, max_observations=rec_sub.compute_num_observations() // 3)
    assert full_report and full_report.termination == "CONVERGENCE"
    assert sub_report and sub_report.termination == "CONVERGENCE"
    assert rec_sub.num_points3D() == rec_full.num_points3D()
    poses_full = ref.world_T_vehicle_by_frame_id(rec_full)
    poses_sub = ref.world_T_vehicle_by_frame_id(rec_sub)
    max_diff_m = max(float(np.linalg.norm(poses_sub[i].translation - poses_full[i].translation)) for i in truth)
    assert max_diff_m < 0.01
    np.testing.assert_allclose(sub_report.gravity, full_report.gravity, atol=0.002)
    np.testing.assert_allclose(sub_report.gyro_bias, full_report.gyro_bias, atol=0.001)
    np.testing.assert_allclose(sub_report.accel_bias, full_report.accel_bias, atol=0.022)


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
def test_visual_only_model_is_byte_identical(capsys: pytest.CaptureFixture[str], tmp_path: Path, disabled: bool, synthetic_rig: SyntheticRig) -> None:
    from dataclasses import replace

    from conftest import colmap_model_bytes  # pyrefly: ignore[missing-import]

    from colsfm.reconstruction import build_reconstruction
    from colsfm.run_config import resolve_imu
    from colsfm.stages import run_vi_ba_stage

    baseline = PipelineOptions(input_dir=tmp_path, output_dir=tmp_path / "out")
    if disabled:
        (tmp_path / "frame_source.json").write_text("must never be opened")
    meta = synthetic_rig.frames_meta
    model = build_reconstruction(meta)
    before = colmap_model_bytes(tmp_path, "main", model.reconstruction)
    options = replace(baseline, imu="off" if disabled else "auto")
    track = resolve_imu(options)
    report = run_vi_ba_stage(options, model, meta, track, depth_threshold=300.0)
    after = colmap_model_bytes(tmp_path, "candidate", model.reconstruction)
    assert track is None and report is None
    expected = "off: disabled (--options.imu off)" if disabled else "off (auto): not a catalog input"
    assert f"[colsfm] IMU {expected}" in capsys.readouterr().out.splitlines()
    assert before == after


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
def test_imu_from_tables_decision(missing: str, reason: str) -> None:
    import pyarrow as pa

    from colsfm.imu import IMU, ImuTrack, ImuUnavailable, imu_from_tables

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

    auto_outcome = imu_from_tables(samples, statics, require_full_metadata=True)
    if reason:
        assert auto_outcome == ImuUnavailable(reason)
        forced_outcome = imu_from_tables(samples, statics, require_full_metadata=False)
        if missing in ("samples", "transform"):
            assert forced_outcome == ImuUnavailable(reason)
        else:
            assert isinstance(forced_outcome, ImuTrack)
            if missing == "noise":
                assert forced_outcome.description == "2 samples, rig_T_imu, default noise model, applied_ns=0"
    else:
        shift = -12 if missing == "legacy" else 0
        assert isinstance(auto_outcome, ImuTrack)
        assert auto_outcome.description == f"2 samples, rig_T_imu, ImuCalibration, applied_ns={shift}"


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


def test_probe_catalog_imu_skips_sample_query_when_static_metadata_missing() -> None:
    """Static metadata is checked before querying high-rate gyro/accel streams."""
    from unittest.mock import Mock

    import pyarrow as pa
    from rerun.catalog import DatasetEntry

    from colsfm.catalog import probe_catalog_imu
    from colsfm.imu import ImuUnavailable

    dataset = Mock(spec=DatasetEntry)
    queried_indexes: list[str | None] = []

    def fake_reader(*, index: str | None) -> Mock:
        queried_indexes.append(index)
        return Mock(to_arrow_table=lambda: pa.table({}))

    dataset.filter_segments.return_value.filter_contents.return_value.reader.side_effect = fake_reader
    assert probe_catalog_imu(dataset, "seg") == ImuUnavailable("no rig_T_imu")
    assert queried_indexes == [None]
