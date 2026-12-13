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
    limited = refine_visual_inertial(c.Reconstruction(rec), ref, track, stamps, max_num_iterations=1)
    assert limited and limited.termination == "NO_CONVERGENCE"
    assert limited.iterations == 1
    report = refine_visual_inertial(rec, ref, track, stamps)
    assert report and report.termination == "CONVERGENCE" and report.iterations > 0
    assert report.scale == pytest.approx(1.0)
    assert ate() < min(0.02, before * 0.5)
    np.testing.assert_allclose(report.gravity, G / 9.81, atol=0.003)
    np.testing.assert_allclose(report.gyro_bias, BG, atol=0.001)
    np.testing.assert_allclose(report.accel_bias, BA, atol=0.022)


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
    assert "high_roll_top_k" not in to_json(options)
    assert '"imu"' in to_json(options) and '"vi_ba"' not in to_json(options)


@pytest.mark.parametrize("disabled", [True, False])
def test_visual_only_model_is_byte_identical(capsys: pytest.CaptureFixture[str], tmp_path: Path, disabled: bool, synthetic_rig: SyntheticRig) -> None:
    from dataclasses import replace

    from colsfm.export import write_colmap_model
    from colsfm.reconstruction import build_reconstruction
    from colsfm.stages import run_vi_ba_stage

    baseline = PipelineOptions(input_dir=tmp_path, output_dir=tmp_path / "out")
    if disabled:
        (tmp_path / "frame_source.json").write_text("must never be opened")
    meta = synthetic_rig.frames_meta
    model = build_reconstruction(meta)
    before = write_colmap_model(tmp_path / "main", model.reconstruction)
    report = run_vi_ba_stage(replace(baseline, imu="off" if disabled else "auto"), model, meta)
    after = write_colmap_model(tmp_path / "candidate", model.reconstruction)
    assert report is None
    expected = "off: disabled (--options.imu off)" if disabled else "off (auto): not a catalog input"
    assert f"[colsfm] IMU {expected}" in capsys.readouterr().out.splitlines()
    assert {f.name: f.read_bytes() for f in before.iterdir()} == {f.name: f.read_bytes() for f in after.iterdir()}


@pytest.mark.parametrize(("missing", "reason"), [
    ("samples", "no IMU samples"),
    ("transform", "no rig_T_imu"),
    ("noise", "no noise model (ImuCalibration)"),
    ("shift", "no time shift (ImuTimeShift)"),
    ("nothing", ""),
    ("legacy", ""),
])
def test_catalog_imu_decision(tmp_path: Path, synthetic_rig: SyntheticRig, capsys: pytest.CaptureFixture[str], missing: str, reason: str) -> None:
    from dataclasses import replace
    from unittest.mock import Mock, patch

    import pyarrow as pa
    from rerun.catalog import DatasetEntry

    from colsfm.export import write_colmap_model
    from colsfm.frame_manifest import FRAME_SOURCE_FILE, FrameSourceManifest, write_manifest
    from colsfm.imu import IMU
    from colsfm.reconstruction import build_reconstruction
    from colsfm.run_report import ViBaReport
    from colsfm.stages import run_vi_ba_stage

    options = PipelineOptions(input_dir=tmp_path, output_dir=tmp_path / "out")
    write_manifest(tmp_path / FRAME_SOURCE_FILE, FrameSourceManifest("local", "test", "seg", "video_time", []))
    meta = synthetic_rig.frames_meta
    model = build_reconstruction(meta)
    before = write_colmap_model(tmp_path / "main", model.reconstruction)
    vectors = [[1., 2., 3.], [4., 5., 6.]]
    samples = pa.table({"video_time": [0, 1], f"{IMU}/gyro:Scalars:scalars": vectors, f"{IMU}/accel:Scalars:scalars": vectors})
    if missing == "samples":
        samples = pa.table({})
    columns: dict[str, pa.Array] = {}
    if missing != "transform":
        columns[f"{IMU}:Transform3D:translation"] = pa.array([[[0., 0., 0.]]])
    for name in ("gyro_noise_density", "accel_noise_density", "gyro_bias_random_walk", "accel_bias_random_walk"):
        if missing != "noise" or name != "gyro_bias_random_walk":
            columns[f"{IMU}:simplecv.ImuCalibration:{name}"] = pa.array([[0.01]])
    if missing == "legacy":
        columns[f"{IMU}:applied_time_shift_ns"] = pa.array([[-12]])
    elif missing != "shift":
        columns[f"{IMU}:simplecv.ImuTimeShift:applied_ns"] = pa.array([[0]])
    dataset = Mock(spec=DatasetEntry)
    reader = dataset.filter_segments.return_value.filter_contents.return_value.reader
    reader.side_effect = lambda index: Mock(to_arrow_table=lambda: samples if index else pa.table(columns))
    with patch("rerun.catalog.CatalogClient") as client, patch("colsfm.vi_ba.refine_visual_inertial") as refine:
        refine.return_value = Mock(spec=ViBaReport)
        client.return_value.get_dataset.return_value = dataset
        report = run_vi_ba_stage(options, model, meta)
        lines = capsys.readouterr().out.splitlines()
        if reason:
            assert f"[colsfm] IMU off (auto): {reason}" in lines
            assert report is None
            refine.assert_not_called()
            if missing in ("samples", "transform"):
                with pytest.raises(ValueError, match=f"unavailable: {reason}"):
                    run_vi_ba_stage(replace(options, imu="on"), model, meta)
            else:
                refine.return_value = None
                report = run_vi_ba_stage(replace(options, imu="on"), model, meta)
                assert report is None
                forced = capsys.readouterr().out.splitlines()
                assert "[colsfm] IMU off (on): no covered rig intervals" in forced
                if missing == "noise":
                    assert "[colsfm] IMU on (on): 2 samples, rig_T_imu, default noise model, applied_ns=0" in forced
        else:
            shift = -12 if missing == "legacy" else 0
            assert f"[colsfm] IMU on (auto): 2 samples, rig_T_imu, ImuCalibration, applied_ns={shift}" in lines
            assert report is refine.return_value
            client.reset_mock()
            with patch("colsfm.frame_manifest.read_manifest") as read:
                report = run_vi_ba_stage(replace(options, imu="off"), model, meta)
                read.assert_not_called()
            client.assert_not_called()
            assert report is None
            assert "[colsfm] IMU off: disabled (--options.imu off)" in capsys.readouterr().out.splitlines()
    after = write_colmap_model(tmp_path / "candidate", model.reconstruction)
    assert {f.name: f.read_bytes() for f in before.iterdir()} == {f.name: f.read_bytes() for f in after.iterdir()}
