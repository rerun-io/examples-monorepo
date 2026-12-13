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
from colsfm.run_config import PipelineOptions, ViBaOptions
from colsfm.vi_ba import refine_visual_inertial


@pytest.mark.parametrize(
    ("model", "count", "camera_reference", "visual_scale"),
    [
        ("PINHOLE", 1, False, 1.0),
        ("PINHOLE", 1, True, 1.0),
        ("OPENCV_FISHEYE", 2, False, 1.0),
        ("OPENCV_FISHEYE", 2, True, 1.0),
        ("PINHOLE", 1, True, 2.0),
    ],
)
def test_joint_solve(camera_reference: bool, model: str, count: int, visual_scale: float) -> None:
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

    if visual_scale != 1.0:
        rec.transform(c.Sim3d(visual_scale, c.Rotation3d(), np.zeros(3)))
    before = ate()
    stamps = {i: i * 200_000_000 for i in truth}
    limited = refine_visual_inertial(c.Reconstruction(rec), ref, track, stamps, ViBaOptions(max_num_iterations=1))
    assert limited and limited.termination == "NO_CONVERGENCE"
    assert limited.iterations == 1
    report = refine_visual_inertial(rec, ref, track, stamps, ViBaOptions(optimize_scale=visual_scale != 1.0))
    assert report and report.termination == "CONVERGENCE" and report.iterations > 0
    assert report.scale == pytest.approx(1.0 / visual_scale, abs=0.01)
    assert ate() < min(0.02, before * 0.5)
    np.testing.assert_allclose(report.gravity, G / 9.81, atol=0.003)
    np.testing.assert_allclose(report.gyro_bias, BG, atol=0.001)
    np.testing.assert_allclose(report.accel_bias, BA, atol=0.022)


def test_legacy_options_bytes() -> None:
    options = PipelineOptions(input_dir=Path("in"), output_dir=Path("out"))
    assert not options.use_imu
    assert options.matching_backend == "flexglue"
    assert "high_roll_top_k" not in to_json(options) and "raco_pinhole_max_side" not in to_json(options)
    assert '"use_imu"' not in to_json(options) and '"vi_ba"' not in to_json(options)


@pytest.mark.parametrize("request_imu", [True, False])
def test_visual_only_options_are_byte_identical(tmp_path: Path, request_imu: bool, synthetic_rig: SyntheticRig) -> None:
    from dataclasses import replace

    from colsfm.export import write_colmap_model
    from colsfm.reconstruction import build_reconstruction
    from colsfm.stages import run_vi_ba_stage

    baseline = PipelineOptions(input_dir=tmp_path, output_dir=tmp_path / "out")
    if not request_imu:
        (tmp_path / "frame_source.json").write_text("must never be opened")
    meta = synthetic_rig.frames_meta
    model = build_reconstruction(meta)
    before = write_colmap_model(tmp_path / "main", model.reconstruction)
    effective, report = run_vi_ba_stage(replace(baseline, use_imu=request_imu), model, meta)
    after = write_colmap_model(tmp_path / "candidate", model.reconstruction)
    assert report is None
    assert to_json(effective).encode() == to_json(baseline).encode()
    assert {f.name: f.read_bytes() for f in before.iterdir()} == {f.name: f.read_bytes() for f in after.iterdir()}
