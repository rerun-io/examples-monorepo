"""Analytic body motion sampled at 500 Hz, including known sensor offsets."""

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

from colsfm.imu import ImuSamples, ImuTrack, preintegrate_rig_frames
from colsfm.run_config import ViBaOptions

BG = np.array([0.004, -0.002, 0.003])
BA = np.array([0.05, -0.03, 0.04])
G = np.array([0.0, 0.0, -9.81])


def motion() -> tuple[ImuTrack, dict[int, pycolmap.Rigid3d]]:
    ns = np.arange(0, 6_000_000_001, 2_000_000, dtype=np.int64)
    t = ns * 1e-9
    frequencies = np.array([1.7, 2.2, 1.3])
    angles = 0.19 * np.sin(t[:, None] * frequencies)
    roll, pitch, _ = angles.T
    dr, dp, dy = (0.19 * frequencies * np.cos(t[:, None] * frequencies)).T
    gyro = np.column_stack(
        [dr - dy * np.sin(pitch), dp * np.cos(roll) + dy * np.cos(pitch) * np.sin(roll), dy * np.cos(pitch) * np.cos(roll) - dp * np.sin(roll)]
    )
    rotations = Rotation.from_euler("xyz", angles)
    positions = np.array([0.8, 0.4, 0.2]) * np.sin(t[:, None] * frequencies)
    accel = rotations.inv().apply(-(frequencies**2) * positions - G)
    poses = {i: pycolmap.Rigid3d(pycolmap.Rotation3d(rotations[k].as_quat()), positions[k]) for i, k in enumerate(range(0, len(t), 100))}
    return ImuTrack(ImuSamples(ns, gyro + BG, accel + BA)), poses


def test_rk4_matches_known_six_axis_motion() -> None:
    track, poses = motion()
    edges = preintegrate_rig_frames(track, {i: i * 200_000_000 for i in poses}, ViBaOptions())
    assert len(edges) == 30
    velocity = np.array([0.8, 0.4, 0.2]) * [1.7, 2.2, 1.3]
    position = np.zeros(3)
    rotation = np.eye(3)
    for edge in edges:
        edge.integrator.reintegrate(np.r_[BG, BA])
        data = edge.integrator.extract()
        position += velocity * 0.2 + G * 0.02 + rotation @ data.delta_p
        velocity += G * 0.2 + rotation @ data.delta_v
        rotation = rotation @ data.delta_R.matrix().T
        np.testing.assert_allclose(position, poses[edge.end].translation, atol=1e-4)
        np.testing.assert_allclose(rotation, poses[edge.end].rotation.matrix(), atol=1e-4)


def test_no_extrapolation_or_long_gaps() -> None:
    track, _ = motion()
    assert not preintegrate_rig_frames(track, {1: -100, 2: 0, 3: 6_000_000_000, 4: 7_000_000_000}, ViBaOptions())


def test_sensor_dropout_skips_affected_interval() -> None:
    track, _ = motion()
    s = track.samples
    keep = (s.t_ns <= 200_000_000) | (s.t_ns >= 350_000_000)
    track = ImuTrack(ImuSamples(s.t_ns[keep], s.gyro[keep], s.accel[keep]))
    assert [(e.start, e.end) for e in preintegrate_rig_frames(track, {7: 0, 19: 200_000_000, 30: 400_000_000}, ViBaOptions())] == [(7, 19)]


def test_frame_boundary_between_samples() -> None:
    track, _ = motion()
    (edge,) = preintegrate_rig_frames(track, {0: 1_000_000, 1: 207_000_000}, ViBaOptions())
    np.testing.assert_allclose(edge.data.delta_t, 0.206, atol=1e-10)


def test_both_ceres_costs_share_the_colmap_problem() -> None:
    import pyceres
    import pycolmap.inertial as inertial

    track, _ = motion()
    (edge,) = preintegrate_rig_frames(track, {0: 0, 1: 200_000_000}, ViBaOptions())
    rec = pycolmap.synthesize_dataset(pycolmap.SyntheticDatasetOptions())
    cfg = pycolmap.BundleAdjustmentConfig()
    for image in rec.reg_image_ids():
        cfg.add_image(image)
    adjuster = pycolmap.create_default_ceres_bundle_adjuster(pycolmap.BundleAdjustmentOptions(), cfg, rec)
    problem = adjuster.problem
    assert isinstance(problem, pyceres.Problem)
    n = problem.num_residual_blocks()
    for cost in [inertial.AnalyticalImuPreintegrationCost(edge.data, G), inertial.AnalyticalVisualCentricImuPreintegrationCost(edge.data, True)]:
        assert isinstance(cost, pyceres.CostFunction)
        problem.add_residual_block(cost, None, [np.ones(size) for size in cost.parameter_block_sizes()])
    assert problem.num_residual_blocks() == n + 2


def test_invalid_noise_is_rejected_before_ceres() -> None:
    import pytest

    with pytest.raises(ValueError,match="sigma"):
        ViBaOptions(bias_prior_sigma_accel=0.0)
    with pytest.raises(ValueError,match="max_imu_gap_s"):
        ViBaOptions(max_imu_gap_s=-1.0)


def test_probe_requires_two_finite_overlapping_samples() -> None:
    from unittest.mock import Mock

    import pyarrow as pa
    from rerun.catalog import DatasetEntry

    from colsfm.imu import IMU, ImuProbeResult, probe_catalog_imu

    vector = [1.0, 2.0, 3.0]
    samples = pa.table({
        "video_time": [0, 1, 2],
        f"{IMU}/gyro:Scalars:scalars": [vector, vector, [np.nan, 0.0, 0.0]],
        f"{IMU}/accel:Scalars:scalars": [None, vector, vector],
    })
    dataset = Mock(spec=DatasetEntry)
    dataset.filter_segments.return_value.filter_contents.return_value.reader.return_value.to_arrow_table.return_value = samples
    assert probe_catalog_imu(dataset, "seg") == ImuProbeResult(None, "no IMU samples")
