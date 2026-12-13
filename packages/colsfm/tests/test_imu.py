"""Analytic body motion sampled at 500 Hz, including known sensor offsets."""

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

from colsfm.imu import ImuTrack, preintegrate_rig_frames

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
    return ImuTrack(ns, gyro + BG, accel + BA), poses


def test_rk4_matches_known_six_axis_motion() -> None:
    track, poses = motion()
    edges = preintegrate_rig_frames(track, {i: i * 200_000_000 for i in poses})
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
    assert not preintegrate_rig_frames(track, {1: -100, 2: 0, 3: 6_000_000_000, 4: 7_000_000_000})


def test_sensor_dropout_skips_affected_interval() -> None:
    track, _ = motion()
    keep = (track.t_ns <= 200_000_000) | (track.t_ns >= 350_000_000)
    track = ImuTrack(track.t_ns[keep], track.gyro[keep], track.accel[keep])
    assert [(e.start, e.end) for e in preintegrate_rig_frames(track, {7: 0, 19: 200_000_000, 30: 400_000_000})] == [(7, 19)]


def test_frame_boundary_between_samples() -> None:
    track, _ = motion()
    (edge,) = preintegrate_rig_frames(track, {0: 1_000_000, 1: 207_000_000})
    np.testing.assert_allclose(edge.data.delta_t, 0.206, atol=1e-10)


def test_both_ceres_costs_share_the_colmap_problem() -> None:
    import pyceres
    import pycolmap.inertial as inertial

    track, _ = motion()
    (edge,) = preintegrate_rig_frames(track, {0: 0, 1: 200_000_000})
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


def test_paired_samples_requires_two_finite_overlapping_samples() -> None:
    import pyarrow as pa

    from colsfm.imu import IMU, ImuUnavailable, imu_from_tables, paired_samples

    vector = [1.0, 2.0, 3.0]
    samples = pa.table({
        "video_time": [0, 1, 2],
        f"{IMU}/gyro:Scalars:scalars": [vector, vector, [np.nan, 0.0, 0.0]],
        f"{IMU}/accel:Scalars:scalars": [None, vector, vector],
    })
    assert paired_samples(samples) is None
    statics = pa.table({
        f"{IMU}:Transform3D:translation": [[[0.0, 0.0, 0.0]]],
        f"{IMU}:simplecv.ImuCalibration:gyro_noise_density": [[0.01]],
        f"{IMU}:simplecv.ImuCalibration:accel_noise_density": [[0.01]],
        f"{IMU}:simplecv.ImuCalibration:gyro_bias_random_walk": [[0.01]],
        f"{IMU}:simplecv.ImuCalibration:accel_bias_random_walk": [[0.01]],
        f"{IMU}:simplecv.ImuTimeShift:applied_ns": [[0]],
    })
    assert imu_from_tables(samples, statics) == ImuUnavailable("no IMU samples")


def test_pure_static_imu_table_parsers() -> None:
    import pyarrow as pa

    from colsfm.imu import DEFAULT_NOISE, IMU, ImuNoiseModel, ImuUnavailable, applied_shift, noise_model, rig_T_imu

    empty = pa.table({})
    assert rig_T_imu(empty) is None
    assert noise_model(empty, require_full_metadata=True) == ImuUnavailable("no noise model (ImuCalibration)")
    assert noise_model(empty, require_full_metadata=False) == (DEFAULT_NOISE, "default noise model")
    assert applied_shift(empty) is None

    legacy = pa.table({
        f"{IMU}:Transform3D:translation": [[[0.1, -0.2, 0.3]]],
        f"{IMU}:applied_time_shift_ns": [[-12]],
        f"{IMU}:simplecv.ImuCalibration:gyro_noise_density": [[0.001]],
        f"{IMU}:simplecv.ImuCalibration:accel_noise_density": [[0.02]],
        f"{IMU}:simplecv.ImuCalibration:gyro_bias_random_walk": [[0.0005]],
        f"{IMU}:simplecv.ImuCalibration:accel_bias_random_walk": [[0.01]],
    })
    mount = rig_T_imu(legacy)
    assert mount is not None
    np.testing.assert_allclose(mount.translation, [0.1, -0.2, 0.3])
    assert applied_shift(legacy) == -12
    assert noise_model(legacy, require_full_metadata=True) == (ImuNoiseModel(0.001, 0.02, 0.0005, 0.01), "ImuCalibration")
