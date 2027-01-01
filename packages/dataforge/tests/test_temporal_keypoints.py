"""Clean-up of joint tracks: bones keep their length, short gaps close, long ones stay, and filtering keeps the phase."""

import numpy as np

from dataforge.temporal_keypoints import bridge_short_gaps, drop_bone_outliers, responsive_body


def test_a_wrist_that_stretches_the_forearm_is_dropped_and_the_arm_kept() -> None:
    xyz = np.full((60, 133, 3), np.nan, dtype=np.float32)
    for joint, height in ((5, 1.4), (7, 1.1), (9, 0.85)):  # left shoulder, elbow, wrist
        xyz[:, joint] = (0.0, 0.0, height)
    xyz[30, 9, 0] = 0.6
    out = drop_bone_outliers(xyz, np.ones((60, 133), dtype=np.float32))
    assert np.isnan(out[30, 9]).all()
    np.testing.assert_array_equal(np.delete(out[:, [5, 7, 9]], 30, axis=0), np.delete(xyz[:, [5, 7, 9]], 30, axis=0))
    np.testing.assert_array_equal(out[30, [5, 7]], xyz[30, [5, 7]])


def test_short_gaps_are_bridged_with_reduced_confidence_but_long_gaps_stay_missing() -> None:
    positions = np.zeros((30, 1, 3), dtype=np.float32)
    positions[:, 0, 0] = np.arange(30)
    confidence = np.full((30, 1), 0.9, dtype=np.float32)
    positions[2:5] = np.nan
    positions[10:24] = np.nan
    filled, scores, bridged = bridge_short_gaps(positions, confidence, 24.0)
    np.testing.assert_allclose(filled[2:5, 0, 0], [2, 3, 4])
    assert bridged[2:5].all()
    assert (scores[2:5] < 0.9).all()
    assert np.isnan(filled[10:24]).all()
    assert not bridged[10:24].any()


def test_body_filter_is_time_symmetric_and_preserves_fast_motion_phase() -> None:
    t = np.arange(121, dtype=np.float32) / 24.0
    signal = np.zeros((121, 1, 3), dtype=np.float32)
    signal[:, 0, 0] = 0.4 * np.sin(2 * np.pi * t)
    signal[30, 0, 1] = 0.2  # isolated tracking jump, including during fast motion
    filtered = responsive_body(signal, 24.0)
    reverse = responsive_body(signal[::-1].copy(), 24.0)[::-1]
    np.testing.assert_allclose(filtered, reverse, atol=1e-6)
    assert abs(filtered[30, 0, 1]) < 0.02
    # The central periodic peaks must not shift by a frame.
    reference = signal[24:96, 0, 0]
    correlations = [np.dot(reference, filtered[24 + lag:96 + lag, 0, 0]) for lag in range(-3, 4)]
    assert int(np.argmax(correlations)) - 3 == 0
