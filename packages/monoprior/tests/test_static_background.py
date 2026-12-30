"""Unit tests for static-background confidence-weighted temporal median depth."""

import numpy as np
import pytest
from jaxtyping import Bool, Float32, UInt8
from numpy import ndarray

from monopriors.models.rig_depth.static_background import (
    StaticBackgroundResult,
    apply_persistent_background,
    compute_motion_mask,
    estimate_static_background,
)


def test_weighted_temporal_median_recovers_static_plane_and_ignores_foreground() -> None:
    """Confidence-weighted median recovers true background depth despite outliers and moving foreground."""
    num_t, num_s, h, w = 7, 2, 8, 10
    true_bg: Float32[ndarray, "s h w"] = np.stack(
        [np.full((h, w), 3.0, dtype=np.float32), np.full((h, w), 4.5, dtype=np.float32)]
    )
    depths: Float32[ndarray, "t s h w"] = np.broadcast_to(true_bg[None], (num_t, num_s, h, w)).copy()
    conf: Float32[ndarray, "t s h w"] = np.full((num_t, num_s, h, w), 10.0, dtype=np.float32)
    fg_mask: Bool[ndarray, "t s h w"] = np.zeros((num_t, num_s, h, w), dtype=bool)

    # Inject a moving foreground occluder at 1.2 m in frames 0..3 over a 4x4 patch in cam 0.
    fg_mask[:4, 0, 2:6, 2:6] = True
    depths[:4, 0, 2:6, 2:6] = 1.2
    conf[:4, 0, 2:6, 2:6] = 50.0  # High confidence foreground must still be excluded by mask.

    # Inject low-confidence depth blunders in 2 frames of cam 1; high-confidence frames must win.
    depths[:2, 1, :, :] = 9.0
    conf[:2, 1, :, :] = 0.5
    # High confidence on frame 2 at 4.5 m dominates.
    conf[2:, 1, :, :] = 20.0

    result: StaticBackgroundResult = estimate_static_background(depths, conf, fg_mask)

    assert result.depth_m.shape == (num_s, h, w)
    assert result.confidence.shape == (num_s, h, w)
    assert result.valid_count.shape == (num_s, h, w)
    np.testing.assert_allclose(result.depth_m[0], 3.0, atol=1e-5)
    np.testing.assert_allclose(result.depth_m[1], 4.5, atol=1e-5)
    assert int(result.valid_count[0, 3, 3]) == 3  # 7 total - 4 foreground frames
    assert int(result.valid_count[0, 0, 0]) == 7


def test_weighted_median_respects_unequal_weights_and_even_ties() -> None:
    """Weighted median matches exact analytic definition on unequal weights and symmetric ties."""
    # Pixel (0, 0): values [1.0, 2.0, 10.0] with weights [1.0, 10.0, 1.0] -> 2.0
    # Pixel (0, 1): values [1.0, 3.0] with equal weights [2.0, 2.0] and 1 invalid frame -> 2.0 (tie midpoint)
    # Pixel (0, 2): all invalid -> 0.0, conf 0.0, count 0
    depths: Float32[ndarray, "3 1 1 3"] = np.array(
        [[[[1.0, 1.0, 0.0]]], [[[2.0, 3.0, np.nan]]], [[[10.0, -1.0, 2.0]]]], dtype=np.float32
    )
    conf: Float32[ndarray, "3 1 1 3"] = np.array(
        [[[[1.0, 2.0, 5.0]]], [[[10.0, 2.0, 5.0]]], [[[1.0, 2.0, 0.0]]]], dtype=np.float32
    )

    result: StaticBackgroundResult = estimate_static_background(depths, conf)

    assert float(result.depth_m[0, 0, 0]) == pytest.approx(2.0)
    assert float(result.depth_m[0, 0, 1]) == pytest.approx(2.0)
    assert float(result.depth_m[0, 0, 2]) == 0.0
    assert float(result.confidence[0, 0, 2]) == 0.0
    assert int(result.valid_count[0, 0, 2]) == 0


def test_min_observations_filters_under_observed_pixels() -> None:
    depths: Float32[ndarray, "3 1 2 2"] = np.full((3, 1, 2, 2), 2.5, dtype=np.float32)
    conf: Float32[ndarray, "3 1 2 2"] = np.ones((3, 1, 2, 2), dtype=np.float32)
    fg: Bool[ndarray, "3 1 2 2"] = np.zeros((3, 1, 2, 2), dtype=bool)
    fg[:2, 0, 0, 0] = True  # only 1 static observation at (0, 0)

    result: StaticBackgroundResult = estimate_static_background(depths, conf, fg, min_observations=2)

    assert float(result.depth_m[0, 0, 0]) == 0.0
    assert float(result.depth_m[0, 0, 1]) == pytest.approx(2.5)


def test_apply_persistent_background_reduces_static_flicker_and_preserves_foreground() -> None:
    """Static background pixels snap to persistent depth while moving foreground keeps per-frame depth."""
    rng = np.random.default_rng(42)
    num_t, num_s, h, w = 10, 1, 12, 12
    true_bg: float = 3.0
    noise: Float32[ndarray, "t s h w"] = rng.normal(0.0, 0.05, size=(num_t, num_s, h, w)).astype(np.float32)
    depths: Float32[ndarray, "t s h w"] = np.float32(true_bg) + noise
    conf: Float32[ndarray, "t s h w"] = np.full((num_t, num_s, h, w), 5.0, dtype=np.float32)
    fg: Bool[ndarray, "t s h w"] = np.zeros((num_t, num_s, h, w), dtype=bool)
    fg[:, 0, 4:8, 4:8] = True
    depths[:, 0, 4:8, 4:8] = 1.4

    bg: StaticBackgroundResult = estimate_static_background(depths, conf, fg)
    stabilized: list[Float32[ndarray, "s h w"]] = []
    for t in range(num_t):
        out_d, _ = apply_persistent_background(depths[t], conf[t], bg, foreground_mask=fg[t])
        stabilized.append(out_d)
    stacked: Float32[ndarray, "t s h w"] = np.stack(stabilized)

    # Static pixels have zero frame-to-frame flicker after applying persistent background.
    static_diffs: Float32[ndarray, "9"] = np.abs(np.diff(stacked[:, 0, 0, 0]))
    assert float(static_diffs.max()) == 0.0
    # Foreground pixels remain at their per-frame depth of 1.4 m.
    np.testing.assert_allclose(stacked[:, 0, 5, 5], 1.4, atol=1e-5)


def test_compute_motion_mask_flags_moving_patch_without_external_segmentation() -> None:
    """Photometric + depth motion mask catches a moving foreground patch across frames."""
    num_t, num_s, h, w = 5, 1, 16, 16
    rgb: UInt8[ndarray, "t s h w 3"] = np.full((num_t, num_s, h, w, 3), 120, dtype=np.uint8)
    depths: Float32[ndarray, "t s h w"] = np.full((num_t, num_s, h, w), 3.0, dtype=np.float32)
    # Moving bright box at a different position in each frame.
    for t in range(num_t):
        c0: int = 2 * t
        rgb[t, 0, 4:8, c0 : c0 + 3] = 240
        depths[t, 0, 4:8, c0 : c0 + 3] = 1.5

    mask: Bool[ndarray, "t s h w"] = compute_motion_mask(rgb, depths)

    assert mask[0, 0, 5, 1]
    assert mask[2, 0, 5, 5]
    assert not mask[:, 0, 0, 0].any()


def test_static_background_confidence_is_median_and_sanitizes_nan() -> None:
    """Skewed confidence weights produce their exact median (not mean), and NaN conf is sanitized on merge."""
    depths: Float32[ndarray, "3 1 1 1"] = np.array([[[[2.0]]], [[[2.0]]], [[[2.0]]]], dtype=np.float32)
    confs: Float32[ndarray, "3 1 1 1"] = np.array([[[[1.0]]], [[[2.0]]], [[[100.0]]]], dtype=np.float32)
    bg: StaticBackgroundResult = estimate_static_background(depths, confs)
    assert float(bg.confidence[0, 0, 0]) == pytest.approx(2.0)

    nan_depth: Float32[ndarray, "1 1 1"] = np.array([[[np.nan]]], dtype=np.float32)
    nan_conf: Float32[ndarray, "1 1 1"] = np.array([[[np.nan]]], dtype=np.float32)
    merged_d, merged_c = apply_persistent_background(nan_depth, nan_conf, bg)
    assert float(merged_d[0, 0, 0]) == pytest.approx(2.0)
    assert float(merged_c[0, 0, 0]) == pytest.approx(2.0)


def test_the_background_brings_its_own_confidence() -> None:
    """The confidence of a depth that the background replaces says nothing about the background."""
    background = StaticBackgroundResult(np.full((1, 1, 2), 2.0, np.float32), np.full((1, 1, 2), 3.0, np.float32), np.ones((1, 1, 2), np.int64))
    foreground: Bool[ndarray, "1 1 2"] = np.array([[[False, True]]])

    depth, confidence = apply_persistent_background(
        np.full((1, 1, 2), 9.0, np.float32), np.full((1, 1, 2), 50.0, np.float32), background, foreground
    )

    assert depth.tolist() == [[[2.0, 9.0]]]
    assert confidence.tolist() == [[[3.0, 50.0]]]
