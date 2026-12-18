"""Unit tests for K1-geometry luma preprocessing, disparity scaling, and flicker metrics."""

from __future__ import annotations

import numpy as np
import torch


def test_prepare_k1_stereo_sample_scales_disparity_and_replicates_luma() -> None:
    from zipstereo_train.data import DEFAULT_DEPTH_METER, K1_HEIGHT, K1_WIDTH, prepare_k1_stereo_sample

    rgb = torch.full((3, 1024, 1024), 128, dtype=torch.uint8)
    # Constant depth = 2.0 m -> codes = 10000 at meter=5000; f=600, B=0.1 -> disp@1024 = 30.0 px.
    depth_codes = torch.full((1024, 1024), 10000, dtype=torch.int32)
    sample = prepare_k1_stereo_sample(
        rgb, rgb, depth_codes, focal_px=600.0, baseline_m=0.1, depth_meter=DEFAULT_DEPTH_METER, augment=False
    )
    assert sample.left_norm.shape == (3, K1_HEIGHT, K1_WIDTH)
    assert sample.right_norm.shape == (3, K1_HEIGHT, K1_WIDTH)
    assert sample.disp_gt.shape == (1, K1_HEIGHT, K1_WIDTH)
    # Deterministic val center crop uses full width 1024 -> scale_x = 544/1024 -> disp = 30 * 544/1024.
    expected_disp: float = 30.0 * (K1_WIDTH / 1024.0)
    assert abs(float(sample.disp_gt.mean().item()) - expected_disp) < 1e-3


def test_flicker_metrics_zero_for_identical_frames_and_positive_for_jitter() -> None:
    from zipstereo_train.k1_eval import compute_flicker_metrics

    d0 = np.full((64, 64), 10.0, dtype=np.float32)
    f_zero = compute_flicker_metrics([d0, d0.copy(), d0.copy()])
    assert f_zero.n_pairs == 2
    assert f_zero.mean_rel_depth_diff == 0.0
    assert f_zero.mean_abs_disp_diff_px == 0.0

    d1 = np.full((64, 64), 11.0, dtype=np.float32)
    f_jit = compute_flicker_metrics([d0, d1])
    assert f_jit.n_pairs == 1
    assert abs(f_jit.mean_abs_disp_diff_px - 1.0) < 1e-5
    assert f_jit.mean_rel_depth_diff > 0.05
