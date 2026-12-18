"""Unit tests for spatial disparity, edge gradient, and Temporal Gradient Matching (TGM) losses."""

from __future__ import annotations

import torch


def test_stereo_disparity_loss_zero_on_exact_match_and_ignores_invalid() -> None:
    from zipstereo_train.losses import stereo_disparity_loss

    gt = torch.full((2, 1, 64, 64), 24.0)
    gt[:, :, :8, :] = 0.0  # invalid sky
    gt[:, :, 8:12, :] = 200.0  # out-of-range > max_disp
    pred = gt.clone()
    pred[:, :, :12, :] = 99.0  # garbage on invalid pixels must be ignored
    disp4 = torch.full((2, 1, 16, 16), 24.0)

    bd = stereo_disparity_loss(pred, disp4, gt, max_disp=128.0)
    assert float(bd.total.item()) < 1e-6


def test_temporal_gradient_matching_loss_matches_true_motion() -> None:
    from zipstereo_train.losses import temporal_gradient_matching_loss

    t0 = torch.full((1, 1, 1, 32, 32), 20.0)
    t1 = torch.full((1, 1, 1, 32, 32), 25.0)  # true camera motion: +5 px
    gt_seq = torch.cat([t0, t1], dim=1)
    # Prediction shifted by a constant offset still has exact temporal gradient (+5 px) -> TGM = 0!
    pred_exact_grad = gt_seq + 2.0
    assert float(temporal_gradient_matching_loss(pred_exact_grad, gt_seq).item()) < 1e-6

    # Flickering prediction (+5 vs -5) triggers nonzero TGM loss.
    pred_flicker = torch.cat([t0, t0 - 5.0], dim=1)
    assert float(temporal_gradient_matching_loss(pred_flicker, gt_seq).item()) > 5.0
