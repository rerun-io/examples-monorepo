"""Spatial disparity, multi-scale edge gradient, and Video-Depth-Anything Temporal Gradient Matching (TGM) losses."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float32
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class StereoLossBreakdown:
    """Decomposed scalar loss components for logging."""

    total: Float32[Tensor, ""]
    """Total differentiable training loss."""
    disp_full: Float32[Tensor, ""]
    """Full-resolution SmoothL1 disparity loss."""
    disp_quarter: Float32[Tensor, ""]
    """Quarter-resolution auxiliary SmoothL1 disparity loss."""
    grad: Float32[Tensor, ""]
    """Multi-scale spatial gradient L1 loss."""
    tgm: Float32[Tensor, ""]
    """Temporal Gradient Matching loss (0 for per-frame training)."""


def spatial_gradient_loss(
    pred: Float32[Tensor, "b 1 h w"],
    target: Float32[Tensor, "b 1 h w"],
    valid: Bool[Tensor, "b 1 h w"],
    *,
    scales: int = 3,
) -> Float32[Tensor, ""]:
    """Multi-scale spatial gradient L1 loss encouraging crisp object boundaries."""
    total: Float32[Tensor, ""] = pred.new_zeros(())
    cur_p: Tensor = pred
    cur_t: Tensor = target
    cur_m: Tensor = valid.float()
    used: int = 0
    for _ in range(scales):
        dx_m: Tensor = (cur_m[:, :, :, 1:] * cur_m[:, :, :, :-1]) > 0.5
        dy_m: Tensor = (cur_m[:, :, 1:, :] * cur_m[:, :, :-1, :]) > 0.5
        if dx_m.any():
            dx_err: Tensor = (cur_p[:, :, :, 1:] - cur_p[:, :, :, :-1]) - (cur_t[:, :, :, 1:] - cur_t[:, :, :, :-1])
            total = total + dx_err[dx_m].abs().mean()
            used += 1
        if dy_m.any():
            dy_err: Tensor = (cur_p[:, :, 1:, :] - cur_p[:, :, :-1, :]) - (cur_t[:, :, 1:, :] - cur_t[:, :, :-1, :])
            total = total + dy_err[dy_m].abs().mean()
            used += 1
        cur_p = F.avg_pool2d(cur_p, 2)
        cur_t = F.avg_pool2d(cur_t, 2)
        cur_m = F.avg_pool2d(cur_m, 2)
    return total / max(used, 1)


def stereo_disparity_loss(
    disp_full: Float32[Tensor, "b 1 h w"],
    disp4: Float32[Tensor, "b 1 h4 w4"],
    target_disp: Float32[Tensor, "b 1 h w"],
    *,
    min_disp: float = 0.25,
    max_disp: float = 128.0,
    aux_weight: float = 0.5,
    grad_weight: float = 0.5,
    rel_weight: float = 2.0,
) -> StereoLossBreakdown:
    """Compute per-frame stereo disparity loss over valid pixels in ``(min_disp, max_disp)``."""
    valid: Bool[Tensor, "b 1 h w"] = torch.isfinite(target_disp) & (target_disp > min_disp) & (target_disp < max_disp)
    if not valid.any():
        zero: Float32[Tensor, ""] = disp_full.sum() * 0.0
        return StereoLossBreakdown(zero, zero, zero, zero, zero)

    loss_full: Float32[Tensor, ""] = F.smooth_l1_loss(disp_full[valid], target_disp[valid], beta=1.0)
    loss_rel: Float32[Tensor, ""] = ((disp_full[valid] - target_disp[valid]).abs() / (target_disp[valid] + 2.0)).mean()
    disp4_up: Float32[Tensor, "b 1 h w"] = F.interpolate(disp4, size=target_disp.shape[-2:], mode="bilinear", align_corners=False)
    loss_aux: Float32[Tensor, ""] = F.smooth_l1_loss(disp4_up[valid], target_disp[valid], beta=1.0)
    loss_grad: Float32[Tensor, ""] = spatial_gradient_loss(disp_full, target_disp, valid)
    total: Float32[Tensor, ""] = loss_full + rel_weight * loss_rel + aux_weight * loss_aux + grad_weight * loss_grad
    return StereoLossBreakdown(total=total, disp_full=loss_full, disp_quarter=loss_aux, grad=loss_grad, tgm=disp_full.new_zeros(()))


def temporal_gradient_matching_loss(
    pred_seq: Float32[Tensor, "b t 1 h w"],
    target_seq: Float32[Tensor, "b t 1 h w"],
    *,
    min_disp: float = 0.25,
    max_disp: float = 128.0,
) -> Float32[Tensor, ""]:
    """Video Depth Anything Temporal Gradient Matching (TGM) loss over consecutive frame pairs.

    Penalizes mismatch between predicted frame-to-frame disparity change ``(d_{t+1} - d_t)`` and ground-truth
    change ``(d*_{t+1} - d*_t)`` without requiring optical flow or camera poses.
    """
    valid: Bool[Tensor, "b t 1 h w"] = torch.isfinite(target_seq) & (target_seq > min_disp) & (target_seq < max_disp)
    pair_valid: Bool[Tensor, "b tm1 1 h w"] = valid[:, 1:] & valid[:, :-1]
    if not pair_valid.any():
        return pred_seq.sum() * 0.0
    pred_dt: Tensor = pred_seq[:, 1:] - pred_seq[:, :-1]
    target_dt: Tensor = target_seq[:, 1:] - target_seq[:, :-1]
    return F.smooth_l1_loss(pred_dt[pair_valid], target_dt[pair_valid], beta=0.5)
