"""Leak-free training-frame quality weights from pose angular velocity and local image sharpness."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Float32, UInt8


@dataclass(frozen=True, slots=True)
class FrameWeightConfig:
    """Hyperparameters for training-only sharpness and low-angular-velocity frame weighting."""

    sharpness_power: float = 0.8
    """Exponent alpha on local-normalized training-image Laplacian variance (0 disables)."""
    velocity_power: float = 1.0
    """Exponent beta on training-pose angular-velocity penalty 1/(1+(omega/omega_med)^2) (0 disables)."""
    local_window_s: float = 1.5
    """Half-window (seconds) of training-only neighbors for local sharpness normalization (<=0 uses global median)."""
    min_weight: float = 0.25
    """Lower clip before mean-normalization so no scene region is ever starved."""
    max_weight: float = 2.5
    """Upper clip before mean-normalization so single frames cannot dominate."""
    weighted_sampling: bool = True
    """Sample fine full-res training steps proportionally to w_i when True; keep epoch-shuffled uniform sampling when False."""
    loss_power: float = 0.5
    """Exponent gamma scaling full-res RGB loss by w_i^gamma (0 keeps uniform RGB loss weight)."""
    spawn_min_weight: float = 0.90
    """Minimum mean-normalized frame weight w_i required before spawning fine surface surfels."""


@torch.no_grad()
def compute_training_frame_weights(
    timestamps_ns: Sequence[int],
    cam_rotations_m33: Float32[torch.Tensor, "m 3 3"],
    rgb_mhw3: UInt8[torch.Tensor, "m h w 3"],
    config: FrameWeightConfig | None = None,
) -> Float32[torch.Tensor, "m"]:
    """Compute leak-free, mean-normalized training frame weights from pose angular velocity and local Laplacian variance.

    Uses strictly training-split timestamps, poses, and images (never holdout):
        omega_i = mean angular velocity (deg/s) to immediate training neighbors within (1 ms, 1 s)
        S_i = variance of 3x3 discrete Laplacian on luminance of training RGB
        S_ref_i = median({S_j : |t_j - t_i| <= local_window_s, j in train})  (or global median if local_window_s <= 0)
        w_tilde_i = clip((S_i / S_ref_i)^alpha / (1 + (omega_i / omega_med)^2)^beta, min_weight, max_weight)
        w_i = w_tilde_i / mean(w_tilde)
    """
    cfg: FrameWeightConfig = FrameWeightConfig() if config is None else config
    count: int = len(timestamps_ns)
    device: torch.device = cam_rotations_m33.device
    if count == 0 or (cfg.sharpness_power <= 0.0 and cfg.velocity_power <= 0.0):
        return torch.ones((count,), dtype=torch.float32, device=device)

    order: list[int] = sorted(range(count), key=lambda idx: timestamps_ns[idx])
    ts_sec: np.ndarray = np.asarray([timestamps_ns[idx] * 1e-9 for idx in order], dtype=np.float64)

    # 1. Training-pose angular velocity omega_i (deg/s) from immediate neighboring training poses within (1 ms, 1 s).
    omega_cpu: np.ndarray = np.zeros((count,), dtype=np.float32)
    if cfg.velocity_power > 0.0 and count >= 2:
        # cam_rotations_m33 stores cam_R_world; trace(R_a^T R_b) is invariant to transpose.
        rot_cpu: np.ndarray = cam_rotations_m33.detach().cpu().numpy().astype(np.float64)[order]
        for pos in range(count):
            rates: list[float] = []
            for nb in (pos - 1, pos + 1):
                if 0 <= nb < count:
                    dt: float = abs(float(ts_sec[nb] - ts_sec[pos]))
                    if 1e-3 < dt < 1.0:
                        rel_trace: float = float(np.einsum("ij,ij->", rot_cpu[pos], rot_cpu[nb]))
                        cos_angle: float = max(-1.0, min(1.0, (rel_trace - 1.0) * 0.5))
                        rates.append(math.degrees(math.acos(cos_angle)) / dt)
            omega_cpu[order[pos]] = float(np.mean(rates)) if rates else 0.0
    omega_m: torch.Tensor = torch.from_numpy(omega_cpu).to(device)
    omega_med: float = max(float(torch.median(omega_m).item()), 5.0)
    vel_factor_m: torch.Tensor = (1.0 + (omega_m / omega_med).pow(2)).pow(-cfg.velocity_power)

    # 2. Training-image Laplacian variance S_i on luminance (chunked to bound peak memory).
    if cfg.sharpness_power > 0.0:
        lap_kernel_1133: torch.Tensor = torch.tensor(
            [[[[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]]],
            dtype=torch.float32,
            device=device,
        )
        luma_weights_3: torch.Tensor = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32, device=device)
        sharp_m: torch.Tensor = torch.empty((count,), dtype=torch.float32, device=device)
        chunk: int = 64
        for start in range(0, count, chunk):
            end: int = min(start + chunk, count)
            luma_b1hw: torch.Tensor = (rgb_mhw3[start:end].float() * luma_weights_3).sum(dim=-1, keepdim=False).unsqueeze(1)
            lap_b1hw: torch.Tensor = F.conv2d(luma_b1hw, lap_kernel_1133)
            sharp_m[start:end] = lap_b1hw.var(dim=(1, 2, 3), unbiased=False)
        if cfg.local_window_s > 0.0 and count >= 3:
            sharp_sorted: np.ndarray = sharp_m.detach().cpu().numpy()[order]
            ref_cpu: np.ndarray = np.empty((count,), dtype=np.float32)
            for pos in range(count):
                lo: int = int(np.searchsorted(ts_sec, ts_sec[pos] - cfg.local_window_s, side="left"))
                hi: int = int(np.searchsorted(ts_sec, ts_sec[pos] + cfg.local_window_s, side="right"))
                ref_cpu[order[pos]] = max(float(np.median(sharp_sorted[lo:hi])), 1e-6)
            sharp_ref_m: torch.Tensor = torch.from_numpy(ref_cpu).to(device)
            sharp_factor_m: torch.Tensor = (sharp_m / sharp_ref_m).clamp_min(1e-4).pow(cfg.sharpness_power)
        else:
            sharp_med: float = max(float(torch.median(sharp_m).item()), 1e-6)
            sharp_factor_m = (sharp_m / sharp_med).clamp_min(1e-4).pow(cfg.sharpness_power)
    else:
        sharp_factor_m = torch.ones((count,), dtype=torch.float32, device=device)

    raw_w_m: torch.Tensor = (sharp_factor_m * vel_factor_m).clamp(cfg.min_weight, cfg.max_weight)
    return raw_w_m / raw_w_m.mean().clamp_min(1e-6)
