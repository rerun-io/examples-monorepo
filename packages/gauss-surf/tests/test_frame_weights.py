"""Unit tests for leak-free local sharpness and low-angular-velocity frame weighting."""

from __future__ import annotations

import math

import pytest
import torch

from gauss_surf.train_gsplat.frame_weights import FrameWeightConfig, compute_training_frame_weights


def _rot_z(deg: float) -> torch.Tensor:
    rad: float = math.radians(deg)
    c: float = math.cos(rad)
    s: float = math.sin(rad)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)


def _checker(amplitude: int) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    vals: torch.Tensor = (((yy + xx) % 2) * amplitude + 40).to(torch.uint8)
    return vals.unsqueeze(-1).expand(32, 32, 3).clone()


def test_frame_weights_favor_sharp_slow_frames_and_normalize_to_one() -> None:
    """Sharp, slow-pan training frames get strictly higher weight than blurred, fast-pan frames; mean is 1.0."""
    timestamps_ns: list[int] = [0, 100_000_000, 200_000_000, 300_000_000]
    rots_433: torch.Tensor = torch.stack([_rot_z(0.0), _rot_z(1.0), _rot_z(11.0), _rot_z(21.0)], dim=0)
    sharp_hw3: torch.Tensor = _checker(200)
    blur_hw3: torch.Tensor = torch.full((32, 32, 3), 120, dtype=torch.uint8)
    rgb_4hw3: torch.Tensor = torch.stack([sharp_hw3, sharp_hw3, blur_hw3, blur_hw3], dim=0)

    cfg: FrameWeightConfig = FrameWeightConfig()
    assert cfg.weighted_sampling is True
    assert cfg.loss_power == pytest.approx(0.5)
    assert cfg.spawn_min_weight == pytest.approx(0.90)

    weights_4: torch.Tensor = compute_training_frame_weights(timestamps_ns, rots_433, rgb_4hw3, cfg)
    assert weights_4.shape == (4,)
    assert float(weights_4.mean().item()) == pytest.approx(1.0, abs=1e-5)
    assert float(weights_4[0].item()) > float(weights_4[2].item()) * 3.0
    assert float(weights_4[1].item()) > float(weights_4[3].item()) * 2.5

    uniform_4: torch.Tensor = compute_training_frame_weights(
        timestamps_ns,
        rots_433,
        rgb_4hw3,
        FrameWeightConfig(sharpness_power=0.0, velocity_power=0.0),
    )
    assert torch.allclose(uniform_4, torch.ones((4,), dtype=torch.float32))


def test_local_window_prevents_low_texture_region_starvation() -> None:
    """Local temporal sharpness normalization keeps steady low-texture segments near weight 1.0 instead of starving them."""
    # Segment A (t = 0..0.3 s): steady camera on a low-contrast wall.
    # Segment B (t = 10.0..10.3 s): steady camera on a high-contrast textured bookcase.
    timestamps_ns: list[int] = [
        0,
        100_000_000,
        200_000_000,
        300_000_000,
        10_000_000_000,
        10_100_000_000,
        10_200_000_000,
        10_300_000_000,
    ]
    rots_833: torch.Tensor = torch.stack([_rot_z(0.5 * i) for i in range(8)], dim=0)
    low_tex: torch.Tensor = _checker(15)
    high_tex: torch.Tensor = _checker(180)
    rgb_8hw3: torch.Tensor = torch.stack([low_tex, low_tex, low_tex, low_tex, high_tex, high_tex, high_tex, high_tex], dim=0)

    local_w: torch.Tensor = compute_training_frame_weights(
        timestamps_ns,
        rots_833,
        rgb_8hw3,
        FrameWeightConfig(sharpness_power=0.8, velocity_power=1.0, local_window_s=1.5),
    )
    global_w: torch.Tensor = compute_training_frame_weights(
        timestamps_ns,
        rots_833,
        rgb_8hw3,
        FrameWeightConfig(sharpness_power=0.8, velocity_power=1.0, local_window_s=0.0),
    )
    # Local normalization gives identical ~1.0 weights to both steady segments; global normalization starves the wall.
    assert float(local_w[:4].mean().item()) == pytest.approx(1.0, abs=1e-4)
    assert float(local_w[4:].mean().item()) == pytest.approx(1.0, abs=1e-4)
    assert float(global_w[:4].mean().item()) < 0.35
