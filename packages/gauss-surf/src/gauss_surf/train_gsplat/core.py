"""Shared contracts, metric constants, seed loading, and checkpoint helpers for gsplat training."""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from jaxtyping import Bool, Float32
from plyfile import PlyData

BASE_MEANS_LR: float = 1.6e-4
BASE_MEANS_LR_FINAL: float = 1.6e-6
BASE_SCALES_LR: float = 0.005
FINAL_SCALES_LR: float = 0.004
BASE_QUATS_LR: float = 0.001
FINAL_QUATS_LR: float = 0.001
BASE_OPACITIES_LR: float = 0.05
BASE_SH0_LR: float = 0.0025
BASE_SHN_LR: float = 0.0025 / 20.0
BASE_DEPTH_REGULARIZATION_WEIGHT: float = 3.2
BASE_FLAT_REGULARIZATION_WEIGHT: float = 1.0


@dataclass(frozen=True, slots=True)
class MetricTrainingConstants:
    """The four scale-dependent constants for metric-world training."""

    means_lr: float
    """Initial Gaussian-mean learning rate in metres."""
    means_lr_final: float
    """Final Gaussian-mean learning rate in metres."""
    depth_regularization_weight: float
    """Dense metric-depth loss weight."""
    flat_regularization_weight: float
    """Metric Gaussian-flatness loss weight."""


def metric_training_constants(scene_scale: float) -> MetricTrainingConstants:
    """Scale exactly the four dimensional training constants."""
    if not math.isfinite(scene_scale) or scene_scale <= 0.0:
        raise ValueError(f"scene scale must be positive and finite, got {scene_scale}")
    return MetricTrainingConstants(
        means_lr=BASE_MEANS_LR * scene_scale,
        means_lr_final=BASE_MEANS_LR_FINAL * scene_scale,
        depth_regularization_weight=BASE_DEPTH_REGULARIZATION_WEIGHT / scene_scale,
        flat_regularization_weight=BASE_FLAT_REGULARIZATION_WEIGHT / scene_scale,
    )


@dataclass(frozen=True, slots=True)
class StrategyEvent:
    """One observed refinement or surface-surfel spawn event."""

    step: int
    """Zero-based training iteration."""
    kind: Literal["refine", "spawn"]
    """Strategy operation that ran at this iteration."""
    gaussian_count_before: int
    """Gaussian count before the strategy callback."""
    gaussian_count_after: int
    """Gaussian count after the strategy callback."""
    opacity_max_before: float
    """Maximum post-sigmoid opacity before the callback."""
    opacity_max_after: float
    """Maximum post-sigmoid opacity after the callback."""


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Direct training artifacts and scalar outcomes."""

    splats: torch.nn.ParameterDict
    """Final live Gaussian parameters."""
    training_wall_seconds: float
    """Synchronized training-loop wall time."""
    gaussian_count: int
    """Final in-memory Gaussian count."""
    exported_gaussian_count: int
    """Gaussian count after the opacity export filter."""
    refinement_steps: tuple[int, ...]
    """Iterations at which Stage-1 densification ran."""
    strategy_trajectory: tuple[StrategyEvent, ...]
    """Pre/post counts and opacity maxima for every strategy event."""
    final_losses: dict[str, float]
    """Final iteration loss terms."""


def read_metric_seed(seed_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read metric-world seed vertices and colors without normalization."""
    ply_data: PlyData = PlyData.read(str(seed_path), mmap="r")
    vertex: Any = ply_data["vertex"]
    points_n3: np.ndarray = np.stack((vertex["x"], vertex["y"], vertex["z"]), axis=-1).astype(np.float32)
    colors_n3: np.ndarray = np.stack((vertex["red"], vertex["green"], vertex["blue"]), axis=-1).astype(np.float32) / 255.0
    return points_n3, colors_n3


def decode_normal_uint8(encoded: torch.Tensor) -> torch.Tensor:
    """Decode normal components while mapping the central code to exact zero."""
    if encoded.dtype != torch.uint8:
        raise TypeError(f"encoded normals must be uint8, got {encoded.dtype}")
    decoded: torch.Tensor = encoded.to(torch.float32) / 255.0 * 2.0 - 1.0
    return torch.where(encoded == 128, torch.zeros_like(decoded), decoded)


def per_frame_average_psnr(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return the mean of independent frame PSNR values."""
    if prediction.shape != target.shape or prediction.ndim < 2:
        raise ValueError(f"prediction and target shapes must match by frame, got {prediction.shape} and {target.shape}")
    frame_dimensions: tuple[int, ...] = tuple(range(1, prediction.ndim))
    frame_mse: torch.Tensor = (prediction - target).square().mean(dim=frame_dimensions)
    return (-10.0 * torch.log10(frame_mse)).mean()


def holdout_hash(stems: tuple[str, ...]) -> str:
    """Hash ordered holdout identities with an unambiguous trailing newline."""
    return hashlib.sha256(("\n".join(stems) + "\n").encode()).hexdigest()


def opacity_export_mask(opacity_logits: torch.Tensor) -> torch.Tensor:
    """Select Gaussians whose opacity meets the required 1/255 floor."""
    threshold: torch.Tensor = torch.logit(opacity_logits.new_tensor(1.0 / 255.0))
    return opacity_logits >= threshold


def median_scale_regularization(log_scales_n3: torch.Tensor, *, maximum_ratio: float) -> torch.Tensor:
    """Return max-to-median loss with zero-volume duplicate seeds neutralized."""
    if log_scales_n3.ndim != 2 or log_scales_n3.shape[1] != 3:
        raise ValueError(f"log scales must have shape (N, 3), got {log_scales_n3.shape}")
    if maximum_ratio <= 0.0:
        raise ValueError("maximum ratio must be positive")
    scales_n3: torch.Tensor = torch.exp(log_scales_n3)
    threshold: torch.Tensor = scales_n3.new_tensor(maximum_ratio)
    ratio_n: torch.Tensor = scales_n3.amax(dim=-1) / scales_n3.median(dim=-1).values
    # A duplicated seed can have all three log-scales at -inf. It contributes
    # no rendered support, so give its undefined 0/0 ratio zero excess loss.
    ratio_n = torch.where(torch.isnan(ratio_n), threshold, ratio_n)
    return (torch.maximum(ratio_n, threshold) - threshold).mean()


def positive_neighbor_distances(average_distances_n1: np.ndarray) -> np.ndarray:
    """Replace exact duplicate-seed zero distances by the smallest positive one."""
    distances_n1: np.ndarray = np.asarray(average_distances_n1, dtype=np.float32)
    positive: np.ndarray = distances_n1[distances_n1 > 0.0]
    if positive.size == 0:
        raise ValueError("nearest-neighbor initialization has no positive distances")
    return np.where(distances_n1 > 0.0, distances_n1, positive.min()).astype(np.float32, copy=False)


def plane_depth_from_rays(
    plane_bhw4: Float32[torch.Tensor, "b h w 4"],
    rx_b1w: Float32[torch.Tensor, "b 1 w"],
    ry_bh1: Float32[torch.Tensor, "b h 1"],
    alpha_bhw1: Float32[torch.Tensor, "b h w 1"],
    *,
    min_alpha: float,
    min_depth: float,
    max_depth: float,
) -> tuple[Float32[torch.Tensor, "b h w"], Bool[torch.Tensor, "b h w"]]:
    """Intersect camera rays ``(rx, ry, 1)`` with rendered PGSR tangent planes ``(nx, ny, nz, offset)``."""
    nx_bhw: Float32[torch.Tensor, "b h w"] = plane_bhw4[..., 0]
    ny_bhw: Float32[torch.Tensor, "b h w"] = plane_bhw4[..., 1]
    nz_bhw: Float32[torch.Tensor, "b h w"] = plane_bhw4[..., 2]
    off_bhw: Float32[torch.Tensor, "b h w"] = plane_bhw4[..., 3]
    denom_bhw: Float32[torch.Tensor, "b h w"] = nx_bhw * rx_b1w + ny_bhw * ry_bh1 + nz_bhw
    ok_bhw: Bool[torch.Tensor, "b h w"] = denom_bhw.abs() >= 1e-4
    depth_bhw: Float32[torch.Tensor, "b h w"] = off_bhw / torch.where(ok_bhw, denom_bhw, torch.ones_like(denom_bhw))
    nlen2_bhw: Float32[torch.Tensor, "b h w"] = nx_bhw * nx_bhw + ny_bhw * ny_bhw + nz_bhw * nz_bhw
    valid_bhw: Bool[torch.Tensor, "b h w"] = (
        (alpha_bhw1.squeeze(-1) >= min_alpha)
        & ok_bhw
        & (nlen2_bhw >= 1e-8)
        & (depth_bhw >= min_depth)
        & (depth_bhw <= max_depth)
    )
    return torch.where(valid_bhw, depth_bhw, torch.zeros_like(depth_bhw)), valid_bhw


def save_checkpoint(
    path: Path,
    *,
    step: int,
    splats: torch.nn.ParameterDict,
    metadata: dict[str, Any],
) -> None:
    """Save a tensor-and-primitives checkpoint compatible with weights-only loading."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "step": step,
        "splats": {name: parameter.detach().cpu() for name, parameter in splats.items()},
        "metadata": metadata,
    }
    temporary_path: Path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)
