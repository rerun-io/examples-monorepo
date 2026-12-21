"""Batched gsplat 1.6 + Triton PGSR + Mojo fused-SSIM trainer."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal, TypeAlias, cast

import numpy as np
import torch
import torch.nn.functional as F
from gsplat import SelectiveAdam, export_splats, rasterization
from gsplat.strategy import DefaultStrategy
from hexels_mojo.fused_ssim import fused_ssim
from jaxtyping import Float32, Int64, UInt8, UInt16
from scipy.spatial import KDTree

from gauss_surf.contracts import CameraTag
from gauss_surf.train_gsplat.cache import GpuTrainingCache, TrainingCamera
from gauss_surf.train_gsplat.core import (
    BASE_OPACITIES_LR,
    BASE_QUATS_LR,
    BASE_SCALES_LR,
    BASE_SH0_LR,
    BASE_SHN_LR,
    FINAL_QUATS_LR,
    FINAL_SCALES_LR,
    MetricTrainingConstants,
    StrategyEvent,
    TrainingResult,
    decode_normal_uint8,
    median_scale_regularization,
    metric_training_constants,
    opacity_export_mask,
    plane_depth_from_rays,
    positive_neighbor_distances,
    read_metric_seed,
    save_checkpoint,
)
from gauss_surf.train_gsplat.triton_geom import triton_geom_loss
from gauss_surf.train_gsplat.triton_plane import batched_plane_features

SH_C0: float = 0.28209479177387814
QualityPreset: TypeAlias = Literal["fast_10x", "balanced_20s", "high_30s", "ultra_60s"]


@dataclass(frozen=True, slots=True)
class Stage2Config:
    """Optional Stage-2 wide-1x RGB sharpening, surfel spawning, and tail geometry lock."""

    steps: int = 1_000
    """Optimizer steps in Stage 2."""
    cap_points: int = 1_060_000
    """Upper bound on active Gaussians during Stage-2 surfel spawning."""
    wide_batch: int = 1
    """Wide-1x views per step during Stage 2 (B=1 doubles optimizer updates per second on fine detail)."""
    wide_ratio_num: int = 8
    """Wide-step numerator during Stage-2 sharpening before the final balanced lock phase."""
    wide_ratio_den: int = 11
    """Wide-step denominator during Stage-2 sharpening."""
    wide_rgb_mult: float = 2.8
    """Wide-1x photometric loss multiplier during Stage-2 sharpening."""
    uw_rgb_mult: float = 1.35
    """Ultrawide photometric loss multiplier during Stage-2 sharpening."""
    wide_geom_mult: float = 0.75
    """Wide-1x geometry multiplier during Stage-2 sharpening (restored to 1.0 in final lock)."""
    uw_geom_mult: float = 0.95
    """Ultrawide geometry multiplier during Stage-2 sharpening (restored to 1.0 in final lock)."""
    lock_frac: float = 0.82
    """Fraction of ``steps`` after which balanced Stage-1 interleaving and full geometry lock engage."""
    lock_wide_rgb_mult: float = 1.8
    """Wide-1x photometric loss multiplier during the Stage-2 final lock phase."""
    lock_uw_rgb_mult: float = 1.65
    """Ultrawide photometric loss multiplier during the Stage-2 final lock phase."""
    cons_weight_ratio: float = 0.55
    """Ratio of Sobel depth-normal consistency weight to ``normal_ramp`` throughout Stage 2."""
    spawn_per_event: int = 10_000
    """Max PGSR surface-aligned surfels spawned per Stage-2 RGB-error spawning event."""
    spawn_every: int = 15
    """Stage-2 step cadence between RGB-error surfel spawning passes."""
    spawn_stop_frac: float = 0.65
    """Fraction of ``steps`` after which surfel spawning stops so late steps converge cleanly."""
    spawn_min_err: float = 0.045
    """Minimum per-pixel RGB L1 error required to spawn a surface-aligned surfel."""
    spawn_scale_px: float = 0.75
    """Target tangent footprint (in wide-1x pixels) of newly spawned surface surfels."""
    spawn_min_depth_m: float = 0.25
    """Minimum valid surface depth in metres for surfel spawning (excludes near-lens noise)."""
    spawn_max_depth_m: float = 5.5
    """Maximum valid surface depth in metres for surfel spawning (indoor room range)."""
    spawn_min_tangent_m: float = 0.0012
    """Lower clamp on spawned tangent scale in metres (~1 mm sub-pixel floor)."""
    spawn_max_tangent_m: float = 0.0060
    """Upper clamp on spawned tangent scale in metres to prevent bloated detail patches."""
    spawn_normal_ratio: float = 0.15
    """Normal-axis thickness as a fraction of tangent scale for newly spawned flat surfels."""
    spawn_min_normal_m: float = 0.0002
    """Lower clamp on spawned normal-axis thickness in metres."""
    spawn_max_normal_m: float = 0.0012
    """Upper clamp on spawned normal-axis thickness in metres."""


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Hyperparameters for the batched gsplat 1.6 + Triton PGSR + Mojo SSIM trainer."""

    opt_steps: int = 1_120
    """Stage-1 optimizer steps (metric geometry foundation; effective views ~4,040 at 10x)."""
    batch_size: int = 4
    """Views per step at uw 1x and wide 4x/2x."""
    batch_wide1: int = 2
    """Views per step at full-resolution wide 1x (1920x1440) during Stage 1."""
    cap_points: int = 740_000
    """Upper bound on active Gaussians during Stage-1 densification."""
    max_add_per_refine: int = 120_000
    """Maximum new Gaussians added per densification step."""
    init_opacity: float = 0.12
    """Initial post-sigmoid Gaussian opacity."""
    prune_opa: float = 0.05
    """Minimum post-sigmoid opacity retained during densification."""
    grow_grad2d: float = 0.0004
    """Floor on 2D positional gradient threshold for splitting/cloning."""
    refine_every: int = 80
    """Optimizer steps between densification/pruning passes."""
    refine_start_frac: float = 0.15
    """Fraction of ``opt_steps`` before densification begins."""
    refine_stop_frac: float = 0.70
    """Fraction of ``opt_steps`` after which densification stops."""
    normal_start_frac: float = 0.10
    """Fraction of ``opt_steps`` before normal prior/consistency losses activate."""
    normal_ramp_frac: float = 0.12
    """Linear ramp duration as a fraction of ``opt_steps`` for normal losses."""
    gate_start_frac: float = 0.35
    """Fraction of ``opt_steps`` when the 30-degree NeuRIS contradiction gate engages."""
    cons_base_ratio: float = 0.50
    """Base ratio of depth-normal consistency weight to ``normal_ramp`` in Stage 1."""
    cons_boost_delta: float = 0.05
    """Additional consistency-weight ratio ramped in late Stage 1."""
    cons_boost_start_frac: float = 0.78
    """Fraction of ``opt_steps`` when late depth-normal consistency boost starts."""
    cons_boost_ramp_frac: float = 0.08
    """Duration of the late consistency weight ramp as a fraction of ``opt_steps``."""
    wide2_frac: float = 0.35
    """Fraction of ``opt_steps`` where wide views switch from 4x to 2x."""
    wide1_frac: float = 0.19
    """Final fraction of ``opt_steps`` spent at full-resolution wide 1x."""
    sh_step_frac: float = 1_000 / 7_000
    """Fraction of ``opt_steps`` per active spherical-harmonic degree increase."""
    wide_ratio_num: int = 6
    """Numerator of the Bresenham wide-step ratio (wide steps per cycle)."""
    wide_ratio_den: int = 11
    """Denominator of the Bresenham wide-step ratio (total steps per cycle)."""
    lr_means_mult: float = 2.2
    """Multiplier on scale-adjusted initial means LR."""
    lr_opa: float = 1.40
    """Multiplier on base opacity LR; conservative to prevent edge saturation."""
    lr_scales: float = 2.60
    """Multiplier on base scale LR."""
    lr_quats: float = 4.60
    """Multiplier on base quaternion LR."""
    lr_sh0: float = 2.15
    """Multiplier on base SH DC LR."""
    lr_sh_rest: float = 1.50
    """Multiplier on base higher-order SH LR."""
    oob_sh0_weight: float = 3.5
    """Penalty weight on out-of-gamut DC colors outside [0, 1] (applied every ``color_reg_every`` steps)."""
    sh_reg_weight: float = 0.015
    """L2 regularization weight on active higher-order SH coefficients."""
    soft_max_scale_m: float = 0.08
    """Soft upper-tail scale threshold in metres; penalizes bloated scales without punching wall holes."""
    soft_scale_weight: float = 3.0
    """Weight on the quadratic upper-tail log-scale penalty above ``soft_max_scale_m``."""
    color_reg_every: int = 16
    """Cadence in optimizer steps for gamut, SH, and upper-tail scale regularization."""
    wide_depth_mult: float = 1.40
    """Multiplier on scale-adjusted depth weight for wide views."""
    uw_depth_mult: float = 2.45
    """Multiplier on scale-adjusted depth weight for ultrawide views."""
    wide_normal_mult: float = 1.20
    """Multiplier on normal weights for wide views."""
    uw_normal_mult: float = 1.90
    """Multiplier on normal weights for ultrawide views."""
    flat_mult: float = 1.30
    """Multiplier on scale-adjusted flatness loss weight."""
    median_scale_weight: float = 0.15
    """Weight on periodic max-to-median aspect-ratio regularization."""
    median_scale_every: int = 20
    """Cadence in optimizer steps for max-to-median aspect-ratio regularization."""
    median_scale_max_ratio: float = 2.0
    """Maximum allowed max-to-median Gaussian axis ratio before penalty engages."""
    stage2: Stage2Config | None = None
    """Optional Stage-2 sharpening + surfel-spawning schedule (``None`` in ``fast_10x`` mode)."""

    @property
    def total_steps(self) -> int:
        """Total optimizer steps across Stage 1 and optional Stage 2."""
        return self.opt_steps + (0 if self.stage2 is None else self.stage2.steps)

    @property
    def max_points(self) -> int:
        """Overall Gaussian ceiling across active stages."""
        return self.cap_points if self.stage2 is None else max(self.cap_points, self.stage2.cap_points)

    @classmethod
    def for_preset(cls, preset: QualityPreset) -> TrainConfig:
        """Return a measured Pareto operating-point configuration on the speed-vs-quality curve."""
        return PRESETS[preset]


_BASE_CONFIG: Final[TrainConfig] = TrainConfig()
_STAGE2_BASE: Final[Stage2Config] = Stage2Config()
PRESETS: Final[Mapping[QualityPreset, TrainConfig]] = {
    "fast_10x": _BASE_CONFIG,
    "balanced_20s": replace(_BASE_CONFIG, opt_steps=860, stage2=_STAGE2_BASE),
    "high_30s": replace(
        _BASE_CONFIG,
        opt_steps=860,
        stage2=replace(
            _STAGE2_BASE,
            steps=1_850,
            cap_points=1_320_000,
            wide_rgb_mult=3.2,
            wide_geom_mult=0.65,
            uw_geom_mult=0.90,
            spawn_every=20,
            spawn_stop_frac=0.70,
        ),
    ),
    "ultra_60s": replace(
        _BASE_CONFIG,
        opt_steps=860,
        stage2=replace(
            _STAGE2_BASE,
            steps=4_200,
            cap_points=1_620_000,
            wide_rgb_mult=3.6,
            wide_geom_mult=0.60,
            uw_geom_mult=0.90,
            spawn_every=28,
            spawn_stop_frac=0.72,
        ),
    ),
}


@dataclass(frozen=True, slots=True)
class Schedule:
    """Precomputed integer step boundaries derived once from :class:`TrainConfig`."""

    config: TrainConfig
    """Source training configuration."""
    opt_steps: int
    """Number of Stage-1 optimizer steps."""
    total_steps: int
    """Total optimizer steps across Stage 1 and Stage 2."""
    refine_start: int
    """First step eligible for Stage-1 densification."""
    refine_stop: int
    """Last step eligible for Stage-1 densification / absgrad."""
    normal_start: int
    """First step with normal prior and depth-normal consistency active."""
    normal_ramp_steps: int
    """Linear ramp duration (in steps) for Stage-1 normal supervision."""
    gate_start: int
    """First step with the 30-degree NeuRIS normal contradiction gate active."""
    cons_boost_start: int
    """First step of the late Stage-1 consistency-weight boost ramp."""
    cons_boost_ramp: int
    """Ramp duration (in steps) for the late Stage-1 consistency boost."""
    wide2_start: int
    """First step where wide views switch from 4x to 2x downscale."""
    wide1_start: int
    """First step where wide views reach native 1x resolution."""
    sh_step: int
    """Step interval per spherical-harmonic degree promotion."""
    stage2_lock_step: int
    """Stage-2 relative step at which balanced interleaving and full geometry lock engage."""
    spawn_stop_step: int
    """Last global step eligible for Stage-2 surface-surfel spawning."""


@dataclass(frozen=True, slots=True)
class StepPlan:
    """Pure per-step schedule decisions, fully unit-testable on CPU."""

    step: int
    """Zero-based global optimizer step."""
    in_stage2: bool
    """Whether this step belongs to Stage 2."""
    tag: CameraTag
    """Camera group trained on this step."""
    factor: int
    """Downscale factor (4, 2, or 1 for wide; always 1 for uw)."""
    batch_n: int
    """Number of views rendered and supervised in this batch."""
    depth_mult: float
    """Multiplier on scale-adjusted depth loss weight."""
    normal_mult: float
    """Camera-group normal weight multiplier before Stage-1 ramp."""
    rgb_mult: float
    """Multiplier on photometric (L1 + SSIM) and color-regularization loss."""
    active_sh: int
    """Active spherical-harmonic degree in [0, 3]."""
    do_normals: bool
    """Whether normal prior, depth-normal consistency, and flatness losses are active."""
    normal_ramp: float
    """Effective normal-prior loss weight for this step."""
    cons_weight: float
    """Effective Sobel depth-normal consistency loss weight for this step."""
    do_gate: bool
    """Whether the 30-degree contradiction gate filters normal prior pixels."""
    do_absgrad: bool
    """Whether gsplat accumulates absgrad statistics for Stage-1 refinement."""
    do_refine: bool
    """Whether Stage-1 budget-throttled densification runs after backward."""
    do_median_scale: bool
    """Whether periodic max-to-median scale regularization runs on this step."""
    do_color_reg: bool
    """Whether periodic gamut, SH, and soft-max-scale regularization runs on this step."""
    do_spawn: bool
    """Whether Stage-2 RGB-error surfel spawning is scheduled on this step."""


@dataclass(frozen=True, slots=True)
class ResolvedLearningRates:
    """Effective initial and final learning rates resolved from scene scale and config."""

    means: float
    """Initial Gaussian-mean LR (metres)."""
    means_final: float
    """Final Gaussian-mean LR (metres)."""
    scales: float
    """Initial log-scale LR."""
    scales_final: float
    """Final log-scale LR."""
    quats: float
    """Initial quaternion LR."""
    quats_final: float
    """Final quaternion LR."""
    opacities: float
    """Opacity logit LR."""
    sh0: float
    """SH DC coefficient LR."""
    shN: float
    """Higher-order SH coefficient LR."""


def resolve_learning_rates(constants: MetricTrainingConstants, config: TrainConfig) -> ResolvedLearningRates:
    """Resolve effective optimizer learning rates from metric constants and config multipliers."""
    return ResolvedLearningRates(
        means=constants.means_lr * config.lr_means_mult,
        means_final=constants.means_lr_final,
        scales=BASE_SCALES_LR * config.lr_scales,
        scales_final=FINAL_SCALES_LR,
        quats=BASE_QUATS_LR * config.lr_quats,
        quats_final=FINAL_QUATS_LR,
        opacities=BASE_OPACITIES_LR * config.lr_opa,
        sh0=BASE_SH0_LR * config.lr_sh0,
        shN=BASE_SHN_LR * config.lr_sh_rest,
    )


def is_wide_step(step: int, *, wide_ratio_num: int, wide_ratio_den: int) -> bool:
    """Return whether ``step`` trains on wide views under a Bresenham interleaving schedule."""
    if wide_ratio_num <= 0 or wide_ratio_den <= 0 or wide_ratio_num > wide_ratio_den:
        raise ValueError(f"invalid wide ratio {wide_ratio_num}/{wide_ratio_den}")
    return ((step * wide_ratio_num) % wide_ratio_den) < wide_ratio_num


def build_schedule(config: TrainConfig) -> Schedule:
    """Precompute integer stage, ramp, refinement, and spawn boundaries from ``config``."""
    opt_steps: int = config.opt_steps
    s2: Stage2Config | None = config.stage2
    stage2_steps: int = 0 if s2 is None else s2.steps
    return Schedule(
        config=config,
        opt_steps=opt_steps,
        total_steps=config.total_steps,
        refine_start=int(round(opt_steps * config.refine_start_frac)),
        refine_stop=int(round(opt_steps * config.refine_stop_frac)),
        normal_start=int(round(opt_steps * config.normal_start_frac)),
        normal_ramp_steps=max(1, int(round(opt_steps * config.normal_ramp_frac))),
        gate_start=int(round(opt_steps * config.gate_start_frac)),
        cons_boost_start=int(round(opt_steps * config.cons_boost_start_frac)),
        cons_boost_ramp=max(1, int(round(opt_steps * config.cons_boost_ramp_frac))),
        wide2_start=int(round(opt_steps * config.wide2_frac)),
        wide1_start=int(round(opt_steps * (1.0 - config.wide1_frac))),
        sh_step=max(1, int(round(opt_steps * config.sh_step_frac))),
        stage2_lock_step=0 if s2 is None else int(round(stage2_steps * s2.lock_frac)),
        spawn_stop_step=opt_steps + (0 if s2 is None else int(round(stage2_steps * s2.spawn_stop_frac))),
    )


def plan_step(step: int, schedule: Schedule) -> StepPlan:
    """Compute all camera, resolution, loss-weight, and strategy decisions for ``step``."""
    if step < 0 or step >= schedule.total_steps:
        raise ValueError(f"step {step} out of range [0, {schedule.total_steps})")
    cfg: TrainConfig = schedule.config
    do_color_reg: bool = step % cfg.color_reg_every == 0

    if step < schedule.opt_steps:
        use_wide: bool = is_wide_step(step, wide_ratio_num=cfg.wide_ratio_num, wide_ratio_den=cfg.wide_ratio_den)
        tag: CameraTag = "wide" if use_wide else "uw"
        if use_wide:
            factor: int = 4 if step < schedule.wide2_start else (2 if step < schedule.wide1_start else 1)
            batch_n: int = cfg.batch_wide1 if factor == 1 else cfg.batch_size
            depth_mult: float = cfg.wide_depth_mult
            normal_mult: float = cfg.wide_normal_mult
        else:
            factor = 1
            batch_n = cfg.batch_size
            depth_mult = cfg.uw_depth_mult
            normal_mult = cfg.uw_normal_mult
        do_normals: bool = step >= schedule.normal_start
        normal_ramp: float = (
            min(1.0, (step - schedule.normal_start + 1) / schedule.normal_ramp_steps) * normal_mult if do_normals else 0.0
        )
        cons_ramp: float = (
            min(1.0, (step - schedule.cons_boost_start + 1) / schedule.cons_boost_ramp)
            if step >= schedule.cons_boost_start
            else 0.0
        )
        cons_weight: float = (cfg.cons_base_ratio + cfg.cons_boost_delta * cons_ramp) * normal_ramp
        do_absgrad: bool = step <= schedule.refine_stop
        return StepPlan(
            step=step,
            in_stage2=False,
            tag=tag,
            factor=factor,
            batch_n=batch_n,
            depth_mult=depth_mult,
            normal_mult=normal_mult,
            rgb_mult=1.0,
            active_sh=min(step // schedule.sh_step, 3),
            do_normals=do_normals,
            normal_ramp=normal_ramp,
            cons_weight=cons_weight,
            do_gate=step >= schedule.gate_start,
            do_absgrad=do_absgrad,
            do_refine=do_absgrad and step > schedule.refine_start and step % cfg.refine_every == 0,
            do_median_scale=do_normals and step % cfg.median_scale_every == 0,
            do_color_reg=do_color_reg,
            do_spawn=False,
        )

    s2: Stage2Config | None = cfg.stage2
    if s2 is None:
        raise RuntimeError(f"step {step} entered Stage 2 without Stage2Config")
    s2_step: int = step - schedule.opt_steps
    # Restore balanced Stage-1 interleaving and full geometry in the tail so uw depth/normals/RGB stay locked.
    in_final_lock: bool = s2_step >= schedule.stage2_lock_step
    wr_num: int = cfg.wide_ratio_num if in_final_lock else s2.wide_ratio_num
    wr_den: int = cfg.wide_ratio_den if in_final_lock else s2.wide_ratio_den
    use_wide = is_wide_step(s2_step, wide_ratio_num=wr_num, wide_ratio_den=wr_den)
    tag = "wide" if use_wide else "uw"
    if use_wide:
        batch_n = s2.wide_batch
        geom_mult: float = 1.0 if in_final_lock else s2.wide_geom_mult
        depth_mult = cfg.wide_depth_mult * geom_mult
        normal_mult = cfg.wide_normal_mult * geom_mult
        rgb_mult: float = s2.lock_wide_rgb_mult if in_final_lock else s2.wide_rgb_mult
    else:
        batch_n = cfg.batch_size
        geom_mult = 1.0 if in_final_lock else s2.uw_geom_mult
        depth_mult = cfg.uw_depth_mult * geom_mult
        normal_mult = cfg.uw_normal_mult * geom_mult
        rgb_mult = s2.lock_uw_rgb_mult if in_final_lock else s2.uw_rgb_mult
    do_spawn: bool = (
        s2.spawn_per_event > 0
        and use_wide
        and step <= schedule.spawn_stop_step
        and s2_step % s2.spawn_every == 0
    )
    return StepPlan(
        step=step,
        in_stage2=True,
        tag=tag,
        factor=1,
        batch_n=batch_n,
        depth_mult=depth_mult,
        normal_mult=normal_mult,
        rgb_mult=rgb_mult,
        active_sh=3,
        do_normals=True,
        normal_ramp=normal_mult,
        cons_weight=s2.cons_weight_ratio * normal_mult,
        do_gate=True,
        do_absgrad=False,
        do_refine=False,
        do_median_scale=step % cfg.median_scale_every == 0,
        do_color_reg=do_color_reg,
        do_spawn=do_spawn,
    )


@dataclass(frozen=True, slots=True)
class _CameraGroupTensors:
    """Pre-packed per-camera-group GPU tensors for zero-overhead batch indexing."""

    count: int
    """Number of training cameras in this group."""
    cache_indices: Int64[torch.Tensor, "n_cam"]
    """Resident cache slot index for each training camera."""
    viewmats: Float32[torch.Tensor, "n_cam 4 4"]
    """OpenCV world-to-camera matrices."""
    cam_centers: Float32[torch.Tensor, "n_cam 3"]
    """World-space camera origins."""
    cam_rotations: Float32[torch.Tensor, "n_cam 3 3"]
    """World-to-camera rotation blocks."""
    ks_by_factor: dict[int, Float32[torch.Tensor, "n_cam 3 3"]]
    """Scaled pinhole intrinsic matrices keyed by downscale factor."""
    ray_intrinsics_by_factor: dict[int, Float32[torch.Tensor, "n_cam 4"]]
    """Packed ``[1/fx, 1/fy, cx, cy]`` per downscale factor for Triton geometry and spawning."""
    wh_by_factor: dict[int, tuple[int, int]]
    """Rendered ``(width, height)`` in pixels per downscale factor."""


@dataclass(slots=True)
class _ViewStream:
    """Deterministic epoch-shuffled view stream on device with slice cursor."""

    indices: Int64[torch.Tensor, "n_views"]
    """Pre-generated stream of camera-group indices."""
    ptr: int = 0
    """Current cursor into ``indices``."""

    def take(self, batch_n: int) -> Int64[torch.Tensor, "b"]:
        """Return the next ``batch_n`` camera indices and advance the cursor."""
        sel: Int64[torch.Tensor, "b"] = self.indices[self.ptr : self.ptr + batch_n]
        self.ptr += batch_n
        return sel


@dataclass(frozen=True, slots=True)
class _RenderedBatch:
    """Outputs and target tensors for one rendered training batch."""

    rgb_bhw3: Float32[torch.Tensor, "b h w 3"]
    """Composited predicted sRGB clamped to [0, 1]."""
    alpha_bhw1: Float32[torch.Tensor, "b h w 1"]
    """Composited alpha map."""
    target_rgb_bhw3: Float32[torch.Tensor, "b h w 3"]
    """Ground-truth sRGB in [0, 1]."""
    target_dep_bhw1: Float32[torch.Tensor, "b h w 1"]
    """Ground-truth metric depth in metres."""
    target_nrm_bhw3: Float32[torch.Tensor, "b h w 3"] | None
    """Ground-truth camera-space unit normals when ``plan.do_normals`` is active."""
    scales_n3: Float32[torch.Tensor, "n 3"]
    """Activated positive Gaussian scales."""
    ray_intrinsics_b4: Float32[torch.Tensor, "b 4"]
    """Packed ``[1/fx, 1/fy, cx, cy]`` for the batch."""
    cam_c_b3: Float32[torch.Tensor, "b 3"]
    """Camera origins for the batch."""
    cam_r_b33: Float32[torch.Tensor, "b 3 3"]
    """World-to-camera rotations for the batch."""
    info: dict[str, Any]
    """gsplat rasterization metadata dictionary."""


def _resize_signal_chunked(
    source: torch.Tensor,
    out_hw: tuple[int, int],
    *,
    antialias: bool,
    max_value: float,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Resize a resident NHW3 or NHW uint8/uint16 tensor on GPU in bounded chunks."""
    count: int = len(source)
    out_h: int = out_hw[0]
    out_w: int = out_hw[1]
    is_hwc: bool = source.ndim == 4
    out_shape: tuple[int, ...] = (count, out_h, out_w, int(source.shape[-1])) if is_hwc else (count, out_h, out_w)
    out: torch.Tensor = torch.empty(out_shape, dtype=source.dtype, device=source.device)
    for start in range(0, count, chunk_size):
        end: int = min(start + chunk_size, count)
        chunk_nchw: torch.Tensor = (
            source[start:end].permute(0, 3, 1, 2).float() if is_hwc else source[start:end].unsqueeze(1).float()
        )
        resized: torch.Tensor = F.interpolate(
            chunk_nchw,
            (out_h, out_w),
            mode="bilinear",
            align_corners=False,
            antialias=antialias,
        )
        clamped: torch.Tensor = resized.clamp(0.0, max_value).to(source.dtype)
        out[start:end] = clamped.permute(0, 2, 3, 1) if is_hwc else clamped.squeeze(1)
    return out


def prebuild_pyramid(
    cache: GpuTrainingCache,
    device: torch.device,
) -> dict[tuple[CameraTag, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Pre-downscale wide signals to 2x and 4x on GPU once, and align factor-1 wide normals to RGB."""
    height: int = int(cache.wide_rgb_nhw3.shape[1])
    width: int = int(cache.wide_rgb_nhw3.shape[2])
    wide_nrm_1x: torch.Tensor = (
        cache.wide_normal_nhw3
        if tuple(cache.wide_normal_nhw3.shape[1:3]) == (height, width)
        else _resize_signal_chunked(cache.wide_normal_nhw3, (height, width), antialias=False, max_value=255.0)
    )
    pyramid: dict[tuple[CameraTag, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {
        ("wide", 1): (cache.wide_rgb_nhw3, cache.wide_depth_nhw, wide_nrm_1x),
        ("uw", 1): (cache.uw_rgb_nhw3, cache.uw_depth_nhw, cache.uw_normal_nhw3),
    }
    for factor in (2, 4):
        out_hw: tuple[int, int] = (height // factor, width // factor)
        rgb_out: torch.Tensor = _resize_signal_chunked(cache.wide_rgb_nhw3, out_hw, antialias=True, max_value=255.0)
        dep_out: torch.Tensor = _resize_signal_chunked(cache.wide_depth_nhw, out_hw, antialias=False, max_value=65535.0)
        nrm_out: torch.Tensor = _resize_signal_chunked(cache.wide_normal_nhw3, out_hw, antialias=False, max_value=255.0)
        pyramid[("wide", factor)] = (rgb_out, dep_out, nrm_out)
    _ = device
    return pyramid


def _initialize_splats(
    seed_path: Path,
    device: torch.device,
    lrs: ResolvedLearningRates,
    config: TrainConfig,
    rng_gpu: torch.Generator,
) -> tuple[torch.nn.ParameterDict, dict[str, SelectiveAdam]]:
    """Initialize Gaussians using multi-threaded SciPy KDTree 3-NN scales and SelectiveAdam."""
    seed_data: tuple[np.ndarray, np.ndarray] = read_metric_seed(seed_path)
    points_n3: Float32[np.ndarray, "n 3"] = seed_data[0]
    colors_n3: Float32[np.ndarray, "n 3"] = seed_data[1]
    count: int = len(points_n3)
    tree: KDTree = KDTree(points_n3)
    nn_query: tuple[np.ndarray, np.ndarray] = tree.query(points_n3, k=4, workers=-1)
    dists_n4: np.ndarray = nn_query[0]
    avg_dist_n1: Float32[np.ndarray, "n 1"] = positive_neighbor_distances(
        dists_n4[:, 1:].mean(axis=1, keepdims=True).astype(np.float32)
    )
    log_scales_n3: Float32[np.ndarray, "n 3"] = np.log(np.repeat(avg_dist_n1, 3, axis=1)).astype(np.float32)
    quats_n4: Float32[torch.Tensor, "n 4"] = F.normalize(
        torch.randn((count, 4), generator=rng_gpu, device=device, dtype=torch.float32), dim=-1
    )
    sh0_n13: Float32[torch.Tensor, "n 1 3"] = ((torch.from_numpy(colors_n3).to(device) - 0.5) / SH_C0).unsqueeze(1)
    sh_rest_n153: Float32[torch.Tensor, "n 15 3"] = torch.zeros((count, 15, 3), device=device, dtype=torch.float32)
    opacity_logit: float = math.log(config.init_opacity / (1.0 - config.init_opacity))
    opacities_n: Float32[torch.Tensor, "n"] = torch.full((count,), opacity_logit, device=device, dtype=torch.float32)
    splats = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(torch.from_numpy(points_n3).to(device)),
            "scales": torch.nn.Parameter(torch.from_numpy(log_scales_n3).to(device)),
            "quats": torch.nn.Parameter(quats_n4),
            "opacities": torch.nn.Parameter(opacities_n),
            "sh0": torch.nn.Parameter(sh0_n13),
            "shN": torch.nn.Parameter(sh_rest_n153),
        }
    )
    lr_by_param: dict[str, float] = {
        "means": lrs.means,
        "scales": lrs.scales,
        "quats": lrs.quats,
        "opacities": lrs.opacities,
        "sh0": lrs.sh0,
        "shN": lrs.shN,
    }
    optimizers: dict[str, SelectiveAdam] = {
        name: SelectiveAdam([{"params": [splats[name]], "lr": lr, "name": name}], eps=1e-15, betas=(0.9, 0.999))
        for name, lr in lr_by_param.items()
    }
    return splats, optimizers


def _build_camera_groups(cache: GpuTrainingCache, device: torch.device) -> dict[CameraTag, _CameraGroupTensors]:
    """Pack per-camera-group matrices and downscaled intrinsics on GPU."""
    groups: dict[CameraTag, _CameraGroupTensors] = {}
    train_list: list[int] = cache.train_indices.tolist()
    for tag in ("wide", "uw"):
        tag_typed: CameraTag = tag
        cams: list[TrainingCamera] = [cache.cameras[i] for i in train_list if cache.cameras[i].camera == tag_typed]
        if not cams:
            raise RuntimeError(f"training cache has no {tag_typed} training cameras")
        cache_indices: Int64[torch.Tensor, "n_cam"] = torch.tensor([c.cache_index for c in cams], dtype=torch.long, device=device)
        viewmats: Float32[torch.Tensor, "n_cam 4 4"] = torch.stack([c.viewmat_44 for c in cams]).to(device)
        world_from_cam: Float32[torch.Tensor, "n_cam 4 4"] = torch.linalg.inv(viewmats)
        cam_centers: Float32[torch.Tensor, "n_cam 3"] = world_from_cam[:, :3, 3].contiguous()
        cam_rotations: Float32[torch.Tensor, "n_cam 3 3"] = viewmats[:, :3, :3].contiguous()
        factors: tuple[int, ...] = (1, 2, 4) if tag_typed == "wide" else (1,)
        ks_by_factor: dict[int, Float32[torch.Tensor, "n_cam 3 3"]] = {}
        ray_intrinsics_by_factor: dict[int, Float32[torch.Tensor, "n_cam 4"]] = {}
        wh_by_factor: dict[int, tuple[int, int]] = {}
        for factor in factors:
            ks_b33: Float32[torch.Tensor, "n_cam 3 3"] = torch.stack([c.K_33 for c in cams]).to(device).clone()
            ks_b33[:, :2] /= factor
            ks_by_factor[factor] = ks_b33
            ray_intrinsics_by_factor[factor] = torch.stack(
                (1.0 / ks_b33[:, 0, 0], 1.0 / ks_b33[:, 1, 1], ks_b33[:, 0, 2], ks_b33[:, 1, 2]),
                dim=-1,
            ).contiguous()
            wh_by_factor[factor] = (cams[0].width // factor, cams[0].height // factor)
        groups[tag_typed] = _CameraGroupTensors(
            count=len(cams),
            cache_indices=cache_indices,
            viewmats=viewmats,
            cam_centers=cam_centers,
            cam_rotations=cam_rotations,
            ks_by_factor=ks_by_factor,
            ray_intrinsics_by_factor=ray_intrinsics_by_factor,
            wh_by_factor=wh_by_factor,
        )
    return groups


def _make_shuffled_stream(count: int, total_views: int, rng: random.Random) -> list[int]:
    """Generate a deterministic without-replacement epoch-shuffled index stream."""
    stream: list[int] = []
    while len(stream) < total_views:
        epoch: list[int] = list(range(count))
        rng.shuffle(epoch)
        stream.extend(epoch)
    return stream[:total_views]


def quat_from_z_axis(normal_k3: Float32[torch.Tensor, "k 3"]) -> Float32[torch.Tensor, "k 4"]:
    """Build unit WXYZ quaternions whose local +Z axis aligns with unit ``normal_k3``."""
    unit_k3: Float32[torch.Tensor, "k 3"] = F.normalize(normal_k3, dim=-1)
    dot_k: Float32[torch.Tensor, "k"] = unit_k3[:, 2]
    w_k: Float32[torch.Tensor, "k"] = 1.0 + dot_k
    x_k: Float32[torch.Tensor, "k"] = -unit_k3[:, 1]
    y_k: Float32[torch.Tensor, "k"] = unit_k3[:, 0]
    z_k: Float32[torch.Tensor, "k"] = torch.zeros_like(w_k)
    anti_k: torch.Tensor = dot_k < -0.9999
    raw_k4: Float32[torch.Tensor, "k 4"] = torch.stack(
        (
            torch.where(anti_k, torch.zeros_like(w_k), w_k),
            torch.where(anti_k, torch.ones_like(x_k), x_k),
            torch.where(anti_k, torch.zeros_like(y_k), y_k),
            z_k,
        ),
        dim=-1,
    )
    return F.normalize(raw_k4, dim=-1)


def _append_gaussians(
    splats: torch.nn.ParameterDict,
    optimizers: dict[str, SelectiveAdam],
    strategy_state: dict[str, Any],
    additions: Mapping[str, torch.Tensor],
) -> None:
    """Append new Gaussians to ``splats``, zero-padding every per-Gaussian optimizer and strategy tensor."""
    old_count: int = len(splats["means"])
    added_count: int = len(additions["means"])
    for param_name, add_tensor in additions.items():
        old_param: torch.nn.Parameter = splats[param_name]
        new_param: torch.nn.Parameter = torch.nn.Parameter(torch.cat((old_param.data, add_tensor), dim=0))
        splats[param_name] = new_param
        optimizer: SelectiveAdam = optimizers[param_name]
        old_state: dict[str, Any] | None = optimizer.state.pop(old_param, None)
        optimizer.param_groups[0]["params"] = [new_param]
        if old_state is not None:
            new_state: dict[str, Any] = {}
            for state_key, state_val in old_state.items():
                if isinstance(state_val, torch.Tensor) and state_val.ndim >= 1 and state_val.shape[0] == old_count:
                    pad: torch.Tensor = torch.zeros((added_count, *state_val.shape[1:]), device=state_val.device, dtype=state_val.dtype)
                    new_state[state_key] = torch.cat((state_val, pad), dim=0)
                else:
                    new_state[state_key] = state_val
            optimizer.state[new_param] = new_state

    for state_key, state_val in list(strategy_state.items()):
        if isinstance(state_val, torch.Tensor) and state_val.ndim >= 1 and state_val.shape[0] == old_count:
            pad_stat: torch.Tensor = torch.zeros((added_count, *state_val.shape[1:]), device=state_val.device, dtype=state_val.dtype)
            strategy_state[state_key] = torch.cat((state_val, pad_stat), dim=0)


@torch.no_grad()
def spawn_surface_surfels_from_rgb_error(
    splats: torch.nn.ParameterDict,
    optimizers: dict[str, SelectiveAdam],
    strategy_state: dict[str, Any],
    *,
    plane_bhw4: Float32[torch.Tensor, "b h w 4"],
    alpha_bhw1: Float32[torch.Tensor, "b h w 1"],
    target_rgb_bhw3: Float32[torch.Tensor, "b h w 3"],
    pred_rgb_bhw3: Float32[torch.Tensor, "b h w 3"],
    ray_intrinsics_b4: Float32[torch.Tensor, "b 4"],
    cam_c_b3: Float32[torch.Tensor, "b 3"],
    cam_r_b33: Float32[torch.Tensor, "b 3 3"],
    k_spawn: int,
    stage2: Stage2Config = _STAGE2_BASE,
    rng_gpu: torch.Generator | None = None,
) -> int:
    """Spawn thin tangent-aligned surfels on the fitted PGSR surface at high-RGB-error pixels."""
    if k_spawn <= 0:
        return 0
    _batch_n, height_px, width_px, _channels = plane_bhw4.shape
    device: torch.device = plane_bhw4.device

    inv_fx_b: Float32[torch.Tensor, "b"] = ray_intrinsics_b4[:, 0]
    inv_fy_b: Float32[torch.Tensor, "b"] = ray_intrinsics_b4[:, 1]
    cx_b: Float32[torch.Tensor, "b"] = ray_intrinsics_b4[:, 2]
    cy_b: Float32[torch.Tensor, "b"] = ray_intrinsics_b4[:, 3]

    err_bhw: Float32[torch.Tensor, "b h w"] = (target_rgb_bhw3 - pred_rgb_bhw3).abs().mean(dim=-1)
    px_w: Float32[torch.Tensor, "w"] = torch.arange(width_px, device=device, dtype=torch.float32) + 0.5
    py_h: Float32[torch.Tensor, "h"] = torch.arange(height_px, device=device, dtype=torch.float32) + 0.5
    rx_b1w: Float32[torch.Tensor, "b 1 w"] = ((px_w[None, :] - cx_b[:, None]) * inv_fx_b[:, None]).unsqueeze(1)
    ry_bh1: Float32[torch.Tensor, "b h 1"] = ((py_h[None, :] - cy_b[:, None]) * inv_fy_b[:, None]).unsqueeze(2)

    plane_result: tuple[Float32[torch.Tensor, "b h w"], torch.Tensor] = plane_depth_from_rays(
        plane_bhw4,
        rx_b1w,
        ry_bh1,
        alpha_bhw1,
        min_alpha=0.5,
        min_depth=stage2.spawn_min_depth_m,
        max_depth=stage2.spawn_max_depth_m,
    )
    depth_bhw: Float32[torch.Tensor, "b h w"] = plane_result[0]
    valid_bhw: torch.Tensor = plane_result[1] & (err_bhw >= stage2.spawn_min_err)

    # Exclude an 8 px border where wide-camera vignetting or partial coverage creates spurious RGB error.
    border: int = min(8, height_px // 4, width_px // 4)
    if border > 0:
        valid_bhw[:, :border, :] = False
        valid_bhw[:, -border:, :] = False
        valid_bhw[:, :, :border] = False
        valid_bhw[:, :, -border:] = False

    n_valid: int = int(valid_bhw.sum().item())
    if n_valid == 0:
        return 0
    k: int = min(k_spawn, n_valid)
    score_flat: torch.Tensor = torch.where(valid_bhw, err_bhw, torch.full_like(err_bhw, -1.0)).reshape(-1)
    # Sample uniformly from the top 2k pixels so spawned surfels spread across strokes instead of clumping on one edge.
    pool_k: int = min(k * 2, n_valid)
    top_idx: torch.Tensor = torch.topk(score_flat, pool_k).indices
    flat_idx: torch.Tensor = top_idx[torch.randperm(pool_k, generator=rng_gpu, device=device)[:k]] if pool_k > k else top_idx

    hw: int = height_px * width_px
    b_idx: torch.Tensor = flat_idx // hw
    rem_idx: torch.Tensor = flat_idx % hw
    y_idx: torch.Tensor = rem_idx // width_px
    x_idx: torch.Tensor = rem_idx % width_px

    z_k: Float32[torch.Tensor, "k"] = depth_bhw.reshape(-1)[flat_idx]
    rx_k: Float32[torch.Tensor, "k"] = (x_idx.float() + 0.5 - cx_b[b_idx]) * inv_fx_b[b_idx]
    ry_k: Float32[torch.Tensor, "k"] = (y_idx.float() + 0.5 - cy_b[b_idx]) * inv_fy_b[b_idx]
    pts_cam_k3: Float32[torch.Tensor, "k 3"] = torch.stack((rx_k * z_k, ry_k * z_k, z_k), dim=-1)
    rot_k33: Float32[torch.Tensor, "k 3 3"] = cam_r_b33[b_idx]
    new_means_k3: Float32[torch.Tensor, "k 3"] = (
        torch.bmm(rot_k33.transpose(1, 2), pts_cam_k3.unsqueeze(-1)).squeeze(-1) + cam_c_b3[b_idx]
    )

    cam_normal_k3: Float32[torch.Tensor, "k 3"] = F.normalize(plane_bhw4.reshape(-1, 4)[flat_idx, :3], dim=-1)
    world_normal_k3: Float32[torch.Tensor, "k 3"] = torch.bmm(
        rot_k33.transpose(1, 2), cam_normal_k3.unsqueeze(-1)
    ).squeeze(-1)
    new_quats_k4: Float32[torch.Tensor, "k 4"] = quat_from_z_axis(world_normal_k3)

    s_tangent_k: Float32[torch.Tensor, "k"] = (stage2.spawn_scale_px * z_k * inv_fx_b[b_idx]).clamp(
        stage2.spawn_min_tangent_m, stage2.spawn_max_tangent_m
    )
    s_normal_k: Float32[torch.Tensor, "k"] = (stage2.spawn_normal_ratio * s_tangent_k).clamp(
        stage2.spawn_min_normal_m, stage2.spawn_max_normal_m
    )
    new_scales_k3: Float32[torch.Tensor, "k 3"] = torch.log(torch.stack((s_tangent_k, s_tangent_k, s_normal_k), dim=-1))

    new_rgb_k3: Float32[torch.Tensor, "k 3"] = target_rgb_bhw3.reshape(-1, 3)[flat_idx].clamp(0.01, 0.99)
    new_sh0_k13: Float32[torch.Tensor, "k 1 3"] = ((new_rgb_k3 - 0.5) / SH_C0).unsqueeze(1)
    new_sh_rest_k153: Float32[torch.Tensor, "k 15 3"] = torch.zeros((k, 15, 3), device=device, dtype=torch.float32)
    new_opa_k: Float32[torch.Tensor, "k"] = torch.full((k,), math.log(0.22 / 0.78), device=device, dtype=torch.float32)

    _append_gaussians(
        splats,
        optimizers,
        strategy_state,
        {
            "means": new_means_k3,
            "scales": new_scales_k3,
            "quats": new_quats_k4,
            "opacities": new_opa_k,
            "sh0": new_sh0_k13,
            "shN": new_sh_rest_k153,
        },
    )
    return k


def _render_step(
    plan: StepPlan,
    splats: torch.nn.ParameterDict,
    group: _CameraGroupTensors,
    pyramid_level: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    sel: Int64[torch.Tensor, "b"],
    *,
    strategy: DefaultStrategy,
    strategy_optimizers: dict[str, torch.optim.Optimizer],
    strategy_state: dict[str, Any],
    rng_gpu: torch.Generator,
) -> _RenderedBatch:
    """Gather batch targets, compute tangent-plane features, and rasterize one training batch."""
    cache_idx: Int64[torch.Tensor, "b"] = group.cache_indices[sel]
    rgb_nhw3: UInt8[torch.Tensor, "n h w 3"] = pyramid_level[0]
    dep_nhw: UInt16[torch.Tensor, "n h w"] = pyramid_level[1]
    nrm_nhw3: UInt8[torch.Tensor, "n h w 3"] = pyramid_level[2]
    target_rgb_bhw3: Float32[torch.Tensor, "b h w 3"] = rgb_nhw3[cache_idx].float().mul_(1.0 / 255.0)
    # Reinterpret uint16 as int16 for CUDA gather (PyTorch lacks uint16 index kernels), then view back.
    target_dep_bhw1: Float32[torch.Tensor, "b h w 1"] = (
        dep_nhw.view(torch.int16)[cache_idx].view(torch.uint16).unsqueeze(-1).float().mul_(1e-3)
    )
    target_nrm_bhw3: Float32[torch.Tensor, "b h w 3"] | None = (
        decode_normal_uint8(nrm_nhw3[cache_idx]) if plan.do_normals else None
    )

    k_sh: int = (plan.active_sh + 1) ** 2 - 1
    viewmats_b44: Float32[torch.Tensor, "b 4 4"] = group.viewmats[sel]
    ks_b33: Float32[torch.Tensor, "b 3 3"] = group.ks_by_factor[plan.factor][sel]
    cam_c_b3: Float32[torch.Tensor, "b 3"] = group.cam_centers[sel]
    cam_r_b33: Float32[torch.Tensor, "b 3 3"] = group.cam_rotations[sel]
    ray_intrinsics_b4: Float32[torch.Tensor, "b 4"] = group.ray_intrinsics_by_factor[plan.factor][sel]
    wh: tuple[int, int] = group.wh_by_factor[plan.factor]
    width_px: int = wh[0]
    height_px: int = wh[1]
    device: torch.device = splats["means"].device
    bg_b113: Float32[torch.Tensor, "b 1 1 3"] = torch.rand(
        (plan.batch_n, 1, 1, 3), generator=rng_gpu, dtype=torch.float32, device=device
    )

    scales_n3: Float32[torch.Tensor, "n 3"] = torch.exp(splats["scales"])
    opa_n: Float32[torch.Tensor, "n"] = torch.sigmoid(splats["opacities"])
    colors_nk3: Float32[torch.Tensor, "n k 3"] = (
        splats["sh0"] if k_sh == 0 else torch.cat((splats["sh0"], splats["shN"][:, :k_sh]), dim=1)
    )
    # gsplat 1.6 rasterization() and batched_plane_features() both normalize quats internally.
    plane_bn4: Float32[torch.Tensor, "b n 4"] = batched_plane_features(
        splats["means"], splats["scales"], splats["quats"], cam_c_b3, cam_r_b33
    )

    raster_out: tuple[torch.Tensor, torch.Tensor, dict[str, Any]] = rasterization(
        means=splats["means"],
        quats=splats["quats"],
        scales=scales_n3,
        opacities=opa_n,
        colors=colors_nk3,
        viewmats=viewmats_b44,
        Ks=ks_b33,
        width=width_px,
        height=height_px,
        packed=False,
        render_mode="RGB+ED",
        sh_degree=plan.active_sh,
        sparse_grad=False,
        absgrad=plan.do_absgrad,
        rasterize_mode="classic",
        extra_signals=plane_bn4,
        extra_signals_sh_degree=None,
    )
    rendered_bhw4: Float32[torch.Tensor, "b h w 4"] = raster_out[0]
    alpha_bhw1: Float32[torch.Tensor, "b h w 1"] = raster_out[1]
    info: dict[str, Any] = raster_out[2]
    if plan.do_absgrad:
        strategy.step_pre_backward(splats, strategy_optimizers, strategy_state, plan.step, info)

    rgb_bhw3: Float32[torch.Tensor, "b h w 3"] = (rendered_bhw4[..., :3] + (1.0 - alpha_bhw1) * bg_b113).clamp(0.0, 1.0)
    return _RenderedBatch(
        rgb_bhw3=rgb_bhw3,
        alpha_bhw1=alpha_bhw1,
        target_rgb_bhw3=target_rgb_bhw3,
        target_dep_bhw1=target_dep_bhw1,
        target_nrm_bhw3=target_nrm_bhw3,
        scales_n3=scales_n3,
        ray_intrinsics_b4=ray_intrinsics_b4,
        cam_c_b3=cam_c_b3,
        cam_r_b33=cam_r_b33,
        info=info,
    )


def _compute_step_loss(
    plan: StepPlan,
    batch: _RenderedBatch,
    splats: torch.nn.ParameterDict,
    constants: MetricTrainingConstants,
    config: TrainConfig,
    log_soft_max_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute photometric (L1 + Mojo fused SSIM), PGSR geometry, and regularization losses."""
    l1_loss: torch.Tensor = (batch.target_rgb_bhw3 - batch.rgb_bhw3).abs().mean()
    # hexels_mojo.fused_ssim differentiates wrt its first argument (prediction).
    ssim_val: torch.Tensor = fused_ssim(
        batch.rgb_bhw3.permute(0, 3, 1, 2),
        batch.target_rgb_bhw3.permute(0, 3, 1, 2),
        padding="same",
    )
    geom_loss: torch.Tensor = triton_geom_loss(
        batch.info["render_extra_signals"],
        batch.alpha_bhw1,
        batch.ray_intrinsics_b4,
        batch.target_dep_bhw1,
        batch.target_nrm_bhw3,
        do_gate=plan.do_gate,
        depth_weight=constants.depth_regularization_weight * plan.depth_mult,
        prior_weight=plan.normal_ramp,
        cons_weight=plan.cons_weight,
    )
    main_loss: torch.Tensor = plan.rgb_mult * (0.8 * l1_loss + 0.2 * (1.0 - ssim_val))
    loss: torch.Tensor = main_loss + geom_loss
    if plan.do_normals:
        loss = loss + (constants.flat_regularization_weight * config.flat_mult) * batch.scales_n3.amin(dim=-1).mean()
        if plan.do_median_scale:
            loss = loss + config.median_scale_weight * median_scale_regularization(
                splats["scales"], maximum_ratio=config.median_scale_max_ratio
            )

    k_sh: int = (plan.active_sh + 1) ** 2 - 1
    # Periodic gamut, SH, and soft upper-tail scale regularization; SelectiveAdam applies it strictly to visible splats.
    if plan.do_color_reg:
        if config.oob_sh0_weight > 0.0:
            rgb0: torch.Tensor = 0.5 + SH_C0 * splats["sh0"]
            loss = loss + (config.oob_sh0_weight * plan.rgb_mult) * (F.relu(-rgb0) + F.relu(rgb0 - 1.0)).pow(2).mean()
        if config.sh_reg_weight > 0.0 and k_sh > 0:
            loss = loss + (config.sh_reg_weight * plan.rgb_mult) * splats["shN"][:, :k_sh].pow(2).mean()
        if config.soft_scale_weight > 0.0:
            loss = loss + config.soft_scale_weight * F.relu(splats["scales"] - log_soft_max_scale).pow(2).mean()

    return loss, main_loss, geom_loss


def _step_optimizers(
    plan: StepPlan,
    optimizers: dict[str, SelectiveAdam],
    schedulers: tuple[torch.optim.lr_scheduler.ExponentialLR, ...],
    radii: torch.Tensor,
) -> None:
    """Step visible-only SelectiveAdam optimizers and decay learning rates."""
    k_sh: int = (plan.active_sh + 1) ** 2 - 1
    visible_n: torch.Tensor = (radii.amax(dim=-1) > 0).any(dim=0)
    for param_name, optimizer in optimizers.items():
        if param_name == "shN" and k_sh == 0:
            continue
        optimizer.step(visibility=visible_n)
        optimizer.zero_grad(set_to_none=True)
    for scheduler in schedulers:
        scheduler.step()


def _maybe_refine(
    plan: StepPlan,
    splats: torch.nn.ParameterDict,
    strategy: DefaultStrategy,
    strategy_optimizers: dict[str, torch.optim.Optimizer],
    strategy_state: dict[str, Any],
    info: dict[str, Any],
    config: TrainConfig,
    refinement_steps: list[int],
    strategy_trajectory: list[StrategyEvent],
    training_log: Any,
) -> None:
    """Update gsplat absgrad stats and run budget-throttled Stage-1 densification when scheduled."""
    if not plan.do_absgrad:
        return
    count_before: int = len(splats["means"])
    opa_max_before: float = 0.0
    if plan.do_refine:
        opa_max_before = float(torch.sigmoid(splats["opacities"]).max().item())
        budget: int = max(0, config.cap_points - count_before)
        k_add: int = min(budget, config.max_add_per_refine)
        if k_add <= 0:
            strategy.grow_grad2d = 1e9
        else:
            grads_n: torch.Tensor = strategy_state["grad2d"] / strategy_state["count"].clamp_min(1)
            kth_grad: float = float(torch.topk(grads_n, min(k_add, len(grads_n))).values[-1].item())
            strategy.grow_grad2d = max(config.grow_grad2d, kth_grad)
    strategy.step_post_backward(splats, strategy_optimizers, strategy_state, plan.step, info, packed=False)
    if plan.do_refine:
        refinement_steps.append(plan.step)
        event = StrategyEvent(
            step=plan.step,
            kind="refine",
            gaussian_count_before=count_before,
            gaussian_count_after=len(splats["means"]),
            opacity_max_before=opa_max_before,
            opacity_max_after=float(torch.sigmoid(splats["opacities"]).max().item()),
        )
        strategy_trajectory.append(event)
        training_log.write(
            f"Step {plan.step}: refine completed; "
            f"gaussians={event.gaussian_count_before}->{event.gaussian_count_after}; "
            f"opacity_max={event.opacity_max_before:.6f}->{event.opacity_max_after:.6f}.\n"
        )


def _maybe_spawn(
    plan: StepPlan,
    batch: _RenderedBatch,
    splats: torch.nn.ParameterDict,
    optimizers: dict[str, SelectiveAdam],
    strategy_state: dict[str, Any],
    stage2: Stage2Config | None,
    strategy_trajectory: list[StrategyEvent],
    training_log: Any,
    rng_gpu: torch.Generator,
) -> None:
    """Spawn PGSR surface-aligned surfels on high-RGB-error pixels when scheduled in Stage 2."""
    if not plan.do_spawn or stage2 is None:
        return
    count_before: int = len(splats["means"])
    rem_cap: int = stage2.cap_points - count_before
    if rem_cap <= 0:
        return
    opa_max_before: float = float(torch.sigmoid(splats["opacities"]).max().item())
    added: int = spawn_surface_surfels_from_rgb_error(
        splats,
        optimizers,
        strategy_state,
        plane_bhw4=batch.info["render_extra_signals"].detach(),
        alpha_bhw1=batch.alpha_bhw1.detach(),
        target_rgb_bhw3=batch.target_rgb_bhw3,
        pred_rgb_bhw3=batch.rgb_bhw3.detach(),
        ray_intrinsics_b4=batch.ray_intrinsics_b4,
        cam_c_b3=batch.cam_c_b3,
        cam_r_b33=batch.cam_r_b33,
        k_spawn=min(stage2.spawn_per_event, rem_cap),
        stage2=stage2,
        rng_gpu=rng_gpu,
    )
    if added > 0:
        event = StrategyEvent(
            step=plan.step,
            kind="spawn",
            gaussian_count_before=count_before,
            gaussian_count_after=len(splats["means"]),
            opacity_max_before=opa_max_before,
            opacity_max_after=float(torch.sigmoid(splats["opacities"]).max().item()),
        )
        strategy_trajectory.append(event)
        training_log.write(
            f"Step {plan.step}: spawned {added} surface surfels ({event.gaussian_count_before}->{event.gaussian_count_after}).\n"
        )


def train(
    cache: GpuTrainingCache,
    *,
    bundle_dir: Path,
    run_dir: Path,
    config: TrainConfig,
    seed: int = 42,
) -> TrainingResult:
    """Train metric-world Gaussians with batched gsplat 1.6, Triton PGSR, and Mojo fused SSIM."""
    device: torch.device = cache.wide_rgb_nhw3.device
    rng_gpu: torch.Generator = torch.Generator(device=device).manual_seed(seed)
    constants: MetricTrainingConstants = metric_training_constants(cache.scene_scale)
    lrs: ResolvedLearningRates = resolve_learning_rates(constants, config)
    schedule: Schedule = build_schedule(config)
    log_soft_max_scale: float = math.log(config.soft_max_scale_m)

    pyramid: dict[tuple[CameraTag, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = prebuild_pyramid(cache, device)
    init_out: tuple[torch.nn.ParameterDict, dict[str, SelectiveAdam]] = _initialize_splats(
        bundle_dir / "seed.ply", device, lrs, config, rng_gpu
    )
    splats: torch.nn.ParameterDict = init_out[0]
    optimizers: dict[str, SelectiveAdam] = init_out[1]
    strategy_optimizers: dict[str, torch.optim.Optimizer] = cast(dict[str, torch.optim.Optimizer], optimizers)

    total_steps: int = schedule.total_steps
    schedulers: tuple[torch.optim.lr_scheduler.ExponentialLR, ...] = (
        torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=(lrs.means_final / lrs.means) ** (1.0 / total_steps)),
        torch.optim.lr_scheduler.ExponentialLR(optimizers["quats"], gamma=(lrs.quats_final / lrs.quats) ** (1.0 / total_steps)),
        torch.optim.lr_scheduler.ExponentialLR(optimizers["scales"], gamma=(lrs.scales_final / lrs.scales) ** (1.0 / total_steps)),
    )

    groups: dict[CameraTag, _CameraGroupTensors] = _build_camera_groups(cache, device)
    py_rng: random.Random = random.Random(seed)
    streams: dict[CameraTag, _ViewStream] = {
        tag: _ViewStream(
            torch.tensor(_make_shuffled_stream(groups[tag].count, total_steps * config.batch_size, py_rng), dtype=torch.long, device=device)
        )
        for tag in ("wide", "uw")
    }

    # Disable blind 2D-radius splitting (refine_scale2d_stop_iter=0) so native-1x uw views never trigger count blow-up.
    strategy = DefaultStrategy(
        prune_opa=config.prune_opa,
        grow_grad2d=config.grow_grad2d,
        grow_scale3d=0.01,
        grow_scale2d=0.05,
        prune_scale3d=0.5,
        prune_scale2d=0.15,
        refine_scale2d_stop_iter=0,
        refine_start_iter=schedule.refine_start,
        refine_stop_iter=schedule.refine_stop,
        reset_every=1_000_000_000,
        refine_every=config.refine_every,
        pause_refine_after_reset=0,
        absgrad=True,
        revised_opacity=False,
        verbose=False,
    )
    strategy_state: dict[str, Any] = strategy.initialize_state(scene_scale=cache.scene_scale)

    run_dir.mkdir(parents=True, exist_ok=False)
    refinement_steps: list[int] = []
    strategy_trajectory: list[StrategyEvent] = []
    final_losses: dict[str, float] = {}

    torch.cuda.synchronize(device)
    started_at: float = time.perf_counter()
    with (run_dir / "training.log").open("w", encoding="utf-8", buffering=1) as training_log:
        for step in range(total_steps):
            plan: StepPlan = plan_step(step, schedule)
            sel: Int64[torch.Tensor, "b"] = streams[plan.tag].take(plan.batch_n)
            batch: _RenderedBatch = _render_step(
                plan,
                splats,
                groups[plan.tag],
                pyramid[(plan.tag, plan.factor)],
                sel,
                strategy=strategy,
                strategy_optimizers=strategy_optimizers,
                strategy_state=strategy_state,
                rng_gpu=rng_gpu,
            )
            losses: tuple[torch.Tensor, torch.Tensor, torch.Tensor] = _compute_step_loss(
                plan, batch, splats, constants, config, log_soft_max_scale
            )
            loss: torch.Tensor = losses[0]
            loss.backward()
            _step_optimizers(plan, optimizers, schedulers, batch.info["radii"])
            _maybe_refine(
                plan, splats, strategy, strategy_optimizers, strategy_state, batch.info, config, refinement_steps, strategy_trajectory, training_log
            )
            _maybe_spawn(plan, batch, splats, optimizers, strategy_state, config.stage2, strategy_trajectory, training_log, rng_gpu)
            if step + 1 == total_steps:
                final_losses = {
                    "main_loss": float(losses[1].detach().item()),
                    "geom_loss": float(losses[2].detach().item()),
                    "total_loss": float(loss.detach().item()),
                }

    torch.cuda.synchronize(device)
    training_wall_seconds: float = time.perf_counter() - started_at

    checkpoint_path: Path = run_dir / "checkpoints" / f"step-{total_steps - 1:09d}.pt"
    save_checkpoint(
        checkpoint_path,
        step=total_steps - 1,
        splats=splats,
        metadata={"seed": seed, "holdout_sha256": cache.holdout_sha256, "iterations": total_steps},
    )
    keep_n: torch.Tensor = opacity_export_mask(splats["opacities"].detach())
    export_splats(
        means=splats["means"].detach()[keep_n],
        scales=splats["scales"].detach()[keep_n],
        quats=splats["quats"].detach()[keep_n],
        opacities=splats["opacities"].detach()[keep_n],
        sh0=splats["sh0"].detach()[keep_n],
        shN=splats["shN"].detach()[keep_n],
        format="ply",
        save_to=str(run_dir / "splat.ply"),
    )
    return TrainingResult(
        splats=splats,
        training_wall_seconds=training_wall_seconds,
        gaussian_count=len(splats["means"]),
        exported_gaussian_count=int(keep_n.sum().item()),
        refinement_steps=tuple(refinement_steps),
        strategy_trajectory=tuple(strategy_trajectory),
        final_losses=final_losses,
    )
