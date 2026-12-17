"""Unit, schedule, Triton parity, and Stage-1/Stage-2 synthetic smoke tests for the batched trainer."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from gsplat import SelectiveAdam
from plyfile import PlyData

from gauss_surf.apis.train_gsplat import Config
from gauss_surf.train_gsplat.cache import GpuTrainingCache, TrainingCamera
from gauss_surf.train_gsplat.core import (
    metric_training_constants,
    per_frame_average_psnr,
    plane_depth_from_rays,
)
from gauss_surf.train_gsplat.renderer import RenderOutput, render_splats
from gauss_surf.train_gsplat.trainer import (
    PRESETS,
    QualityPreset,
    Schedule,
    Stage2Config,
    StepPlan,
    TrainConfig,
    build_schedule,
    is_wide_step,
    plan_step,
    quat_from_z_axis,
    resolve_learning_rates,
    spawn_surface_surfels_from_rgb_error,
    train,
)
from gauss_surf.train_gsplat.triton_geom import triton_geom_loss
from gauss_surf.train_gsplat.triton_plane import batched_plane_features


def test_is_wide_step_bresenham_ratio() -> None:
    """Bresenham camera interleaving hits exact 6/11 wide fraction over every 11-step cycle."""
    flags: list[bool] = [is_wide_step(step, wide_ratio_num=6, wide_ratio_den=11) for step in range(22)]
    assert sum(flags[:11]) == 6
    assert sum(flags[11:]) == 6
    assert is_wide_step(0, wide_ratio_num=1, wide_ratio_den=1) is True
    with pytest.raises(ValueError, match="invalid wide ratio"):
        is_wide_step(0, wide_ratio_num=12, wide_ratio_den=11)


def test_quality_presets_define_monotonic_pareto_curve() -> None:
    """Presets share one base config and scale step and surfel budgets monotonically."""
    presets: tuple[QualityPreset, ...] = ("fast_10x", "balanced_20s", "high_30s", "ultra_60s")
    configs: list[TrainConfig] = [TrainConfig.for_preset(preset) for preset in presets]
    assert set(PRESETS) == set(presets)
    assert configs[0].stage2 is None
    assert all(cfg.stage2 is not None for cfg in configs[1:])
    assert [cfg.total_steps for cfg in configs] == sorted(cfg.total_steps for cfg in configs)
    assert [cfg.max_points for cfg in configs] == sorted(cfg.max_points for cfg in configs)
    assert configs[-1].total_steps > configs[0].total_steps
    assert configs[-1].max_points > configs[0].max_points
    assert Config(video_id="seg").quality_preset == "fast_10x"


def test_resolve_learning_rates_applies_scene_scale_and_multipliers() -> None:
    """Effective LRs match base constants times config multipliers and metric scene scale."""
    cfg: TrainConfig = TrainConfig.for_preset("fast_10x")
    constants = metric_training_constants(2.5)
    lrs = resolve_learning_rates(constants, cfg)
    assert math.isclose(lrs.means, constants.means_lr * cfg.lr_means_mult)
    assert math.isclose(lrs.means_final, constants.means_lr_final)
    assert math.isclose(lrs.scales, 0.005 * cfg.lr_scales)
    assert math.isclose(lrs.quats, 0.001 * cfg.lr_quats)
    assert math.isclose(lrs.opacities, 0.05 * cfg.lr_opa)
    assert math.isclose(lrs.sh0, 0.0025 * cfg.lr_sh0)
    assert math.isclose(lrs.shN, (0.0025 / 20.0) * cfg.lr_sh_rest)


@pytest.mark.parametrize("preset", ("fast_10x", "balanced_20s", "high_30s", "ultra_60s"))
def test_plan_step_covers_all_boundaries_for_every_preset(preset: QualityPreset) -> None:
    """CPU unit test of the pure step schedule across Stage 1, Stage 2, and the final lock boundary."""
    cfg: TrainConfig = TrainConfig.for_preset(preset)
    sched: Schedule = build_schedule(cfg)
    plans: list[StepPlan] = [plan_step(step, sched) for step in range(sched.total_steps)]

    # Out-of-range steps fail cleanly.
    with pytest.raises(ValueError, match="out of range"):
        plan_step(-1, sched)
    with pytest.raises(ValueError, match="out of range"):
        plan_step(sched.total_steps, sched)

    # Stage-1 invariants: progressive resolution on wide, native 1x on uw, SH 0->3, normal ramp, gate, refinement.
    s1_plans: list[StepPlan] = plans[: sched.opt_steps]
    assert all(not p.in_stage2 and not p.do_spawn for p in s1_plans)
    assert all(p.factor == 1 and p.batch_n == cfg.batch_size for p in s1_plans if p.tag == "uw")
    wide_s1: list[StepPlan] = [p for p in s1_plans if p.tag == "wide"]
    assert all(p.factor == 4 for p in wide_s1 if p.step < sched.wide2_start)
    assert all(p.factor == 2 for p in wide_s1 if sched.wide2_start <= p.step < sched.wide1_start)
    assert all(p.factor == 1 and p.batch_n == cfg.batch_wide1 for p in wide_s1 if p.step >= sched.wide1_start)
    assert plans[0].active_sh == 0 and plans[sched.opt_steps - 1].active_sh == 3
    assert all(not p.do_normals and p.normal_ramp == 0.0 and p.cons_weight == 0.0 for p in s1_plans[: sched.normal_start])
    assert all(p.do_normals and p.normal_ramp > 0.0 for p in s1_plans[sched.normal_start :])
    assert all(not p.do_gate for p in s1_plans[: sched.gate_start])
    assert all(p.do_gate for p in s1_plans[sched.gate_start :])
    assert any(p.do_refine for p in s1_plans)
    assert all(not p.do_absgrad for p in s1_plans[sched.refine_stop + 1 :])

    if cfg.stage2 is None:
        assert sched.total_steps == sched.opt_steps
        return

    # Stage-2 invariants: factor 1, SH 3, lock boundary restores balanced geometry & lock RGB weights, spawns stop in time.
    s2: Stage2Config = cfg.stage2
    s2_plans: list[StepPlan] = plans[sched.opt_steps :]
    assert len(s2_plans) == s2.steps
    assert all(p.in_stage2 and p.factor == 1 and p.active_sh == 3 and p.do_normals and p.do_gate and not p.do_absgrad for p in s2_plans)

    pre_lock: list[StepPlan] = s2_plans[: sched.stage2_lock_step]
    post_lock: list[StepPlan] = s2_plans[sched.stage2_lock_step :]
    assert len(pre_lock) > 0 and len(post_lock) > 0

    wide_pre: StepPlan = next(p for p in pre_lock if p.tag == "wide")
    uw_pre: StepPlan = next(p for p in pre_lock if p.tag == "uw")
    wide_post: StepPlan = next(p for p in post_lock if p.tag == "wide")
    uw_post: StepPlan = next(p for p in post_lock if p.tag == "uw")

    assert wide_pre.batch_n == s2.wide_batch
    assert math.isclose(wide_pre.rgb_mult, s2.wide_rgb_mult)
    assert math.isclose(wide_pre.depth_mult, cfg.wide_depth_mult * s2.wide_geom_mult)
    assert math.isclose(uw_pre.rgb_mult, s2.uw_rgb_mult)
    assert math.isclose(uw_pre.depth_mult, cfg.uw_depth_mult * s2.uw_geom_mult)

    assert math.isclose(wide_post.rgb_mult, s2.lock_wide_rgb_mult)
    assert math.isclose(wide_post.depth_mult, cfg.wide_depth_mult)
    assert math.isclose(uw_post.rgb_mult, s2.lock_uw_rgb_mult)
    assert math.isclose(uw_post.depth_mult, cfg.uw_depth_mult)
    assert math.isclose(wide_post.cons_weight, s2.cons_weight_ratio * cfg.wide_normal_mult)

    spawn_steps: list[int] = [p.step for p in s2_plans if p.do_spawn]
    assert len(spawn_steps) > 0
    assert all(step <= sched.spawn_stop_step for step in spawn_steps)
    assert all(not p.do_spawn for p in post_lock)


def test_quat_from_z_axis_aligns_local_z_to_unit_normal() -> None:
    """Quaternion local +Z axis matches arbitrary target normals including the antipodal -Z pole."""
    normals_k3: torch.Tensor = F.normalize(
        torch.tensor(
            [
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
                [1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.3, -0.7, 0.6],
            ],
            dtype=torch.float32,
        ),
        dim=-1,
    )
    quats_k4: torch.Tensor = quat_from_z_axis(normals_k3)
    w, x, y, z = quats_k4[:, 0], quats_k4[:, 1], quats_k4[:, 2], quats_k4[:, 3]
    z_col_k3: torch.Tensor = torch.stack(
        (2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)),
        dim=-1,
    )
    torch.testing.assert_close(z_col_k3, normals_k3, atol=1e-5, rtol=1e-5)


def test_spawn_surface_surfels_places_tangent_disks_on_plane_and_resizes_state() -> None:
    """RGB-error surfel spawning places thin disks on the PGSR surface and pads all per-Gaussian state tensors."""
    n_init: int = 8
    splats = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(torch.zeros((n_init, 3))),
            "scales": torch.nn.Parameter(torch.full((n_init, 3), -4.0)),
            "quats": torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n_init)),
            "opacities": torch.nn.Parameter(torch.zeros((n_init,))),
            "sh0": torch.nn.Parameter(torch.zeros((n_init, 1, 3))),
            "shN": torch.nn.Parameter(torch.zeros((n_init, 15, 3))),
        }
    )
    optimizers: dict[str, SelectiveAdam] = {
        name: SelectiveAdam([{"params": [param], "lr": 1e-3, "name": name}], eps=1e-15, betas=(0.9, 0.999))
        for name, param in splats.items()
    }
    strategy_state: dict[str, object] = {
        "grad2d": torch.zeros(n_init),
        "count": torch.zeros(n_init),
        "radii": torch.zeros(n_init),
        "custom_per_gs": torch.zeros((n_init, 2)),
        "scene_scale": 1.0,
    }
    height, width = 16, 16
    plane_bhw4: torch.Tensor = torch.zeros((1, height, width, 4))
    plane_bhw4[..., 2] = 1.0
    plane_bhw4[..., 3] = 2.0
    alpha_bhw1: torch.Tensor = torch.ones((1, height, width, 1))
    target_rgb_bhw3: torch.Tensor = torch.full((1, height, width, 3), 0.8)
    pred_rgb_bhw3: torch.Tensor = torch.full((1, height, width, 3), 0.2)
    ray_intrinsics_b4: torch.Tensor = torch.tensor([[1.0 / 100.0, 1.0 / 100.0, 8.0, 8.0]], dtype=torch.float32)

    added: int = spawn_surface_surfels_from_rgb_error(
        splats,
        optimizers,
        strategy_state,
        plane_bhw4=plane_bhw4,
        alpha_bhw1=alpha_bhw1,
        target_rgb_bhw3=target_rgb_bhw3,
        pred_rgb_bhw3=pred_rgb_bhw3,
        ray_intrinsics_b4=ray_intrinsics_b4,
        cam_c_b3=torch.zeros((1, 3)),
        cam_r_b33=torch.eye(3).unsqueeze(0),
        k_spawn=12,
    )
    assert added == 12
    assert len(splats["means"]) == n_init + 12
    assert splats["opacities"].shape == (n_init + 12,)
    assert torch.allclose(splats["means"].detach()[n_init:, 2], torch.full((12,), 2.0), atol=1e-4)
    scales_new: torch.Tensor = torch.exp(splats["scales"].detach()[n_init:])
    assert bool((scales_new[:, 2] < scales_new[:, 0]).all().item())
    assert strategy_state["grad2d"].shape == (n_init + 12,)  # type: ignore[union-attr]
    assert strategy_state["custom_per_gs"].shape == (n_init + 12, 2)  # type: ignore[union-attr]
    assert strategy_state["scene_scale"] == 1.0
    for param_name, opt in optimizers.items():
        assert opt.param_groups[0]["params"][0] is splats[param_name]


# ---------------------------------------------------------------------------
# Pure-PyTorch mathematical references (test-only) for Triton kernel parity
# ---------------------------------------------------------------------------
def _ref_plane_features(
    means_n3: torch.Tensor,
    log_scales_n3: torch.Tensor,
    quats_wxyz_n4: torch.Tensor,
    viewmat_44: torch.Tensor,
) -> torch.Tensor:
    q = F.normalize(quats_wxyz_n4, dim=-1)
    w, x, y, z = q.unbind(dim=-1)
    rot_n33 = torch.stack(
        (
            torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), dim=-1),
            torch.stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), dim=-1),
            torch.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), dim=-1),
        ),
        dim=-2,
    )
    min_axis = torch.argmin(log_scales_n3, dim=-1)
    idx = min_axis[:, None, None].expand(-1, 3, 1)
    n_world = torch.gather(rot_n33, dim=2, index=idx).squeeze(-1)
    cam_center = torch.linalg.inv(viewmat_44)[:3, 3]
    diff = means_n3 - cam_center[None, :]
    sign = torch.where((n_world * diff).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
    n_world = sign * n_world
    n_cam = n_world @ viewmat_44[:3, :3].T
    offset = (n_world * diff).sum(dim=-1, keepdim=True).clamp_min(0.0)
    return torch.cat((n_cam, offset), dim=-1)


def _ref_geom_loss(
    plane_bhw4: torch.Tensor,
    alpha_bhw1: torch.Tensor,
    ray_intrinsics_b4: torch.Tensor,
    tdep_bhw1: torch.Tensor,
    tnrm_bhw3: torch.Tensor | None,
    *,
    do_gate: bool,
    depth_weight: float,
    prior_weight: float,
    cons_weight: float,
) -> torch.Tensor:
    _batch_n, height, width, _ = plane_bhw4.shape
    device = plane_bhw4.device
    inv_fx_b = ray_intrinsics_b4[:, 0]
    inv_fy_b = ray_intrinsics_b4[:, 1]
    cx_b = ray_intrinsics_b4[:, 2]
    cy_b = ray_intrinsics_b4[:, 3]
    px_w = torch.arange(width, dtype=torch.float32, device=device) + 0.5
    py_h = torch.arange(height, dtype=torch.float32, device=device) + 0.5
    rx_b1w = ((px_w[None, :] - cx_b[:, None]) * inv_fx_b[:, None]).unsqueeze(1)
    ry_bh1 = ((py_h[None, :] - cy_b[:, None]) * inv_fy_b[:, None]).unsqueeze(2)

    sdepth_bhw, valid_bhw = plane_depth_from_rays(
        plane_bhw4, rx_b1w, ry_bh1, alpha_bhw1, min_alpha=0.01, min_depth=0.01, max_depth=1e4
    )
    sdepth = sdepth_bhw.unsqueeze(-1)
    valid = valid_bhw.unsqueeze(-1)

    vd = tdep_bhw1 > 0.0
    depth_loss = (sdepth - tdep_bhw1).abs()[vd].sum() / vd.sum().clamp_min(1)
    if tnrm_bhw3 is None:
        return depth_weight * depth_loss

    n_raw = plane_bhw4[..., :3]
    dnorm = F.normalize(n_raw, dim=-1, eps=1e-12)
    tnorm = tnrm_bhw3.norm(dim=-1, keepdim=True)
    u_t = tnrm_bhw3 / tnorm.clamp_min(1e-6)
    cos_p = (dnorm * u_t).sum(dim=-1, keepdim=True)
    pv = (tnorm > 0.5) & valid
    if do_gate:
        pv = pv & (cos_p >= math.cos(math.radians(30.0)))
    prior_loss = (1.0 - cos_p.clamp(-1.0, 1.0))[pv].sum() / pv.sum().clamp_min(1)

    rays_bhw3 = torch.stack(
        (rx_b1w.expand_as(sdepth_bhw), ry_bh1.expand_as(sdepth_bhw), torch.ones_like(sdepth_bhw)),
        dim=-1,
    )
    pts = (rays_bhw3 * sdepth).permute(0, 3, 1, 2)
    sx = torch.tensor([[[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]], device=device).repeat(3, 1, 1, 1)
    sy = sx.transpose(-1, -2)
    padded = F.pad(pts, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(padded, sx, groups=3)
    gy = F.conv2d(padded, sy, groups=3)
    sn = F.normalize(torch.cross(gx, gy, dim=1), dim=1, eps=1e-6).permute(0, 2, 3, 1)
    cos_c = (dnorm * sn).sum(dim=-1, keepdim=True)
    cons_loss = (1.0 - cos_c.clamp(-1.0, 1.0))[valid].sum() / valid.sum().clamp_min(1)
    return depth_weight * depth_loss + prior_weight * prior_loss + cons_weight * cons_loss


@pytest.mark.integration
def test_triton_plane_features_forward_and_backward_parity() -> None:
    """Batched Triton plane features match PyTorch reference forward and backward within 2e-5."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton kernel parity test")
    device: torch.device = torch.device("cuda")
    torch.manual_seed(0)
    batch_size: int = 4
    count: int = 2048
    means: torch.Tensor = torch.randn((count, 3), device=device, dtype=torch.float32) * 3.0
    scales: torch.Tensor = torch.randn((count, 3), device=device, dtype=torch.float32) - 3.0
    quats: torch.Tensor = torch.randn((count, 4), device=device, dtype=torch.float32)
    rots_b33: torch.Tensor = torch.linalg.qr(torch.randn((batch_size, 3, 3), device=device))[0]
    dets_b: torch.Tensor = torch.linalg.det(rots_b33)
    rots_b33 = rots_b33 * dets_b[:, None, None].sign()
    trans_b3: torch.Tensor = torch.randn((batch_size, 3), device=device)
    viewmats_b44: torch.Tensor = torch.eye(4, device=device).unsqueeze(0).repeat(batch_size, 1, 1)
    viewmats_b44[:, :3, :3] = rots_b33
    viewmats_b44[:, :3, 3] = trans_b3
    cam_centers_b3: torch.Tensor = torch.linalg.inv(viewmats_b44)[:, :3, 3].contiguous()
    grad_out: torch.Tensor = torch.randn((batch_size, count, 4), device=device)

    m_ref: torch.Tensor = means.clone().requires_grad_(True)
    q_ref: torch.Tensor = quats.clone().requires_grad_(True)
    ref_out: torch.Tensor = torch.stack(
        [_ref_plane_features(m_ref, scales, q_ref, viewmats_b44[b]) for b in range(batch_size)], dim=0
    )
    (ref_out * grad_out).sum().backward()

    m_tri: torch.Tensor = means.clone().requires_grad_(True)
    q_tri: torch.Tensor = quats.clone().requires_grad_(True)
    tri_out: torch.Tensor = batched_plane_features(m_tri, scales, q_tri, cam_centers_b3, rots_b33)
    (tri_out * grad_out).sum().backward()

    torch.testing.assert_close(tri_out, ref_out, atol=2e-5, rtol=2e-5)
    assert m_tri.grad is not None and m_ref.grad is not None
    assert q_tri.grad is not None and q_ref.grad is not None
    torch.testing.assert_close(m_tri.grad, m_ref.grad, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(q_tri.grad, q_ref.grad, atol=2e-5, rtol=2e-5)


@pytest.mark.integration
@pytest.mark.parametrize("batch_size", (1, 4))
@pytest.mark.parametrize("do_normals", (False, True))
@pytest.mark.parametrize("do_gate", (False, True))
def test_triton_geom_loss_forward_and_backward_parity(batch_size: int, do_normals: bool, do_gate: bool) -> None:
    """Fused Triton PGSR geometry loss matches PyTorch reference across B in {1, 4}, depth-only, and gated normals."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton geometry parity test")
    device: torch.device = torch.device("cuda")
    torch.manual_seed(2 + batch_size)
    height, width = 48, 64
    plane_base: torch.Tensor = torch.zeros((batch_size, height, width, 4), device=device, dtype=torch.float32)
    plane_base[..., 0] = 0.1 * torch.randn((batch_size, height, width), device=device)
    plane_base[..., 1] = 0.1 * torch.randn((batch_size, height, width), device=device)
    plane_base[..., 2] = 0.9 + 0.1 * torch.rand((batch_size, height, width), device=device)
    plane_base[..., 3] = 2.0 + 0.5 * torch.rand((batch_size, height, width), device=device)
    alpha: torch.Tensor = torch.full((batch_size, height, width, 1), 0.95, device=device, dtype=torch.float32)
    tdep: torch.Tensor = 2.0 + 0.4 * torch.rand((batch_size, height, width, 1), device=device, dtype=torch.float32)
    tnrm: torch.Tensor | None = (
        F.normalize(
            torch.cat(
                (
                    0.2 * torch.randn((batch_size, height, width, 2), device=device),
                    torch.full((batch_size, height, width, 1), 0.95, device=device),
                ),
                dim=-1,
            ),
            dim=-1,
        )
        if do_normals
        else None
    )
    ray_intrinsics_b4: torch.Tensor = torch.tensor(
        [[1.0 / (110.0 + 5.0 * b), 1.0 / (115.0 + 3.0 * b), 32.0 + b, 24.0 - b] for b in range(batch_size)],
        dtype=torch.float32,
        device=device,
    )

    p_ref: torch.Tensor = plane_base.clone().requires_grad_(True)
    ref_loss: torch.Tensor = _ref_geom_loss(
        p_ref,
        alpha,
        ray_intrinsics_b4,
        tdep,
        tnrm,
        do_gate=do_gate,
        depth_weight=1.5,
        prior_weight=0.25,
        cons_weight=0.125,
    )
    ref_loss.backward()

    p_tri: torch.Tensor = plane_base.clone().requires_grad_(True)
    tri_loss: torch.Tensor = triton_geom_loss(
        p_tri,
        alpha,
        ray_intrinsics_b4,
        tdep,
        tnrm,
        do_gate=do_gate,
        depth_weight=1.5,
        prior_weight=0.25,
        cons_weight=0.125,
    )
    tri_loss.backward()

    torch.testing.assert_close(tri_loss, ref_loss, atol=1e-4, rtol=1e-4)
    assert p_tri.grad is not None and p_ref.grad is not None
    torch.testing.assert_close(p_tri.grad, p_ref.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.integration
def test_triton_geom_loss_rejects_normal_shape_mismatch() -> None:
    """Geometry op enforces pre-aligned normal resolution instead of silently resizing per step."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton geometry validation test")
    device: torch.device = torch.device("cuda")
    plane: torch.Tensor = torch.ones((1, 32, 32, 4), device=device)
    alpha: torch.Tensor = torch.ones((1, 32, 32, 1), device=device)
    intr: torch.Tensor = torch.tensor([[0.01, 0.01, 16.0, 16.0]], device=device)
    tdep: torch.Tensor = torch.ones((1, 32, 32, 1), device=device)
    wrong_tnrm: torch.Tensor = torch.ones((1, 16, 16, 3), device=device)
    with pytest.raises(ValueError, match="must match plane shape"):
        triton_geom_loss(plane, alpha, intr, tdep, wrong_tnrm, do_gate=False, depth_weight=1.0, prior_weight=0.1, cons_weight=0.1)


def _synthetic_plane_fixture(tmp_path: Path, device: torch.device) -> tuple[GpuTrainingCache, Path]:
    """Build a deterministic synthetic fronto-parallel plane scene with wide + uw cameras."""
    height, width = 48, 64
    ys, xs = np.meshgrid(np.linspace(-0.8, 0.8, 10), np.linspace(-0.8, 0.8, 10), indexing="ij")
    pts: np.ndarray = np.stack((xs.ravel(), ys.ravel(), np.full(100, 2.0)), axis=-1).astype(np.float32)
    bundle_dir: Path = tmp_path / "bundle"
    bundle_dir.mkdir(exist_ok=True)
    seed_lines: list[str] = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(pts)}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "end_header",
    ]
    for x, y, z in pts:
        seed_lines.append(f"{x:.4f} {y:.4f} {z:.4f} 80 90 100")
    (bundle_dir / "seed.ply").write_text("\n".join(seed_lines) + "\n", encoding="ascii")

    k_33: torch.Tensor = torch.tensor([[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    cameras: list[TrainingCamera] = []
    for idx in range(4):
        vm: torch.Tensor = torch.eye(4, dtype=torch.float32)
        vm[0, 3] = -0.05 * (idx - 1.5)
        cameras.append(
            TrainingCamera(
                stem=f"wide_{idx:06d}",
                camera="wide",
                timestamp_ns=idx * 100_000_000,
                width=width,
                height=height,
                viewmat_44=vm,
                K_33=k_33,
                cache_index=idx,
                holdout=False,
            )
        )
    for idx in range(4):
        vm = torch.eye(4, dtype=torch.float32)
        vm[1, 3] = -0.05 * (idx - 1.5)
        cameras.append(
            TrainingCamera(
                stem=f"uw_{idx:06d}",
                camera="uw",
                timestamp_ns=idx * 100_000_000,
                width=width,
                height=height,
                viewmat_44=vm,
                K_33=k_33,
                cache_index=idx,
                holdout=False,
            )
        )

    # Distinct target color (210, 160, 110) vs seed (80, 90, 100) ensures clear photometric gradient & spawn signal.
    target_color: torch.Tensor = torch.tensor([210, 160, 110], dtype=torch.uint8, device=device).view(1, 1, 1, 3)
    normal_z: torch.Tensor = torch.tensor([128, 128, 255], dtype=torch.uint8, device=device).view(1, 1, 1, 3)
    cache = GpuTrainingCache(
        wide_rgb_nhw3=target_color.expand(4, height, width, 3).contiguous(),
        wide_depth_nhw=torch.full((4, height, width), 2000, dtype=torch.uint16, device=device),
        wide_normal_nhw3=normal_z.expand(4, height, width, 3).contiguous(),
        uw_rgb_nhw3=target_color.expand(4, height, width, 3).contiguous(),
        uw_depth_nhw=torch.full((4, height, width), 2000, dtype=torch.uint16, device=device),
        uw_normal_nhw3=normal_z.expand(4, height, width, 3).contiguous(),
        cameras=tuple(cameras),
        train_indices=torch.arange(8, dtype=torch.int64),
        holdout_indices=(),
        holdout_sha256="smoke",
        scene_scale=1.0,
    )
    return cache, bundle_dir


def _fixed_wide_psnr(splats: torch.nn.ParameterDict, cache: GpuTrainingCache) -> float:
    """Evaluate average PSNR across the 4 synthetic wide views under a fixed black background."""
    bg: torch.Tensor = torch.zeros(3, dtype=torch.float32, device=splats["means"].device)
    preds: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    with torch.inference_mode():
        for cam in cache.cameras[:4]:
            out: RenderOutput = render_splats(splats, cam, sh_degree=3, background_3=bg)
            preds.append(out.rgb_hw3)
            targets.append(cache.wide_rgb_nhw3[cam.cache_index].float() / 255.0)
    return float(per_frame_average_psnr(torch.stack(preds), torch.stack(targets)).item())


@pytest.mark.integration
def test_train_stage1_end_to_end_improves_fixed_view_psnr_and_exports_ply(tmp_path: Path) -> None:
    """Single fixed-seed Stage-1 run strictly improves fixed-view PSNR over the seed and writes a valid PLY."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for end-to-end Stage-1 smoke test")
    device: torch.device = torch.device("cuda")
    cache, bundle_dir = _synthetic_plane_fixture(tmp_path, device)

    # Measure initial PSNR on a 1-step run vs 32-step run on the exact same fixed view set.
    one_step_res = train(
        cache,
        bundle_dir=bundle_dir,
        run_dir=tmp_path / "run_1",
        config=TrainConfig(opt_steps=1, batch_size=2, batch_wide1=2, cap_points=256, refine_every=16),
        seed=42,
    )
    psnr_before: float = _fixed_wide_psnr(one_step_res.splats, cache)

    run_dir: Path = tmp_path / "run_stage1"
    result = train(
        cache,
        bundle_dir=bundle_dir,
        run_dir=run_dir,
        config=TrainConfig(opt_steps=32, batch_size=2, batch_wide1=2, cap_points=256, refine_every=16),
        seed=42,
    )
    psnr_after: float = _fixed_wide_psnr(result.splats, cache)

    assert result.exported_gaussian_count > 0
    assert math.isfinite(result.final_losses["total_loss"])
    assert psnr_after > psnr_before + 1.0
    ply_path: Path = run_dir / "splat.ply"
    assert ply_path.is_file() and ply_path.stat().st_size > 0
    exported_ply: PlyData = PlyData.read(str(ply_path))
    assert len(exported_ply["vertex"]) == result.exported_gaussian_count


@pytest.mark.integration
def test_train_stage2_end_to_end_spawns_surfels_and_keeps_state_aligned(tmp_path: Path) -> None:
    """End-to-end Stage-2 run enters lock phase, spawns surface surfels, logs spawn events, and exports valid PLY."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for end-to-end Stage-2 smoke test")
    device: torch.device = torch.device("cuda")
    cache, bundle_dir = _synthetic_plane_fixture(tmp_path, device)

    cfg = TrainConfig(
        opt_steps=16,
        batch_size=2,
        batch_wide1=2,
        cap_points=120,
        refine_every=8,
        stage2=Stage2Config(
            steps=12,
            cap_points=220,
            wide_batch=1,
            spawn_per_event=16,
            spawn_every=4,
            spawn_stop_frac=0.75,
            spawn_min_err=0.01,
        ),
    )
    run_dir: Path = tmp_path / "run_stage2"
    result = train(cache, bundle_dir=bundle_dir, run_dir=run_dir, config=cfg, seed=42)

    spawn_events = [ev for ev in result.strategy_trajectory if ev.kind == "spawn"]
    assert len(spawn_events) >= 1
    assert spawn_events[0].gaussian_count_after > spawn_events[0].gaussian_count_before
    # Spawns must not pollute Stage-1 refinement_steps.
    assert all(ev.step not in result.refinement_steps for ev in spawn_events)
    assert result.gaussian_count == spawn_events[-1].gaussian_count_after
    assert result.gaussian_count > spawn_events[0].gaussian_count_before
    assert result.exported_gaussian_count > 0
    for name, param in result.splats.items():
        assert param.shape[0] == result.gaussian_count, f"{name} shape mismatch"
    ply_path: Path = run_dir / "splat.ply"
    assert ply_path.is_file() and len(PlyData.read(str(ply_path))["vertex"]) == result.exported_gaussian_count
