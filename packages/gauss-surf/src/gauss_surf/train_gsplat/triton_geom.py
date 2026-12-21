"""Fused Triton forward/backward kernels for PGSR plane-depth, MoGe normal prior, and Sobel depth-normal losses.

The plane-depth ray intersection matches :func:`gauss_surf.train_gsplat.core.plane_depth_from_rays`
with ``min_alpha=0.01``, ``min_depth=0.01``, ``max_depth=1e4``.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
from jaxtyping import Float32

from gauss_surf.train_gsplat.triton_launch import launch_triton

_BW: int = 128


@triton.jit
def _load_ray_intrinsics(intr_ptr, b):
    base = b * 4
    return (
        tl.load(intr_ptr + base + 0),
        tl.load(intr_ptr + base + 1),
        tl.load(intr_ptr + base + 2),
        tl.load(intr_ptr + base + 3),
    )


@triton.jit
def _plane_depth_fwd_kernel(
    plane_ptr,
    alpha_ptr,
    tdep_ptr,
    intr_ptr,
    sdepth_ptr,
    valid_ptr,
    stats_ptr,
    H,
    W,
    BW: tl.constexpr,
):
    b = tl.program_id(0)
    y = tl.program_id(1)
    bx = tl.program_id(2)
    xs = bx * BW + tl.arange(0, BW)
    m = xs < W

    inv_fx, inv_fy, cx, cy = _load_ray_intrinsics(intr_ptr, b)
    rx = (xs.to(tl.float32) + 0.5 - cx) * inv_fx
    ry = (y + 0.5 - cy) * inv_fy

    pix = (b * H + y) * W + xs
    p4 = pix * 4
    nx = tl.load(plane_ptr + p4 + 0, mask=m, other=0.0)
    ny = tl.load(plane_ptr + p4 + 1, mask=m, other=0.0)
    nz = tl.load(plane_ptr + p4 + 2, mask=m, other=0.0)
    off = tl.load(plane_ptr + p4 + 3, mask=m, other=0.0)
    alpha = tl.load(alpha_ptr + pix, mask=m, other=0.0)
    tdep = tl.load(tdep_ptr + pix, mask=m, other=0.0)

    denom = nx * rx + ny * ry + nz
    ok = tl.abs(denom) >= 1e-4
    safe_denom = tl.where(ok, denom, 1.0)
    depth = off / safe_denom
    nlen2 = nx * nx + ny * ny + nz * nz
    valid = (alpha >= 0.01) & ok & (nlen2 >= 1e-8) & (depth >= 0.01) & (depth <= 1e4)
    sdepth = tl.where(valid, depth, 0.0)

    tl.store(sdepth_ptr + pix, sdepth, mask=m)
    tl.store(valid_ptr + pix, valid.to(tl.uint8), mask=m)

    vd = (tdep > 0.0) & m
    derr = tl.where(vd, tl.abs(sdepth - tdep), 0.0)
    tl.atomic_add(stats_ptr + 0, tl.sum(derr, axis=0))
    tl.atomic_add(stats_ptr + 1, tl.sum(vd.to(tl.float32), axis=0))


@triton.jit
def _normal_losses_fwd_kernel(
    plane_ptr,
    sdepth_ptr,
    valid_ptr,
    tnrm_ptr,
    intr_ptr,
    g_n_ptr,
    g_gx_ptr,
    g_gy_ptr,
    stats_ptr,
    H,
    W,
    do_gate: tl.constexpr,
    BW: tl.constexpr,
):
    b = tl.program_id(0)
    y = tl.program_id(1)
    bx = tl.program_id(2)
    xs = bx * BW + tl.arange(0, BW)
    m = xs < W

    inv_fx, inv_fy, cx, cy = _load_ray_intrinsics(intr_ptr, b)

    base_b = b * H * W
    pix = base_b + y * W + xs
    v = (tl.load(valid_ptr + pix, mask=m, other=0) != 0) & m

    p4 = pix * 4
    nx = tl.load(plane_ptr + p4 + 0, mask=m, other=0.0)
    ny = tl.load(plane_ptr + p4 + 1, mask=m, other=0.0)
    nz = tl.load(plane_ptr + p4 + 2, mask=m, other=0.0)
    inv_nl = 1.0 / tl.maximum(tl.sqrt(nx * nx + ny * ny + nz * nz), 1e-12)
    dnx = nx * inv_nl
    dny = ny * inv_nl
    dnz = nz * inv_nl

    p3 = pix * 3
    tx = tl.load(tnrm_ptr + p3 + 0, mask=m, other=0.0)
    ty = tl.load(tnrm_ptr + p3 + 1, mask=m, other=0.0)
    tz = tl.load(tnrm_ptr + p3 + 2, mask=m, other=0.0)
    tnorm = tl.sqrt(tx * tx + ty * ty + tz * tz)
    inv_tn = 1.0 / tl.maximum(tnorm, 1e-6)
    ux = tx * inv_tn
    uy = ty * inv_tn
    uz = tz * inv_tn
    cos_p = dnx * ux + dny * uy + dnz * uz
    pv = (tnorm > 0.5) & v
    if do_gate:
        pv = pv & (cos_p >= 0.8660254037844386)
    cos_p_clamped = tl.minimum(tl.maximum(cos_p, -1.0), 1.0)
    ploss_val = tl.where(pv, 1.0 - cos_p_clamped, 0.0)
    tl.atomic_add(stats_ptr + 2, tl.sum(ploss_val, axis=0))
    tl.atomic_add(stats_ptr + 3, tl.sum(pv.to(tl.float32), axis=0))

    ym = tl.maximum(y - 1, 0)
    yp = tl.minimum(y + 1, H - 1)
    xm = tl.maximum(xs - 1, 0)
    xp = tl.minimum(xs + 1, W - 1)
    xc = tl.minimum(xs, W - 1)

    rxm = (xm.to(tl.float32) + 0.5 - cx) * inv_fx
    rxc = (xc.to(tl.float32) + 0.5 - cx) * inv_fx
    rxp = (xp.to(tl.float32) + 0.5 - cx) * inv_fx
    rym = (ym + 0.5 - cy) * inv_fy
    ryc = (y + 0.5 - cy) * inv_fy
    ryp = (yp + 0.5 - cy) * inv_fy

    d_mm = tl.load(sdepth_ptr + base_b + ym * W + xm, mask=m, other=0.0)
    d_mc = tl.load(sdepth_ptr + base_b + ym * W + xc, mask=m, other=0.0)
    d_mp = tl.load(sdepth_ptr + base_b + ym * W + xp, mask=m, other=0.0)
    d_cm = tl.load(sdepth_ptr + base_b + y * W + xm, mask=m, other=0.0)
    d_cp = tl.load(sdepth_ptr + base_b + y * W + xp, mask=m, other=0.0)
    d_pm = tl.load(sdepth_ptr + base_b + yp * W + xm, mask=m, other=0.0)
    d_pc = tl.load(sdepth_ptr + base_b + yp * W + xc, mask=m, other=0.0)
    d_pp = tl.load(sdepth_ptr + base_b + yp * W + xp, mask=m, other=0.0)

    gxx = (-d_mm * rxm + d_mp * rxp) + 2.0 * (-d_cm * rxm + d_cp * rxp) + (-d_pm * rxm + d_pp * rxp)
    gxy = (-d_mm * rym + d_mp * rym) + 2.0 * (-d_cm * ryc + d_cp * ryc) + (-d_pm * ryp + d_pp * ryp)
    gxz = (-d_mm + d_mp) + 2.0 * (-d_cm + d_cp) + (-d_pm + d_pp)

    gyx = (-d_mm * rxm - 2.0 * d_mc * rxc - d_mp * rxp) + (d_pm * rxm + 2.0 * d_pc * rxc + d_pp * rxp)
    gyy = (-d_mm - 2.0 * d_mc - d_mp) * rym + (d_pm + 2.0 * d_pc + d_pp) * ryp
    gyz = (-d_mm - 2.0 * d_mc - d_mp) + (d_pm + 2.0 * d_pc + d_pp)

    crx = gxy * gyz - gxz * gyy
    cry = gxz * gyx - gxx * gyz
    crz = gxx * gyy - gxy * gyx
    cnorm = tl.sqrt(crx * crx + cry * cry + crz * crz)
    inv_cn = 1.0 / tl.maximum(cnorm, 1e-6)
    snx = crx * inv_cn
    sny = cry * inv_cn
    snz = crz * inv_cn

    cos_c = dnx * snx + dny * sny + dnz * snz
    cos_c_clamped = tl.minimum(tl.maximum(cos_c, -1.0), 1.0)
    closs_val = tl.where(v, 1.0 - cos_c_clamped, 0.0)
    tl.atomic_add(stats_ptr + 4, tl.sum(closs_val, axis=0))
    tl.atomic_add(stats_ptr + 5, tl.sum(v.to(tl.float32), axis=0))

    c_act = v & (cos_c > -1.0) & (cos_c < 1.0)
    c_m = tl.where(c_act, -1.0, 0.0)
    dsx = c_m * dnx
    dsy = c_m * dny
    dsz = c_m * dnz
    proj = tl.where(cnorm > 1e-6, dsx * snx + dsy * sny + dsz * snz, 0.0)
    dcrx = (dsx - snx * proj) * inv_cn
    dcry = (dsy - sny * proj) * inv_cn
    dcrz = (dsz - snz * proj) * inv_cn

    dgxx = gyy * dcrz - gyz * dcry
    dgxy = gyz * dcrx - gyx * dcrz
    dgxz = gyx * dcry - gyy * dcrx

    dgyx = dcry * gxz - dcrz * gxy
    dgyy = dcrz * gxx - dcrx * gxz
    dgyz = dcrx * gxy - dcry * gxx

    tl.store(g_gx_ptr + p3 + 0, dgxx, mask=m)
    tl.store(g_gx_ptr + p3 + 1, dgxy, mask=m)
    tl.store(g_gx_ptr + p3 + 2, dgxz, mask=m)
    tl.store(g_gy_ptr + p3 + 0, dgyx, mask=m)
    tl.store(g_gy_ptr + p3 + 1, dgyy, mask=m)
    tl.store(g_gy_ptr + p3 + 2, dgyz, mask=m)

    p_act = pv & (cos_p > -1.0) & (cos_p < 1.0)
    p_m = tl.where(p_act, -1.0, 0.0)
    p6 = pix * 6
    tl.store(g_n_ptr + p6 + 0, p_m * ux, mask=m)
    tl.store(g_n_ptr + p6 + 1, p_m * uy, mask=m)
    tl.store(g_n_ptr + p6 + 2, p_m * uz, mask=m)
    tl.store(g_n_ptr + p6 + 3, c_m * snx, mask=m)
    tl.store(g_n_ptr + p6 + 4, c_m * sny, mask=m)
    tl.store(g_n_ptr + p6 + 5, c_m * snz, mask=m)


@triton.jit
def _geom_bwd_kernel(
    plane_ptr,
    sdepth_ptr,
    valid_ptr,
    tdep_ptr,
    g_n_ptr,
    g_gx_ptr,
    g_gy_ptr,
    stats_ptr,
    grad_out_ptr,
    intr_ptr,
    grad_plane_ptr,
    depth_weight,
    prior_weight,
    cons_weight,
    H,
    W,
    do_normals: tl.constexpr,
    BW: tl.constexpr,
):
    b = tl.program_id(0)
    y = tl.program_id(1)
    bx = tl.program_id(2)
    xs = bx * BW + tl.arange(0, BW)
    m = xs < W

    gout = tl.load(grad_out_ptr)
    vd_cnt = tl.maximum(tl.load(stats_ptr + 1), 1.0)
    w_d = gout * depth_weight / vd_cnt

    inv_fx, inv_fy, cx, cy = _load_ray_intrinsics(intr_ptr, b)
    rx = (xs.to(tl.float32) + 0.5 - cx) * inv_fx
    ry = (y + 0.5 - cy) * inv_fy

    base_b = b * H * W
    pix = base_b + y * W + xs
    v = (tl.load(valid_ptr + pix, mask=m, other=0) != 0) & m
    sdepth = tl.load(sdepth_ptr + pix, mask=m, other=0.0)
    tdep = tl.load(tdep_ptr + pix, mask=m, other=0.0)

    vd = (tdep > 0.0) & v
    diff = sdepth - tdep
    dsdepth = tl.where(vd, tl.where(diff > 0.0, w_d, tl.where(diff < 0.0, -w_d, 0.0)), 0.0)

    p4 = pix * 4
    nx = tl.load(plane_ptr + p4 + 0, mask=m, other=0.0)
    ny = tl.load(plane_ptr + p4 + 1, mask=m, other=0.0)
    nz = tl.load(plane_ptr + p4 + 2, mask=m, other=0.0)

    gnx = tl.zeros((BW,), tl.float32)
    gny = tl.zeros((BW,), tl.float32)
    gnz = tl.zeros((BW,), tl.float32)

    if do_normals:
        pv_cnt = tl.maximum(tl.load(stats_ptr + 3), 1.0)
        cv_cnt = tl.maximum(tl.load(stats_ptr + 5), 1.0)
        w_p = gout * prior_weight / pv_cnt
        w_c = gout * cons_weight / cv_cnt

        p6 = pix * 6
        gd_nx = w_p * tl.load(g_n_ptr + p6 + 0, mask=m, other=0.0) + w_c * tl.load(g_n_ptr + p6 + 3, mask=m, other=0.0)
        gd_ny = w_p * tl.load(g_n_ptr + p6 + 1, mask=m, other=0.0) + w_c * tl.load(g_n_ptr + p6 + 4, mask=m, other=0.0)
        gd_nz = w_p * tl.load(g_n_ptr + p6 + 2, mask=m, other=0.0) + w_c * tl.load(g_n_ptr + p6 + 5, mask=m, other=0.0)

        nl = tl.sqrt(nx * nx + ny * ny + nz * nz)
        inv_nl = 1.0 / tl.maximum(nl, 1e-12)
        dnx = nx * inv_nl
        dny = ny * inv_nl
        dnz = nz * inv_nl
        dot_dn = tl.where(nl > 1e-12, gd_nx * dnx + gd_ny * dny + gd_nz * dnz, 0.0)
        gnx += (gd_nx - dnx * dot_dn) * inv_nl
        gny += (gd_ny - dny * dot_dn) * inv_nl
        gnz += (gd_nz - dnz * dot_dn) * inv_nl

        dpx = tl.zeros((BW,), tl.float32)
        dpy = tl.zeros((BW,), tl.float32)
        dpz = tl.zeros((BW,), tl.float32)

        # Gather transpose of 3x3 replicate-padded Sobel without atomics.
        for dy in tl.static_range(-1, 2):
            oy = y + dy
            if (oy >= 0) & (oy < H):
                for dx in tl.static_range(-1, 2):
                    ox = xs + dx
                    om = m & (ox >= 0) & (ox < W)
                    op3 = (base_b + oy * W + tl.minimum(tl.maximum(ox, 0), W - 1)) * 3
                    gx0 = tl.load(g_gx_ptr + op3 + 0, mask=om, other=0.0)
                    gx1 = tl.load(g_gx_ptr + op3 + 1, mask=om, other=0.0)
                    gx2 = tl.load(g_gx_ptr + op3 + 2, mask=om, other=0.0)
                    gy0 = tl.load(g_gy_ptr + op3 + 0, mask=om, other=0.0)
                    gy1 = tl.load(g_gy_ptr + op3 + 1, mask=om, other=0.0)
                    gy2 = tl.load(g_gy_ptr + op3 + 2, mask=om, other=0.0)

                    kx = tl.where(dx == 1, -1.0, tl.where(dx == -1, 1.0, 0.0))
                    kxs = tl.where(dx == 0, 2.0, 1.0)
                    kx = tl.where((xs == 0) & (dx == 0), kx - 1.0, kx)
                    kxs = tl.where((xs == 0) & (dx == 0), kxs + 1.0, kxs)
                    kx = tl.where((xs == W - 1) & (dx == 0), kx + 1.0, kx)
                    kxs = tl.where((xs == W - 1) & (dx == 0), kxs + 1.0, kxs)

                    ky = -1.0 if dy == 1 else (1.0 if dy == -1 else 0.0)
                    kys = 2.0 if dy == 0 else 1.0
                    if (y == 0) & (dy == 0):
                        ky = ky - 1.0
                        kys = kys + 1.0
                    if (y == H - 1) & (dy == 0):
                        ky = ky + 1.0
                        kys = kys + 1.0

                    wx = kx * kys
                    wy = kxs * ky
                    dpx += wx * gx0 + wy * gy0
                    dpy += wx * gx1 + wy * gy1
                    dpz += wx * gx2 + wy * gy2

        dsdepth += tl.where(v, w_c * (dpx * rx + dpy * ry + dpz), 0.0)

    denom = nx * rx + ny * ry + nz
    inv_den = tl.where(v, 1.0 / tl.where(v, denom, 1.0), 0.0)
    goff = dsdepth * inv_den
    gden = -dsdepth * sdepth * inv_den
    gnx += gden * rx
    gny += gden * ry
    gnz += gden

    tl.store(grad_plane_ptr + p4 + 0, gnx, mask=m)
    tl.store(grad_plane_ptr + p4 + 1, gny, mask=m)
    tl.store(grad_plane_ptr + p4 + 2, gnz, mask=m)
    tl.store(grad_plane_ptr + p4 + 3, goff, mask=m)


class _TritonGeomLossFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        plane_bhw4: torch.Tensor,
        alpha_bhw1: torch.Tensor,
        ray_intrinsics_b4: torch.Tensor,
        tdep_bhw1: torch.Tensor,
        tnrm_bhw3: torch.Tensor | None,
        do_gate: bool,
        depth_weight: float,
        prior_weight: float,
        cons_weight: float,
    ) -> torch.Tensor:
        plane_c: torch.Tensor = plane_bhw4.contiguous()
        alpha_c: torch.Tensor = alpha_bhw1.contiguous()
        intr_c: torch.Tensor = ray_intrinsics_b4.contiguous()
        tdep_c: torch.Tensor = tdep_bhw1.contiguous()
        batch_size, height, width, _ = plane_c.shape
        device: torch.device = plane_c.device
        sdepth: torch.Tensor = torch.empty((batch_size, height, width), dtype=torch.float32, device=device)
        valid: torch.Tensor = torch.empty((batch_size, height, width), dtype=torch.uint8, device=device)
        stats: torch.Tensor = torch.zeros((6,), dtype=torch.float32, device=device)
        grid: tuple[int, int, int] = (batch_size, height, int(triton.cdiv(width, _BW)))

        launch_triton(
            _plane_depth_fwd_kernel,
            grid,
            plane_c,
            alpha_c,
            tdep_c,
            intr_c,
            sdepth,
            valid,
            stats,
            height,
            width,
            BW=_BW,
        )

        if tnrm_bhw3 is not None:
            if tnrm_bhw3.shape[:3] != (batch_size, height, width):
                raise ValueError(
                    f"target_normal_bhw3 shape {tuple(tnrm_bhw3.shape[:3])} must match plane shape {(batch_size, height, width)}"
                )
            tnrm_c: torch.Tensor = tnrm_bhw3.contiguous()
            g_n: torch.Tensor = torch.empty((batch_size, height, width, 6), dtype=torch.float32, device=device)
            g_gx: torch.Tensor = torch.empty((batch_size, height, width, 3), dtype=torch.float32, device=device)
            g_gy: torch.Tensor = torch.empty((batch_size, height, width, 3), dtype=torch.float32, device=device)
            launch_triton(
                _normal_losses_fwd_kernel,
                grid,
                plane_c,
                sdepth,
                valid,
                tnrm_c,
                intr_c,
                g_n,
                g_gx,
                g_gy,
                stats,
                height,
                width,
                do_gate=do_gate,
                BW=_BW,
            )
            loss: torch.Tensor = (
                depth_weight * (stats[0] / stats[1].clamp_min(1.0))
                + prior_weight * (stats[2] / stats[3].clamp_min(1.0))
                + cons_weight * (stats[4] / stats[5].clamp_min(1.0))
            )
        else:
            g_n = torch.empty((0,), dtype=torch.float32, device=device)
            g_gx = g_n
            g_gy = g_n
            loss = depth_weight * (stats[0] / stats[1].clamp_min(1.0))

        ctx.save_for_backward(plane_c, sdepth, valid, tdep_c, g_n, g_gx, g_gy, stats, intr_c)
        ctx.depth_weight = depth_weight
        ctx.prior_weight = prior_weight
        ctx.cons_weight = cons_weight
        ctx.do_normals = tnrm_bhw3 is not None
        return loss

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        grad_out: torch.Tensor = grad_outputs[0]
        plane_c, sdepth, valid, tdep_c, g_n, g_gx, g_gy, stats, intr_c = ctx.saved_tensors
        batch_size, height, width, _ = plane_c.shape
        grad_plane: torch.Tensor = torch.empty_like(plane_c)
        grid: tuple[int, int, int] = (batch_size, height, int(triton.cdiv(width, _BW)))
        launch_triton(
            _geom_bwd_kernel,
            grid,
            plane_c,
            sdepth,
            valid,
            tdep_c,
            g_n,
            g_gx,
            g_gy,
            stats,
            grad_out,
            intr_c,
            grad_plane,
            ctx.depth_weight,
            ctx.prior_weight,
            ctx.cons_weight,
            height,
            width,
            do_normals=ctx.do_normals,
            BW=_BW,
        )
        return grad_plane, None, None, None, None, None, None, None, None


def triton_geom_loss(
    plane_bhw4: Float32[torch.Tensor, "b h w 4"],
    alpha_bhw1: Float32[torch.Tensor, "b h w 1"],
    ray_intrinsics_b4: Float32[torch.Tensor, "b 4"],
    target_depth_bhw1: Float32[torch.Tensor, "b h w 1"],
    target_normal_bhw3: Float32[torch.Tensor, "b h w 3"] | None,
    *,
    do_gate: bool,
    depth_weight: float,
    prior_weight: float,
    cons_weight: float,
) -> Float32[torch.Tensor, ""]:
    """Compute fused PGSR plane-depth, MoGe/mesh normal-prior, and Sobel depth-normal consistency losses.

    ``ray_intrinsics_b4`` packs ``[1/fx, 1/fy, cx, cy]`` per batch view.
    """
    result: torch.Tensor = _TritonGeomLossFn.apply(
        plane_bhw4,
        alpha_bhw1,
        ray_intrinsics_b4,
        target_depth_bhw1,
        target_normal_bhw3,
        do_gate,
        depth_weight,
        prior_weight,
        cons_weight,
    )
    return result
