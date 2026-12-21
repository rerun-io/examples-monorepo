"""Fused Triton forward/backward kernels for batched Gaussian tangent-plane features."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
from jaxtyping import Float32

from gauss_surf.train_gsplat.triton_launch import launch_triton

_BLOCK: int = 256


@triton.jit
def _unit_quat(qw, qx, qy, qz):
    inv_qn = 1.0 / tl.maximum(tl.sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1e-12)
    return qw * inv_qn, qx * inv_qn, qy * inv_qn, qz * inv_qn, inv_qn


@triton.jit
def _min_axis_normal(w, x, y, z, is0, is1):
    nx = tl.where(is0, 1.0 - 2.0 * (y * y + z * z), tl.where(is1, 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)))
    ny = tl.where(is0, 2.0 * (x * y + w * z), tl.where(is1, 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)))
    nz = tl.where(is0, 2.0 * (x * z - w * y), tl.where(is1, 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)))
    return nx, ny, nz


@triton.jit
def _load_cam_pose(cam_c_ptr, cam_r_ptr, b):
    cx = tl.load(cam_c_ptr + b * 3 + 0)
    cy = tl.load(cam_c_ptr + b * 3 + 1)
    cz = tl.load(cam_c_ptr + b * 3 + 2)
    r00 = tl.load(cam_r_ptr + b * 9 + 0)
    r01 = tl.load(cam_r_ptr + b * 9 + 1)
    r02 = tl.load(cam_r_ptr + b * 9 + 2)
    r10 = tl.load(cam_r_ptr + b * 9 + 3)
    r11 = tl.load(cam_r_ptr + b * 9 + 4)
    r12 = tl.load(cam_r_ptr + b * 9 + 5)
    r20 = tl.load(cam_r_ptr + b * 9 + 6)
    r21 = tl.load(cam_r_ptr + b * 9 + 7)
    r22 = tl.load(cam_r_ptr + b * 9 + 8)
    return cx, cy, cz, r00, r01, r02, r10, r11, r12, r20, r21, r22


@triton.jit
def _plane_feat_batched_fwd(
    means_ptr,
    scales_ptr,
    quats_ptr,
    cam_c_ptr,
    cam_r_ptr,
    out_ptr,
    aux_ptr,
    N,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(1)
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    off3 = idx * 3
    off4 = idx * 4

    cx, cy, cz, r00, r01, r02, r10, r11, r12, r20, r21, r22 = _load_cam_pose(cam_c_ptr, cam_r_ptr, b)

    mx = tl.load(means_ptr + off3 + 0, mask=mask, other=0.0)
    my = tl.load(means_ptr + off3 + 1, mask=mask, other=0.0)
    mz = tl.load(means_ptr + off3 + 2, mask=mask, other=0.0)

    s0 = tl.load(scales_ptr + off3 + 0, mask=mask, other=0.0)
    s1 = tl.load(scales_ptr + off3 + 1, mask=mask, other=0.0)
    s2 = tl.load(scales_ptr + off3 + 2, mask=mask, other=0.0)

    qw = tl.load(quats_ptr + off4 + 0, mask=mask, other=1.0)
    qx = tl.load(quats_ptr + off4 + 1, mask=mask, other=0.0)
    qy = tl.load(quats_ptr + off4 + 2, mask=mask, other=0.0)
    qz = tl.load(quats_ptr + off4 + 3, mask=mask, other=0.0)
    w, x, y, z, _inv_qn = _unit_quat(qw, qx, qy, qz)

    is0 = (s0 <= s1) & (s0 <= s2)
    is1 = (~is0) & (s1 <= s2)
    axis = tl.where(is0, 0, tl.where(is1, 1, 2))
    nx, ny, nz = _min_axis_normal(w, x, y, z, is0, is1)

    dx = mx - cx
    dy = my - cy
    dz = mz - cz
    dot_v = nx * dx + ny * dy + nz * dz
    sign = tl.where(dot_v < 0.0, -1.0, 1.0)
    wnx = sign * nx
    wny = sign * ny
    wnz = sign * nz

    cnx = r00 * wnx + r01 * wny + r02 * wnz
    cny = r10 * wnx + r11 * wny + r12 * wnz
    cnz = r20 * wnx + r21 * wny + r22 * wnz
    off = tl.maximum(wnx * dx + wny * dy + wnz * dz, 0.0)

    boff4 = (b * N + idx) * 4
    tl.store(out_ptr + boff4 + 0, cnx, mask=mask)
    tl.store(out_ptr + boff4 + 1, cny, mask=mask)
    tl.store(out_ptr + boff4 + 2, cnz, mask=mask)
    tl.store(out_ptr + boff4 + 3, off, mask=mask)
    tl.store(aux_ptr + (b * N + idx), axis * 2 + tl.where(sign < 0.0, 1, 0), mask=mask)


@triton.jit
def _plane_feat_batched_bwd(
    means_ptr,
    quats_ptr,
    aux_ptr,
    grad_out_ptr,
    cam_c_ptr,
    cam_r_ptr,
    grad_m_ptr,
    grad_q_ptr,
    B: tl.constexpr,
    N,
    BLOCK: tl.constexpr,
):
    # Loop over B inside each splat program to accumulate gradients without global atomics.
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    off3 = idx * 3
    off4 = idx * 4

    mx = tl.load(means_ptr + off3 + 0, mask=mask, other=0.0)
    my = tl.load(means_ptr + off3 + 1, mask=mask, other=0.0)
    mz = tl.load(means_ptr + off3 + 2, mask=mask, other=0.0)
    qw = tl.load(quats_ptr + off4 + 0, mask=mask, other=1.0)
    qx = tl.load(quats_ptr + off4 + 1, mask=mask, other=0.0)
    qy = tl.load(quats_ptr + off4 + 2, mask=mask, other=0.0)
    qz = tl.load(quats_ptr + off4 + 3, mask=mask, other=0.0)
    w, x, y, z, inv_qn = _unit_quat(qw, qx, qy, qz)

    code0 = tl.load(aux_ptr + idx, mask=mask, other=0)
    axis = code0 // 2
    is0 = axis == 0
    is1 = axis == 1
    nx, ny, nz = _min_axis_normal(w, x, y, z, is0, is1)

    gmx = tl.zeros((BLOCK,), tl.float32)
    gmy = tl.zeros((BLOCK,), tl.float32)
    gmz = tl.zeros((BLOCK,), tl.float32)
    gnx = tl.zeros((BLOCK,), tl.float32)
    gny = tl.zeros((BLOCK,), tl.float32)
    gnz = tl.zeros((BLOCK,), tl.float32)

    for b in tl.static_range(0, B):
        boff4 = (b * N + idx) * 4
        gcx = tl.load(grad_out_ptr + boff4 + 0, mask=mask, other=0.0)
        gcy = tl.load(grad_out_ptr + boff4 + 1, mask=mask, other=0.0)
        gcz = tl.load(grad_out_ptr + boff4 + 2, mask=mask, other=0.0)
        gd = tl.load(grad_out_ptr + boff4 + 3, mask=mask, other=0.0)

        code = tl.load(aux_ptr + b * N + idx, mask=mask, other=0)
        sign = tl.where((code & 1) == 1, -1.0, 1.0)
        wnx = sign * nx
        wny = sign * ny
        wnz = sign * nz

        cx, cy, cz, r00, r01, r02, r10, r11, r12, r20, r21, r22 = _load_cam_pose(cam_c_ptr, cam_r_ptr, b)
        dx = mx - cx
        dy = my - cy
        dz = mz - cz
        active = (wnx * dx + wny * dy + wnz * dz) > 0.0
        gd_eff = tl.where(active, gd, 0.0)

        gwnx = r00 * gcx + r10 * gcy + r20 * gcz + gd_eff * dx
        gwny = r01 * gcx + r11 * gcy + r21 * gcz + gd_eff * dy
        gwnz = r02 * gcx + r12 * gcy + r22 * gcz + gd_eff * dz

        gmx += gd_eff * wnx
        gmy += gd_eff * wny
        gmz += gd_eff * wnz
        gnx += sign * gwnx
        gny += sign * gwny
        gnz += sign * gwnz

    gw = tl.where(is0, 2.0 * (z * gny - y * gnz), tl.where(is1, 2.0 * (-z * gnx + x * gnz), 2.0 * (y * gnx - x * gny)))
    gx = tl.where(is0, 2.0 * (y * gny + z * gnz), tl.where(is1, 2.0 * (y * gnx - 2.0 * x * gny + w * gnz), 2.0 * (z * gnx - w * gny - 2.0 * x * gnz)))
    gy = tl.where(is0, 2.0 * (-2.0 * y * gnx + x * gny - w * gnz), tl.where(is1, 2.0 * (x * gnx + z * gnz), 2.0 * (w * gnx + z * gny - 2.0 * y * gnz)))
    gz = tl.where(is0, 2.0 * (-2.0 * z * gnx + w * gny + x * gnz), tl.where(is1, 2.0 * (-w * gnx - 2.0 * z * gny + y * gnz), 2.0 * (x * gnx + y * gny)))

    dot_q = w * gw + x * gx + y * gy + z * gz
    tl.store(grad_m_ptr + off3 + 0, gmx, mask=mask)
    tl.store(grad_m_ptr + off3 + 1, gmy, mask=mask)
    tl.store(grad_m_ptr + off3 + 2, gmz, mask=mask)
    tl.store(grad_q_ptr + off4 + 0, (gw - w * dot_q) * inv_qn, mask=mask)
    tl.store(grad_q_ptr + off4 + 1, (gx - x * dot_q) * inv_qn, mask=mask)
    tl.store(grad_q_ptr + off4 + 2, (gy - y * dot_q) * inv_qn, mask=mask)
    tl.store(grad_q_ptr + off4 + 3, (gz - z * dot_q) * inv_qn, mask=mask)


class _BatchedPlaneFeaturesFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        means: torch.Tensor,
        scales: torch.Tensor,
        quats: torch.Tensor,
        cam_c_b3: torch.Tensor,
        cam_r_b33: torch.Tensor,
    ) -> torch.Tensor:
        batch_size: int = cam_c_b3.shape[0]
        count: int = means.shape[0]
        out: torch.Tensor = torch.empty((batch_size, count, 4), device=means.device, dtype=torch.float32)
        aux: torch.Tensor = torch.empty((batch_size, count), device=means.device, dtype=torch.int8)
        launch_triton(
            _plane_feat_batched_fwd,
            (int(triton.cdiv(count, _BLOCK)), batch_size),
            means,
            scales,
            quats,
            cam_c_b3,
            cam_r_b33,
            out,
            aux,
            count,
            BLOCK=_BLOCK,
        )
        ctx.save_for_backward(means, quats, aux, cam_c_b3, cam_r_b33)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        grad_out: torch.Tensor = grad_outputs[0]
        means, quats, aux, cam_c_b3, cam_r_b33 = ctx.saved_tensors
        batch_size: int = cam_c_b3.shape[0]
        count: int = means.shape[0]
        grad_out_contig: torch.Tensor = grad_out.contiguous()
        grad_m: torch.Tensor = torch.empty_like(means)
        grad_q: torch.Tensor = torch.empty_like(quats)
        launch_triton(
            _plane_feat_batched_bwd,
            (int(triton.cdiv(count, _BLOCK)),),
            means,
            quats,
            aux,
            grad_out_contig,
            cam_c_b3,
            cam_r_b33,
            grad_m,
            grad_q,
            B=batch_size,
            N=count,
            BLOCK=_BLOCK,
        )
        return grad_m, None, grad_q, None, None


def batched_plane_features(
    means_n3: Float32[torch.Tensor, "n 3"],
    log_scales_n3: Float32[torch.Tensor, "n 3"],
    quats_wxyz_n4: Float32[torch.Tensor, "n 4"],
    camera_centers_b3: Float32[torch.Tensor, "b 3"],
    world_to_cam_rot_b33: Float32[torch.Tensor, "b 3 3"],
) -> Float32[torch.Tensor, "b n 4"]:
    """Compute camera-space tangent-plane features ``[B, N, 4]`` in one fused Triton launch."""
    result: torch.Tensor = _BatchedPlaneFeaturesFn.apply(
        means_n3.contiguous(),
        log_scales_n3.contiguous(),
        quats_wxyz_n4.contiguous(),
        camera_centers_b3.contiguous(),
        world_to_cam_rot_b33.contiguous(),
    )
    return result
