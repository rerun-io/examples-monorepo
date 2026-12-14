"""Fused Triton CameraBranch PRoPE kernels and lightweight block helpers for `MiniMaxH3DiT`."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON: bool = True
except ImportError:
    triton: Any = None
    tl: Any = None
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _cam_qkv_norm_rope_prope_kernel(qkv_ptr, qw_ptr, kw_ptr, cos_ptr, sin_ptr, q_mat_ptr, kv_mat_ptr, q_out_ptr, k_out_ptr, v_out_ptr, eps, S, H: tl.constexpr, OUT_HND: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        tok, head = pid // H, pid % H
        base, out_base = (tok * H + head) * 384, (head * S + tok) * 128 if OUT_HND else (tok * H + head) * 128
        d128, r32, r64 = tl.arange(0, 128), tl.arange(0, 32), tl.arange(0, 64)
        q_raw, k_raw = tl.load(qkv_ptr + base + d128).to(tl.float32), tl.load(qkv_ptr + base + 128 + d128).to(tl.float32)
        q_rstd, k_rstd = tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) * (1.0 / 128.0) + eps), tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) * (1.0 / 128.0) + eps)
        c, s = tl.load(cos_ptr + tok * 32 + r32).to(tl.float32), tl.load(sin_ptr + tok * 32 + r32).to(tl.float32)
        q1 = (tl.load(qkv_ptr + base + r32).to(tl.float32) * q_rstd * tl.load(qw_ptr + r32).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        q2 = (tl.load(qkv_ptr + base + 32 + r32).to(tl.float32) * q_rstd * tl.load(qw_ptr + 32 + r32).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        tl.store(q_out_ptr + out_base + r32, (q1 * c - q2 * s).to(tl.bfloat16))
        tl.store(q_out_ptr + out_base + 32 + r32, (q2 * c + q1 * s).to(tl.bfloat16))
        k1 = (tl.load(qkv_ptr + base + 128 + r32).to(tl.float32) * k_rstd * tl.load(kw_ptr + r32).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        k2 = (tl.load(qkv_ptr + base + 160 + r32).to(tl.float32) * k_rstd * tl.load(kw_ptr + 32 + r32).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        tl.store(k_out_ptr + out_base + r32, (k1 * c - k2 * s).to(tl.bfloat16))
        tl.store(k_out_ptr + out_base + 32 + r32, (k2 * c + k1 * s).to(tl.bfloat16))
        tl.store(v_out_ptr + out_base + r64, tl.load(qkv_ptr + base + 256 + r64).to(tl.bfloat16))
        qb = (tl.reshape(tl.load(qkv_ptr + base + 64 + r64).to(tl.float32) * q_rstd * tl.load(qw_ptr + 64 + r64).to(tl.float32), (16, 4))).to(tl.bfloat16).to(tl.float32)
        kb = (tl.reshape(tl.load(qkv_ptr + base + 192 + r64).to(tl.float32) * k_rstd * tl.load(kw_ptr + 64 + r64).to(tl.float32), (16, 4))).to(tl.bfloat16).to(tl.float32)
        vb = tl.reshape(tl.load(qkv_ptr + base + 320 + r64).to(tl.bfloat16).to(tl.float32), (16, 4))
        qm = tl.reshape(tl.load(q_mat_ptr + tok * 16 + tl.arange(0, 16)), (4, 4))
        km = tl.reshape(tl.load(kv_mat_ptr + tok * 16 + tl.arange(0, 16)), (4, 4))
        tl.store(q_out_ptr + out_base + 64 + r64, tl.reshape(tl.sum(qm[None, :, :] * qb[:, None, :], axis=2), (64,)).to(tl.bfloat16))
        tl.store(k_out_ptr + out_base + 64 + r64, tl.reshape(tl.sum(km[None, :, :] * kb[:, None, :], axis=2), (64,)).to(tl.bfloat16))
        tl.store(v_out_ptr + out_base + 64 + r64, tl.reshape(tl.sum(km[None, :, :] * vb[:, None, :], axis=2), (64,)).to(tl.bfloat16))

    @triton.jit
    def _cam_prope_out_kernel(attn_ptr, out_mat_ptr, out_fp32_ptr, S, H: tl.constexpr, IN_HND: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        tok, head = pid // H, pid % H
        in_base, out_base = (head * S + tok) * 128 if IN_HND else (tok * H + head) * 128, (tok * H + head) * 128
        r64 = tl.arange(0, 64)
        tl.store(out_fp32_ptr + out_base + r64, tl.load(attn_ptr + in_base + r64).to(tl.float32))
        m = tl.reshape(tl.load(out_mat_ptr + tok * 16 + tl.arange(0, 16)), (4, 4))
        b = tl.reshape(tl.load(attn_ptr + in_base + 64 + r64).to(tl.float32), (16, 4))
        tl.store(out_fp32_ptr + out_base + 64 + r64, tl.reshape(tl.sum(m[None, :, :] * b[:, None, :], axis=2), (64,)).to(tl.bfloat16).to(tl.float32))


def rmsnorm_adaln_indexed(x: torch.Tensor, norm_weight: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, indices: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    h: torch.Tensor = F.rms_norm(x, (x.shape[-1],), norm_weight, eps)
    return (h * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(x.dtype)


def gated_residual_indexed_(x: torch.Tensor, gate: torch.Tensor, branch: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    return (x + gate.index_select(0, indices) * branch).to(x.dtype)


def qkv_norm_rope_split(qkv: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor, cos_half: torch.Tensor, sin_half: torch.Tensor, eps: float = 1e-5, *, out_hnd: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    d, half_rot = qkv.shape[-1], int(cos_half.shape[-1])
    q, k, v = F.rms_norm(qkv[:, :, 0, :], (d,), q_weight, eps), F.rms_norm(qkv[:, :, 1, :], (d,), k_weight, eps), qkv[:, :, 2, :]
    c, sn, rot_dim = cos_half.to(q.dtype).unsqueeze(1), sin_half.to(q.dtype).unsqueeze(1), 2 * half_rot
    q = torch.cat((q[..., :half_rot] * c - q[..., half_rot:rot_dim] * sn, q[..., half_rot:rot_dim] * c + q[..., :half_rot] * sn, q[..., rot_dim:]), dim=-1)
    k = torch.cat((k[..., :half_rot] * c - k[..., half_rot:rot_dim] * sn, k[..., half_rot:rot_dim] * c + k[..., :half_rot] * sn, k[..., rot_dim:]), dim=-1)
    if out_hnd:
        return q.transpose(0, 1).unsqueeze(0).contiguous(), k.transpose(0, 1).unsqueeze(0).contiguous(), v.transpose(0, 1).unsqueeze(0).contiguous()
    return q.unsqueeze(0).contiguous(), k.unsqueeze(0).contiguous(), v.unsqueeze(0).contiguous()


def _camera_branch_add_(target: torch.Tensor, cb: Any, h: torch.Tensor, branch: dict[str, Any], orig_forward: Any, *, cam_rope_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None) -> None:
    span = branch["span"]
    rows = h.index_select(0, branch["index"]) if span is None else h.narrow(0, *span)
    count, dtype = int(rows.shape[0]), (cb.qkv_down if cb.rank else cb.qkv).weight.dtype
    keys, q_mat, out_mat = branch["key_value"], branch["query"], branch["output"]
    times, cu, max_seqlen = branch.get("time_freqs") if cb.time_dims else None, branch["cu_seqlens"], int(branch["max_seqlen"])
    if not (_HAS_TRITON and cb.key_phases != "tokens" and not torch.is_grad_enabled() and h.is_cuda and h.dtype == torch.bfloat16 and cb.head_dim == 128 and cb.rope_dim == 64 and times is None and q_mat.ndim == 3 and q_mat.shape[-1] == 4 and keys.ndim == 3 and cu.numel() == 2 and max_seqlen == count):
        target.add_(orig_forward(h, branch))
        return
    src = rows.to(dtype)
    qkv_flat = cb.qkv_up(cb.qkv_down(src)) if cb.rank else cb.qkv(src)
    freqs = branch["freqs"]
    cached = cam_rope_cache.get(freqs.data_ptr()) if cam_rope_cache is not None else None
    if cached is not None and cached[0].shape[0] == count:
        cos_h, sin_h = cached
    else:
        half = freqs[:, :32]
        cos_h, sin_h = torch.cos(half).to(torch.float32).contiguous(), torch.sin(half).to(torch.float32).contiguous()
        if cam_rope_cache is not None:
            cam_rope_cache.clear()
            cam_rope_cache[freqs.data_ptr()] = (cos_h, sin_h)
    shape = (1, cb.heads, count, 128)
    q_buf, k_buf, v_buf = torch.empty(shape, device=h.device, dtype=h.dtype), torch.empty(shape, device=h.device, dtype=h.dtype), torch.empty(shape, device=h.device, dtype=h.dtype)
    qkv_kernel: Any = _cam_qkv_norm_rope_prope_kernel
    qkv_kernel[(count * cb.heads,)](qkv_flat.contiguous(), cb.q_norm.weight.contiguous(), cb.k_norm.weight.contiguous(), cos_h, sin_h, q_mat.contiguous(), keys.contiguous(), q_buf, k_buf, v_buf, float(cb.q_norm.eps), count, H=cb.heads, OUT_HND=True, num_warps=4)
    attn_out = F.scaled_dot_product_attention(q_buf, k_buf, v_buf, scale=cb.head_dim**-0.5)
    out_fp32 = torch.empty((count, cb.heads * 128), device=h.device, dtype=torch.float32)
    out_kernel: Any = _cam_prope_out_kernel
    out_kernel[(count * cb.heads,)](attn_out.contiguous(), out_mat.contiguous(), out_fp32, count, H=cb.heads, IN_HND=True, num_warps=4)
    out = cb._project_out(out_fp32.to(dtype)).to(h.dtype)
    if (gate := branch.get("gate")) is not None:
        out = out * gate
    target.index_add_(0, branch["index"], out) if span is None else target.narrow(0, *span).add_(out)


def install_fast_camera_branch(dit: Any) -> None:
    """Patch `CameraBranch.forward` with the bit-exact FP32-PRoPE Triton + SDPA path."""
    from diffsynth.models.minimax_h3_dit import set_single_sequence_attention

    from viewnext_rerun.kernels.attention import sdpa

    set_single_sequence_attention("sdpa", attend=sdpa)
    cam_rope_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for block in dit.blocks:
        cb, orig_forward = block.camera_branch, block.camera_branch.forward

        def fast_cb(h: torch.Tensor, branch: dict[str, Any], _cb: Any = cb, _orig: Any = orig_forward) -> torch.Tensor:
            out: torch.Tensor = h.new_zeros(h.shape)
            _camera_branch_add_(out, _cb, h, branch, _orig, cam_rope_cache=cam_rope_cache)
            return out

        cb.forward = fast_cb
