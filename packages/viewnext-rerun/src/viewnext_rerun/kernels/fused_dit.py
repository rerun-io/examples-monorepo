"""Bit-exact fused Triton kernels for `MiniMaxH3DiT` (attention, block ops, SwiGLU, and CameraBranch)."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    _HAS_TRITON: bool = True
except ImportError:
    triton: Any = None
    tl: Any = None
    libdevice: Any = None
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _to_bf16_rn(x):
        # Explicit PTX cvt prevents LLVM from contracting bf16 mul+add into fma.rn.bf16x2, matching PyTorch's eager rounding.
        return tl.inline_asm_elementwise(
            asm="cvt.rn.bf16.f32 $0, $1;",
            constraints="=h,f",
            args=[x],
            dtype=tl.bfloat16,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _qk_norm_rope_kernel(
        qkv_ptr,
        qw_ptr,
        kw_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        eps,
        H: tl.constexpr,
        HALF_ROT: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        tok, head = pid // H, pid % H
        in_base = (tok * H + head) * 384
        out_base = (tok * H + head) * 128
        d128 = tl.arange(0, 128)
        r64 = tl.arange(0, 64)
        m48 = r64 < HALF_ROT
        r32 = tl.arange(0, 32)

        q_raw = tl.load(qkv_ptr + in_base + d128).to(tl.float32)
        k_raw = tl.load(qkv_ptr + in_base + 128 + d128).to(tl.float32)
        # Launch with num_warps=1 so the 128-element warp tree reduction matches PyTorch's vectorized rms_norm bit-for-bit.
        q_rstd = libdevice.rsqrt(tl.sum(q_raw * q_raw, axis=0) * (1.0 / 128.0) + eps)
        k_rstd = libdevice.rsqrt(tl.sum(k_raw * k_raw, axis=0) * (1.0 / 128.0) + eps)

        c = tl.load(cos_ptr + tok * HALF_ROT + r64, mask=m48, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + tok * HALF_ROT + r64, mask=m48, other=0.0).to(tl.float32)

        q1 = _to_bf16_rn((tl.load(qkv_ptr + in_base + r64, mask=m48, other=0.0).to(tl.float32) * q_rstd) * tl.load(qw_ptr + r64, mask=m48, other=0.0).to(tl.float32)).to(tl.float32)
        q2 = _to_bf16_rn((tl.load(qkv_ptr + in_base + HALF_ROT + r64, mask=m48, other=0.0).to(tl.float32) * q_rstd) * tl.load(qw_ptr + HALF_ROT + r64, mask=m48, other=0.0).to(tl.float32)).to(tl.float32)
        qo1 = _to_bf16_rn(_to_bf16_rn(q1 * c).to(tl.float32) + _to_bf16_rn((-q2) * s).to(tl.float32))
        qo2 = _to_bf16_rn(_to_bf16_rn(q2 * c).to(tl.float32) + _to_bf16_rn(q1 * s).to(tl.float32))
        tl.store(q_out_ptr + out_base + r64, qo1, mask=m48)
        tl.store(q_out_ptr + out_base + HALF_ROT + r64, qo2, mask=m48)
        qp = _to_bf16_rn((tl.load(qkv_ptr + in_base + 96 + r32).to(tl.float32) * q_rstd) * tl.load(qw_ptr + 96 + r32).to(tl.float32))
        tl.store(q_out_ptr + out_base + 96 + r32, qp)

        k1 = _to_bf16_rn((tl.load(qkv_ptr + in_base + 128 + r64, mask=m48, other=0.0).to(tl.float32) * k_rstd) * tl.load(kw_ptr + r64, mask=m48, other=0.0).to(tl.float32)).to(tl.float32)
        k2 = _to_bf16_rn((tl.load(qkv_ptr + in_base + 128 + HALF_ROT + r64, mask=m48, other=0.0).to(tl.float32) * k_rstd) * tl.load(kw_ptr + HALF_ROT + r64, mask=m48, other=0.0).to(tl.float32)).to(tl.float32)
        ko1 = _to_bf16_rn(_to_bf16_rn(k1 * c).to(tl.float32) + _to_bf16_rn((-k2) * s).to(tl.float32))
        ko2 = _to_bf16_rn(_to_bf16_rn(k2 * c).to(tl.float32) + _to_bf16_rn(k1 * s).to(tl.float32))
        tl.store(k_out_ptr + out_base + r64, ko1, mask=m48)
        tl.store(k_out_ptr + out_base + HALF_ROT + r64, ko2, mask=m48)
        kp = _to_bf16_rn((tl.load(qkv_ptr + in_base + 128 + 96 + r32).to(tl.float32) * k_rstd) * tl.load(kw_ptr + 96 + r32).to(tl.float32))
        tl.store(k_out_ptr + out_base + 96 + r32, kp)

    @triton.jit
    def _modulate_scale_shift_kernel(h_ptr, shift_ptr, scale_ptr, idx_ptr, out_ptr, C: tl.constexpr, BLOCK_C: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = col < C
        idx = tl.load(idx_ptr + row).to(tl.int64)
        hv = tl.load(h_ptr + row * C + col, mask=mask).to(tl.float32)
        sc = tl.load(scale_ptr + idx * C + col, mask=mask).to(tl.float32)
        sh = tl.load(shift_ptr + idx * C + col, mask=mask).to(tl.float32)
        one_plus_sc = _to_bf16_rn(1.0 + sc).to(tl.float32)
        prod = _to_bf16_rn(hv * one_plus_sc).to(tl.float32)
        tl.store(out_ptr + row * C + col, _to_bf16_rn(prod + sh), mask=mask)

    @triton.jit
    def _modulate_gate_kernel(x_ptr, gate_ptr, other_ptr, idx_ptr, out_ptr, C: tl.constexpr, BLOCK_C: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = col < C
        idx = tl.load(idx_ptr + row).to(tl.int64)
        xv = tl.load(x_ptr + row * C + col, mask=mask).to(tl.float32)
        gv = tl.load(gate_ptr + idx * C + col, mask=mask).to(tl.float32)
        ov = tl.load(other_ptr + row * C + col, mask=mask).to(tl.float32)
        prod = _to_bf16_rn(gv * ov).to(tl.float32)
        tl.store(out_ptr + row * C + col, _to_bf16_rn(xv + prod), mask=mask)

    @triton.jit
    def _swiglu_kernel(hidden_ptr, out_ptr, D: tl.constexpr, BLOCK_D: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = col < D
        base = row * (2 * D)
        g = tl.load(hidden_ptr + base + col, mask=mask).to(tl.float32)
        u = tl.load(hidden_ptr + base + D + col, mask=mask).to(tl.float32)
        s = _to_bf16_rn(g / (1.0 + libdevice.exp(-g))).to(tl.float32)
        tl.store(out_ptr + row * D + col, _to_bf16_rn(s * u), mask=mask)

    @triton.jit
    def _cb_rope_inplace_kernel(q_ptr, k_ptr, cos_ptr, sin_ptr, H: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        tok, head = pid // H, pid % H
        base = (tok * H + head) * 128
        r32 = tl.arange(0, 32)
        c = tl.load(cos_ptr + tok * 32 + r32).to(tl.float32)
        s = tl.load(sin_ptr + tok * 32 + r32).to(tl.float32)

        q1 = tl.load(q_ptr + base + r32).to(tl.float32)
        q2 = tl.load(q_ptr + base + 32 + r32).to(tl.float32)
        tl.store(q_ptr + base + r32, _to_bf16_rn(_to_bf16_rn(q1 * c).to(tl.float32) + _to_bf16_rn((-q2) * s).to(tl.float32)))
        tl.store(q_ptr + base + 32 + r32, _to_bf16_rn(_to_bf16_rn(q2 * c).to(tl.float32) + _to_bf16_rn(q1 * s).to(tl.float32)))

        k1 = tl.load(k_ptr + base + r32).to(tl.float32)
        k2 = tl.load(k_ptr + base + 32 + r32).to(tl.float32)
        tl.store(k_ptr + base + r32, _to_bf16_rn(_to_bf16_rn(k1 * c).to(tl.float32) + _to_bf16_rn((-k2) * s).to(tl.float32)))
        tl.store(k_ptr + base + 32 + r32, _to_bf16_rn(_to_bf16_rn(k2 * c).to(tl.float32) + _to_bf16_rn(k1 * s).to(tl.float32)))


def modulate_scale_shift_exact(
    h: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Bit-exact `(h * (1.0 + scale[indices]) + shift[indices]).to(h.dtype)`."""
    if _HAS_TRITON and h.is_cuda and h.dtype == torch.bfloat16 and shift.dtype == torch.bfloat16 and scale.dtype == torch.bfloat16 and h.ndim == 2 and h.is_contiguous():
        s, c = h.shape
        out: torch.Tensor = h if inplace else torch.empty_like(h)
        kern: Any = _modulate_scale_shift_kernel
        kern[(s, triton.cdiv(c, 256))](h, shift.contiguous(), scale.contiguous(), indices.contiguous(), out, C=c, BLOCK_C=256, num_warps=4)
        return out
    return (h * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(h.dtype)


def rmsnorm_adaln_indexed(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Bit-exact RMSNorm followed by indexed AdaLN scale/shift modulation."""
    h: torch.Tensor = F.rms_norm(x, (x.shape[-1],), norm_weight, eps)
    return modulate_scale_shift_exact(h, shift, scale, indices, inplace=True)


def gated_residual_indexed_(x: torch.Tensor, gate: torch.Tensor, branch: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Bit-exact `(x + gate[indices] * branch).to(x.dtype)`."""
    if _HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16 and gate.dtype == torch.bfloat16 and branch.dtype == torch.bfloat16 and x.ndim == 2 and x.is_contiguous() and branch.is_contiguous():
        s, c = x.shape
        out: torch.Tensor = torch.empty_like(x)
        kern: Any = _modulate_gate_kernel
        kern[(s, triton.cdiv(c, 256))](x, gate.contiguous(), branch, indices.contiguous(), out, C=c, BLOCK_C=256, num_warps=4)
        return out
    return (x + gate.index_select(0, indices) * branch).to(x.dtype)


def swiglu_exact(hidden: torch.Tensor) -> torch.Tensor:
    """Bit-exact `F.silu(gate) * up` for `hidden = [S, 2*D]`."""
    if _HAS_TRITON and hidden.is_cuda and hidden.dtype == torch.bfloat16 and hidden.ndim == 2 and hidden.is_contiguous() and hidden.shape[-1] % 2 == 0:
        s, two_d = hidden.shape
        d = two_d // 2
        out: torch.Tensor = torch.empty((s, d), device=hidden.device, dtype=hidden.dtype)
        kern: Any = _swiglu_kernel
        kern[(s, triton.cdiv(d, 1024))](hidden, out, D=d, BLOCK_D=1024, num_warps=4)
        return out
    gate, up = hidden.chunk(2, dim=-1)
    return F.silu(gate) * up


def qk_norm_rope_exact(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
    eps: float = 1e-5,
    *,
    num_tokens: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact fused QK RMSNorm + RoPE from contiguous `[S, H, 3, 128]` QKV to contiguous `[num_tokens, H, 128]` Q and K."""
    total, h, _, d = qkv.shape
    s = total if num_tokens is None else num_tokens
    half_rot = int(cos_half.shape[-1])
    if (
        _HAS_TRITON
        and qkv.is_cuda
        and qkv.dtype == torch.bfloat16
        and q_weight.dtype == torch.bfloat16
        and k_weight.dtype == torch.bfloat16
        and cos_half.dtype == torch.bfloat16
        and sin_half.dtype == torch.bfloat16
        and d == 128
        and half_rot == 48
        and qkv.is_contiguous()
    ):
        q_out: torch.Tensor = torch.empty((s, h, d), device=qkv.device, dtype=qkv.dtype)
        k_out: torch.Tensor = torch.empty((s, h, d), device=qkv.device, dtype=qkv.dtype)
        kern: Any = _qk_norm_rope_kernel
        kern[(s * h,)](
            qkv,
            q_weight.contiguous(),
            k_weight.contiguous(),
            cos_half.contiguous(),
            sin_half.contiguous(),
            q_out,
            k_out,
            float(eps),
            H=h,
            HALF_ROT=half_rot,
            num_warps=1,
        )
        return q_out, k_out
    q_sub = qkv[:s, :, 0, :]
    k_sub = qkv[:s, :, 1, :]
    q = F.rms_norm(q_sub, (d,), q_weight, eps)
    k = F.rms_norm(k_sub, (d,), k_weight, eps)
    c = cos_half[:s].to(q.dtype).unsqueeze(1)
    sn = sin_half[:s].to(q.dtype).unsqueeze(1)
    rot_dim = 2 * half_rot
    q = torch.cat((q[..., :half_rot] * c + (-q[..., half_rot:rot_dim]) * sn, q[..., half_rot:rot_dim] * c + q[..., :half_rot] * sn, q[..., rot_dim:]), dim=-1)
    k = torch.cat((k[..., :half_rot] * c + (-k[..., half_rot:rot_dim]) * sn, k[..., half_rot:rot_dim] * c + k[..., :half_rot] * sn, k[..., rot_dim:]), dim=-1)
    return q, k


def qkv_norm_rope_split(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
    eps: float = 1e-5,
    *,
    out_hnd: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference helper matching upstream QK-norm + RoPE + V split."""
    q, k = qk_norm_rope_exact(qkv, q_weight, k_weight, cos_half.to(qkv.dtype), sin_half.to(qkv.dtype), eps)
    v = qkv[:, :, 2, :]
    if out_hnd:
        return q.transpose(0, 1).unsqueeze(0).contiguous(), k.transpose(0, 1).unsqueeze(0).contiguous(), v.transpose(0, 1).unsqueeze(0).contiguous()
    return q.unsqueeze(0).contiguous(), k.unsqueeze(0).contiguous(), v.unsqueeze(0).contiguous()


class _RopeCosSinCache:
    """Single-entry BF16 cos/sin cache keyed by tensor object identity (no stale-pointer aliasing)."""

    __slots__ = ("_freqs", "_cos", "_sin")

    def __init__(self) -> None:
        self._freqs: torch.Tensor | None = None
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None

    def get(self, freqs: torch.Tensor, half_rot: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if self._freqs is freqs and self._cos is not None and self._sin is not None and self._cos.dtype == dtype:
            return self._cos, self._sin
        half = freqs[:, :half_rot]
        cos_h = torch.cos(half).to(dtype).contiguous()
        sin_h = torch.sin(half).to(dtype).contiguous()
        self._freqs, self._cos, self._sin = freqs, cos_h, sin_h
        return cos_h, sin_h


class _CamBranchCache:
    """Single-entry render-scoped cache for CameraBranch BF16 cos/sin and transposed 4x4 PRoPE matrices."""

    __slots__ = ("_freqs", "_cos", "_sin", "_q", "_kv", "_out", "_qt", "_kvt", "_outt")

    def __init__(self) -> None:
        self._freqs: torch.Tensor | None = None
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None
        self._q: torch.Tensor | None = None
        self._kv: torch.Tensor | None = None
        self._out: torch.Tensor | None = None
        self._qt: torch.Tensor | None = None
        self._kvt: torch.Tensor | None = None
        self._outt: torch.Tensor | None = None

    def get(
        self,
        freqs: torch.Tensor,
        q_mat: torch.Tensor,
        kv_mat: torch.Tensor,
        out_mat: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            self._freqs is freqs
            and self._q is q_mat
            and self._kv is kv_mat
            and self._out is out_mat
            and self._cos is not None
            and self._sin is not None
            and self._qt is not None
            and self._kvt is not None
            and self._outt is not None
            and self._cos.dtype == dtype
        ):
            return self._cos, self._sin, self._qt, self._kvt, self._outt
        half = freqs[:, :32]
        self._freqs = freqs
        self._cos = torch.cos(half).to(dtype).contiguous()
        self._sin = torch.sin(half).to(dtype).contiguous()
        self._q, self._kv, self._out = q_mat, kv_mat, out_mat
        self._qt = q_mat.transpose(-1, -2).contiguous()
        self._kvt = kv_mat.transpose(-1, -2).contiguous()
        self._outt = out_mat.transpose(-1, -2).contiguous()
        return self._cos, self._sin, self._qt, self._kvt, self._outt


def _camera_branch_add_(
    target: torch.Tensor,
    cb: Any,
    h: torch.Tensor,
    branch: dict[str, Any],
    orig_forward: Any,
    *,
    cam_cache: _CamBranchCache | None = None,
) -> None:
    span = branch["span"]
    rows = h.index_select(0, branch["index"]) if span is None else h.narrow(0, *span)
    count = int(rows.shape[0])
    dtype = (cb.qkv_down if cb.rank else cb.qkv).weight.dtype
    keys, q_mat, out_mat = branch["key_value"], branch["query"], branch["output"]
    times = branch.get("time_freqs") if cb.time_dims else None
    cu, max_seqlen = branch["cu_seqlens"], int(branch["max_seqlen"])
    # Visual rows in a single-scene sequence can carry an empty alignment tail (cu = [0, count, count], numel == 3).
    if not (
        _HAS_TRITON
        and cb.key_phases != "tokens"
        and not torch.is_grad_enabled()
        and h.is_cuda
        and h.dtype == torch.bfloat16
        and cb.head_dim == 128
        and cb.rope_dim == 64
        and times is None
        and q_mat.ndim == 3
        and q_mat.shape[-1] == 4
        and keys.ndim == 3
        and cu.numel() <= 3
        and max_seqlen == count
    ):
        target.add_(orig_forward(h, branch))
        return

    from diffsynth.models import minimax_h3_dit as h3

    from viewnext_rerun.kernels.attention import sdpa

    src = rows.to(dtype)
    qkv = (cb.qkv_up(cb.qkv_down(src)) if cb.rank else cb.qkv(src)).view(count, cb.heads, 3, 128)
    q = cb.q_norm(qkv[:, :, 0]).to(h.dtype)
    k = cb.k_norm(qkv[:, :, 1]).to(h.dtype)
    v = qkv[:, :, 2].to(h.dtype)
    freqs = branch["freqs"]
    if cam_cache is not None:
        cos_h, sin_h, q_mat_t, kv_mat_t, out_mat_t = cam_cache.get(freqs, q_mat, keys, out_mat, h.dtype)
    else:
        half = freqs[:, :32]
        cos_h, sin_h = torch.cos(half).to(h.dtype).contiguous(), torch.sin(half).to(h.dtype).contiguous()
        q_mat_t, kv_mat_t, out_mat_t = q_mat.transpose(-1, -2).contiguous(), keys.transpose(-1, -2).contiguous(), out_mat.transpose(-1, -2).contiguous()

    rope_kern: Any = _cb_rope_inplace_kernel
    rope_kern[(count * cb.heads,)](q, k, cos_h, sin_h, H=cb.heads, num_warps=1)
    # Direct bmm matches diffsynth's torch.einsum("nij,nhpj->nhpi") bit-for-bit (including TF32/FP32 mode) without cat/index_copy.
    blocks_per_row = cb.heads * 16
    q[..., 64:] = torch.bmm(q[..., 64:].float().reshape(count, blocks_per_row, 4), q_mat_t).reshape(count, cb.heads, 64).to(h.dtype)
    k[..., 64:] = torch.bmm(k[..., 64:].float().reshape(count, blocks_per_row, 4), kv_mat_t).reshape(count, cb.heads, 64).to(h.dtype)
    v[..., 64:] = torch.bmm(v[..., 64:].float().reshape(count, blocks_per_row, 4), kv_mat_t).reshape(count, cb.heads, 64).to(h.dtype)

    attend = h3._SINGLE_SEQUENCE_ATTEND or sdpa
    attn_out = attend(q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0), cb.head_dim**-0.5)
    out_nhd = attn_out.squeeze(0).transpose(0, 1)
    out_nhd[..., 64:] = torch.bmm(out_nhd[..., 64:].float().reshape(count, blocks_per_row, 4), out_mat_t).reshape(count, cb.heads, 64).to(h.dtype)
    out = cb._project_out(out_nhd.reshape(count, cb.heads * 128).to(dtype)).to(h.dtype)
    if (gate := branch.get("gate")) is not None:
        out = out * gate
    target.index_add_(0, branch["index"], out) if span is None else target.narrow(0, *span).add_(out)


def _verify_exact_pieces(
    requested: dict[str, bool],
    checks: dict[str, Callable[[], bool]],
    *,
    log: Callable[[str], None] = print,
) -> dict[str, bool]:
    """Run each requested bit-exactness check; disable any non-exact piece and log active pieces."""
    beartype_exc: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()
    active: dict[str, bool] = {}
    for name, enabled in requested.items():
        if not enabled:
            active[name] = False
            continue
        ok = False
        try:
            ok = bool(checks[name]())
        except beartype_exc:
            raise
        except Exception:
            ok = False
        if not ok:
            log(f"fused_dit: {name} is not bit-exact on this stack, using upstream")
        active[name] = ok
    log(f"fused_dit: active={[name for name, ok in active.items() if ok]}")
    return active


def _build_self_checks(dit: Any, device: torch.device) -> dict[str, Callable[[], bool]]:
    """Build fixed-seed BF16 `torch.equal` self-checks matching `dit.blocks[0]`'s geometry."""
    from diffsynth.models import minimax_h3_dit as h3
    from diffsynth.nvs.camera_branch import CameraBranch

    blk0 = dit.blocks[0]
    c = int(blk0.norm1.weight.shape[0])
    norm_eps = float(blk0.norm1.eps)
    h_attn = int(blk0.attn.num_heads)
    d_attn = int(blk0.attn.head_dim)
    qk_eps = float(blk0.attn.q_norm.eps)
    ffn = int(blk0.mlp.fc2.in_features)
    s_test = 256
    max_seqlen = 240
    fork_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []

    def _check_qk_norm_rope() -> bool:
        if d_attn != 128:
            return False
        with torch.no_grad(), torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(0)
            qkv = torch.randn(s_test, h_attn, 3, d_attn, device=device, dtype=torch.bfloat16)
            qw = torch.randn(d_attn, device=device, dtype=torch.bfloat16)
            kw = torch.randn(d_attn, device=device, dtype=torch.bfloat16)
            hf = torch.randn(s_test, 48, device=device, dtype=torch.float32)
            freqs = torch.cat((hf, hf), dim=-1)
            cos_h = torch.cos(hf).to(torch.bfloat16).contiguous()
            sin_h = torch.sin(hf).to(torch.bfloat16).contiguous()
            q_ref = h3._apply_rope(F.rms_norm(qkv[:, :, 0, :], (d_attn,), qw, qk_eps), freqs)[:max_seqlen]
            k_ref = h3._apply_rope(F.rms_norm(qkv[:, :, 1, :], (d_attn,), kw, qk_eps), freqs)[:max_seqlen]
            q_got, k_got = qk_norm_rope_exact(qkv, qw, kw, cos_h, sin_h, qk_eps, num_tokens=max_seqlen)
            v = qkv[:, :, 2, :]
            out_nhd = torch.randn(max_seqlen, h_attn, d_attn, device=device, dtype=torch.bfloat16)
            ref_tail = torch.slice_scatter(v, out_nhd, 0, 0, max_seqlen)
            got_tail = torch.cat((out_nhd, v[max_seqlen:]), dim=0)
            return bool(torch.equal(q_got, q_ref) and torch.equal(k_got, k_ref) and torch.equal(got_tail, ref_tail))

    def _check_modulate() -> bool:
        with torch.no_grad(), torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(1)
            x = torch.randn(s_test, c, device=device, dtype=torch.bfloat16)
            w = torch.randn(c, device=device, dtype=torch.bfloat16)
            shift = torch.randn(6, c, device=device, dtype=torch.bfloat16)
            scale = torch.randn(6, c, device=device, dtype=torch.bfloat16)
            idx = torch.randint(0, 6, (s_test,), device=device, dtype=torch.long)
            ref = h3._modulate_scale_shift(F.rms_norm(x, (c,), w, norm_eps), shift, scale, idx)
            got = rmsnorm_adaln_indexed(x, w, shift, scale, idx, norm_eps)
            return bool(torch.equal(got, ref))

    def _check_gate() -> bool:
        with torch.no_grad(), torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(2)
            x = torch.randn(s_test, c, device=device, dtype=torch.bfloat16)
            gate = torch.randn(6, c, device=device, dtype=torch.bfloat16)
            other = torch.randn(s_test, c, device=device, dtype=torch.bfloat16)
            idx = torch.randint(0, 6, (s_test,), device=device, dtype=torch.long)
            ref = h3._modulate_gate(x, gate, other, idx)
            got = gated_residual_indexed_(x, gate, other, idx)
            return bool(torch.equal(got, ref))

    def _check_swiglu() -> bool:
        with torch.no_grad(), torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(3)
            hidden = torch.randn(s_test, 2 * ffn, device=device, dtype=torch.bfloat16)
            g, u = hidden.chunk(2, dim=-1)
            ref = F.silu(g) * u
            got = swiglu_exact(hidden)
            return bool(torch.equal(got, ref))

    def _check_camera_branch() -> bool:
        if not hasattr(blk0, "camera_branch"):
            return False
        cb0 = blk0.camera_branch
        cb_dtype = (cb0.qkv_down if cb0.rank else cb0.qkv).weight.dtype
        count = 256
        total_rows = count + 32
        with torch.no_grad(), torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(4)
            cb_tmp = CameraBranch(
                c,
                cb0.heads,
                cb0.head_dim,
                cb0.rope_dim,
                float(cb0.q_norm.eps),
                seed=0,
                rank=cb0.rank,
                order=cb0.order,
                frame_slots=cb0.frame_slots,
                key_phases=cb0.key_phases,
                time_dims=cb0.time_dims,
                device=device,
                dtype=cb_dtype,
            ).eval()
            torch.nn.init.normal_((cb_tmp.out_up if cb0.rank else cb_tmp.out).weight, std=0.05)
            h_in = torch.randn(total_rows, c, device=device, dtype=torch.bfloat16)
            span = (16, count)
            index = torch.arange(16, 16 + count, device=device, dtype=torch.long)
            cb_hf = torch.randn(count, cb0.rope_dim // 2, device=device, dtype=torch.float32)
            branch = {
                "index": index,
                "span": span,
                "local": torch.arange(count, device=device),
                "cu_seqlens": torch.tensor([0, count, count], device=device, dtype=torch.int32),
                "max_seqlen": count,
                "freqs": torch.cat((cb_hf, cb_hf), dim=-1),
                "query": torch.randn(count, 4, 4, device=device, dtype=torch.float32),
                "key_value": torch.randn(count, 4, 4, device=device, dtype=torch.float32),
                "output": torch.randn(count, 4, 4, device=device, dtype=torch.float32),
            }
            ref = cb_tmp(h_in, branch)
            got = h_in.new_zeros(h_in.shape)
            _camera_branch_add_(got, cb_tmp, h_in, branch, cb_tmp.forward)
            return bool(torch.equal(got, ref))

    return {
        "qk_norm_rope": _check_qk_norm_rope,
        "modulate": _check_modulate,
        "gate": _check_gate,
        "swiglu": _check_swiglu,
        "camera_branch": _check_camera_branch,
    }


def install_fast_dit(
    dit: Any,
    *,
    fast_camera_branch: bool = True,
    fast_attn: bool = True,
    fast_block: bool = True,
    verify: bool = True,
    verify_device: torch.device | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, bool]:
    """Patch `MiniMaxH3DiT` blocks with bit-exact fused Triton attention, block ops, SwiGLU, and CameraBranch."""
    from diffsynth.models import minimax_h3_dit as h3

    from viewnext_rerun.kernels.attention import sdpa

    if h3._SINGLE_SEQUENCE_ATTENTION != "sdpa" or h3._SINGLE_SEQUENCE_ATTEND is None:
        h3.set_single_sequence_attention("sdpa", attend=sdpa)

    requested: dict[str, bool] = {
        "qk_norm_rope": fast_attn,
        "modulate": fast_block,
        "gate": fast_block,
        "swiglu": fast_block,
        "camera_branch": fast_camera_branch and bool(dit.blocks) and hasattr(dit.blocks[0], "camera_branch"),
    }
    if verify_device is None:
        cuda_dev = next((p.device for p in dit.blocks[0].parameters() if p.is_cuda), None) if dit.blocks else None
        if cuda_dev is None and torch.cuda.is_available():
            cuda_dev = torch.device("cuda")
        target_device = cuda_dev
    else:
        target_device = verify_device

    if verify and target_device is not None and any(requested.values()):
        active = _verify_exact_pieces(requested, _build_self_checks(dit, target_device), log=log)
    else:
        active = dict(requested)

    use_cb = active["camera_branch"]
    use_attn = active["qk_norm_rope"]
    use_modulate = active["modulate"]
    use_gate = active["gate"]
    use_swiglu = active["swiglu"]

    cam_cache = _CamBranchCache()
    dit_rope_cache = _RopeCosSinCache()

    for block in dit.blocks:
        orig_cb_forward = block.camera_branch.forward if hasattr(block, "camera_branch") else None
        if use_cb and hasattr(block, "camera_branch"):
            cb = block.camera_branch

            def fast_cb(h: torch.Tensor, branch: dict[str, Any], _cb: Any = cb, _orig: Any = orig_cb_forward) -> torch.Tensor:
                out: torch.Tensor = h.new_zeros(h.shape)
                _camera_branch_add_(out, _cb, h, branch, _orig, cam_cache=cam_cache)
                return out

            cb.forward = fast_cb

        if use_attn:
            attn = block.attn
            orig_attn_forward = attn.forward

            def fast_attn_forward(
                x: torch.Tensor,
                *,
                rope_freqs: torch.Tensor | None,
                cu_seqlens: torch.Tensor,
                max_seqlen: int | None = None,
                camera_prope: Any = None,
                view_rope: Any = None,
                prope_logit: Any = None,
                _attn: Any = attn,
                _orig: Any = orig_attn_forward,
            ) -> torch.Tensor:
                total = int(x.shape[0])
                if not (
                    _HAS_TRITON
                    and not torch.is_grad_enabled()
                    and x.is_cuda
                    and x.dtype == torch.bfloat16
                    and rope_freqs is not None
                    and rope_freqs.shape[-1] == 96
                    and _attn.head_dim == 128
                    and camera_prope is None
                    and view_rope is None
                    and prope_logit is None
                    and not hasattr(_attn, "prope_gate")
                    and h3._SINGLE_SEQUENCE_ATTENTION == "sdpa"
                    and h3.single_sequence_with_tail(cu_seqlens.numel(), total, max_seqlen)
                ):
                    return _orig(
                        x,
                        rope_freqs=rope_freqs,
                        cu_seqlens=cu_seqlens,
                        max_seqlen=max_seqlen,
                        camera_prope=camera_prope,
                        view_rope=view_rope,
                        prope_logit=prope_logit,
                    )
                assert max_seqlen is not None
                qkv = _attn.qkv_proj(x).view(total, _attn.num_heads, 3, _attn.head_dim)
                cos_h, sin_h = dit_rope_cache.get(rope_freqs, 48, x.dtype)
                q, k = qk_norm_rope_exact(qkv, _attn.q_norm.weight, _attn.k_norm.weight, cos_h, sin_h, float(_attn.q_norm.eps), num_tokens=max_seqlen)
                v = qkv[:, :, 2, :]
                attend = h3._SINGLE_SEQUENCE_ATTEND or sdpa
                sdpa_out = attend(q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v[:max_seqlen].transpose(0, 1).unsqueeze(0), _attn.softmax_scale)
                out_nhd = sdpa_out.squeeze(0).transpose(0, 1)
                out_full = torch.cat((out_nhd, v[max_seqlen:]), dim=0) if max_seqlen < total else out_nhd
                return _attn.out_proj(out_full.reshape(total, _attn.num_heads * _attn.head_dim))

            attn.forward = fast_attn_forward

        if use_swiglu:
            orig_mlp_forward = block.mlp.forward
            mlp = block.mlp

            def fast_mlp_forward(x: torch.Tensor, _mlp: Any = mlp, _orig_mlp: Any = orig_mlp_forward) -> torch.Tensor:
                if not (_HAS_TRITON and not torch.is_grad_enabled() and x.is_cuda and x.dtype == torch.bfloat16):
                    return _orig_mlp(x)
                return _mlp.fc2(swiglu_exact(_mlp.fc1(x)))

            mlp.forward = fast_mlp_forward

        if use_modulate or use_gate or use_cb:
            orig_block_forward = block.forward

            def fast_block_forward(
                x: torch.Tensor,
                *,
                t_emb: torch.Tensor,
                combined_indices: torch.Tensor,
                rope_freqs: torch.Tensor | None,
                cu_seqlens: torch.Tensor,
                max_seqlen: int | None,
                camera_prope: Any = None,
                view_rope: Any = None,
                camera_rows: Any = None,
                camera_branch: Any = None,
                native: Any = None,
                _blk: Any = block,
                _orig_blk: Any = orig_block_forward,
                _orig_cb: Any = orig_cb_forward,
                _use_cb: bool = use_cb,
                _use_mod: bool = use_modulate,
                _use_gate: bool = use_gate,
            ) -> torch.Tensor:
                if not (
                    _HAS_TRITON
                    and not torch.is_grad_enabled()
                    and x.is_cuda
                    and x.dtype == torch.bfloat16
                    and native is None
                    and camera_rows is None
                ):
                    return _orig_blk(
                        x,
                        t_emb=t_emb,
                        combined_indices=combined_indices,
                        rope_freqs=rope_freqs,
                        cu_seqlens=cu_seqlens,
                        max_seqlen=max_seqlen,
                        camera_prope=camera_prope,
                        view_rope=view_rope,
                        camera_rows=camera_rows,
                        camera_branch=camera_branch,
                        native=native,
                    )
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = _blk.adaln_proj(t_emb)
                residual = x
                if _use_mod:
                    attn_in = rmsnorm_adaln_indexed(x, _blk.norm1.weight, shift_msa, scale_msa, combined_indices, float(_blk.norm1.eps))
                else:
                    attn_in = h3._modulate_scale_shift(_blk.norm1(x), shift_msa, scale_msa, combined_indices)
                camera = {key: value for key, value in (("camera_prope", camera_prope), ("view_rope", view_rope)) if value is not None}
                if camera_branch is not None and hasattr(_blk.attn, "prope_logit"):
                    camera["prope_logit"] = camera_branch
                h = _blk.attn(attn_in, rope_freqs=rope_freqs, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, **camera)
                if camera_branch is not None:
                    if _use_cb and _orig_cb is not None:
                        _camera_branch_add_(h, _blk.camera_branch, attn_in, camera_branch, _orig_cb, cam_cache=cam_cache)
                    else:
                        h = h + _blk.camera_branch(attn_in, camera_branch)
                x = gated_residual_indexed_(residual, gate_msa, h, combined_indices) if _use_gate else h3._modulate_gate(residual, gate_msa, h, combined_indices)
                residual = x
                if _use_mod:
                    mlp_in = rmsnorm_adaln_indexed(x, _blk.norm2.weight, shift_mlp, scale_mlp, combined_indices, float(_blk.norm2.eps))
                else:
                    mlp_in = h3._modulate_scale_shift(_blk.norm2(x), shift_mlp, scale_mlp, combined_indices)
                h = _blk.mlp(mlp_in)
                return gated_residual_indexed_(residual, gate_mlp, h, combined_indices) if _use_gate else h3._modulate_gate(residual, gate_mlp, h, combined_indices)

            block.forward = fast_block_forward

    return active


def install_fast_camera_branch(dit: Any) -> None:
    """Patch `CameraBranch.forward` with the bit-exact RoPE + PRoPE + SDPA path."""
    install_fast_dit(dit, fast_camera_branch=True, fast_attn=False, fast_block=False)
