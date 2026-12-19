"""Blackwell sm_120 MXFP8 linear (`Mxfp8Linear`) and fused Triton quant/SwiGLU kernels for Video VAE."""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import ScalingType, SwizzleType

try:
    import triton
    import triton.language as tl

    _HAS_TRITON: bool = True
except ImportError:
    triton: Any = None
    tl: Any = None
    _HAS_TRITON = False

FP8_DTYPE: torch.dtype = torch.float8_e4m3fn
FP8_MAX, MXFP8_BLOCK, E8M0_BIAS = float(torch.finfo(FP8_DTYPE).max), 32, 127
QuantFormat = Literal["bf16", "mxfp8"]


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def swizzle_scales_32_4_4(scales: torch.Tensor) -> torch.Tensor:
    r, c = scales.shape[0], scales.shape[1]
    rb, cb = ceil_div(r, 128), ceil_div(c, 4)
    if (r, c) != (rb * 128, cb * 4):
        pad_u8 = torch.zeros((rb * 128, cb * 4), device=scales.device, dtype=torch.uint8)
        pad_u8[:r, :c] = scales.contiguous().view(torch.uint8)
        padded = pad_u8.view(scales.dtype)
    else:
        padded = scales.contiguous()
    return padded.view(rb, 128, cb, 4).permute(0, 2, 1, 3).reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten().contiguous()


def unswizzle_scales_32_4_4(swizzled: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    rb, cb = ceil_div(rows, 128), ceil_div(cols, 4)
    return swizzled.view(rb, cb, 32, 4, 4).transpose(2, 3).reshape(rb, cb, 128, 4).permute(0, 2, 1, 3).reshape(rb * 128, cb * 4)[:rows, :cols].contiguous()


def quantize_tensor_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r, k = x.shape[0], x.shape[1]
    if k % MXFP8_BLOCK != 0:
        raise ValueError(f"MXFP8 requires K divisible by {MXFP8_BLOCK}, got {k}")
    xf = x.detach().float().view(r, k // MXFP8_BLOCK, MXFP8_BLOCK)
    bamax = xf.abs().amax(dim=-1)
    descale = bamax / FP8_MAX
    exp_u8 = torch.where(bamax == 0, torch.zeros((r, k // MXFP8_BLOCK), device=x.device, dtype=torch.uint8), (torch.ceil(torch.log2(descale.clamp(min=2.0**-126))).clamp(-E8M0_BIAS, E8M0_BIAS) + E8M0_BIAS).to(torch.uint8))
    scale_inv = torch.where(exp_u8 == 0, torch.ones_like(descale), torch.exp2(E8M0_BIAS - exp_u8.to(torch.float32)))
    return (xf * scale_inv.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE).reshape(r, k).contiguous(), swizzle_scales_32_4_4(exp_u8.view(torch.float8_e8m0fnu))


def dequant_mxfp8(q: torch.Tensor, scales_swizzled: torch.Tensor) -> torch.Tensor:
    r, k = q.shape[0], q.shape[1]
    return (q.float().view(r, k // MXFP8_BLOCK, MXFP8_BLOCK) * unswizzle_scales_32_4_4(scales_swizzled, r, k // MXFP8_BLOCK).float().unsqueeze(-1)).reshape(r, k)


if _HAS_TRITON:

    @triton.jit
    def _mxfp8_swizzled_kernel(in_ptr, q_ptr, s_ptr, M, K, in_stride_m, q_stride_m, n_col_blocks, SWIGLU: tl.constexpr):
        pid_m, cb, r32, c128, c4 = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.arange(0, 32).to(tl.int64), tl.arange(0, 128).to(tl.int64), tl.arange(0, 4).to(tl.int64)
        rows, cols = pid_m * 32 + r32, cb * 128 + c128
        row_mask, mask = rows < M, (rows < M)[:, None] & (cols < K)[None, :]
        ptrs = in_ptr + rows[:, None] * in_stride_m + cols[None, :]
        x = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        if SWIGLU:
            x = (x * tl.sigmoid(x)) * tl.load(ptrs + K, mask=mask, other=0.0).to(tl.float32)
        x_blk = tl.reshape(x, (32, 4, 32))
        amax = tl.max(tl.abs(x_blk), axis=2)
        exp_u8 = tl.where(amax == 0.0, 0, tl.minimum(((tl.maximum(amax * (1.0 / 448.0), 1.17549435e-38).to(tl.float32).to(tl.int32, bitcast=True) + 0x007FFFFF) >> 23) & 0xFF, 254))
        inv_scale = (tl.where(exp_u8 == 0, 127, 254 - exp_u8).to(tl.int32) << 23).to(tl.float32, bitcast=True)
        tl.store(q_ptr + rows[:, None] * q_stride_m + cols[None, :], tl.reshape(tl.clamp(x_blk * inv_scale[:, :, None], -448.0, 448.0).to(tl.float8e4nv), (32, 128)), mask=mask)
        tl.store(s_ptr + ((pid_m // 4) * n_col_blocks + cb) * 512 + r32[:, None] * 16 + (pid_m % 4) * 4 + c4[None, :], tl.where(row_mask[:, None] & ((cb * 4 + c4[None, :]) < (K // 32)), exp_u8, 0).to(tl.uint8))


def _launch_mxfp8(src: torch.Tensor, swiglu: bool) -> tuple[torch.Tensor, torch.Tensor]:
    m, k, src_c = src.shape[0], src.shape[1] // (2 if swiglu else 1), src.contiguous()
    n_rb, n_cb = ceil_div(m, 128), ceil_div(k // MXFP8_BLOCK, 4)
    q, s_u8 = torch.empty((m, k), device=src.device, dtype=FP8_DTYPE), torch.empty((n_rb * 128 * n_cb * 4,), device=src.device, dtype=torch.uint8)
    kernel: Any = _mxfp8_swizzled_kernel
    kernel[(n_rb * 4, n_cb)](src_c, q, s_u8, m, k, src_c.stride(0), q.stride(0), n_cb, SWIGLU=swiglu, num_warps=4)
    return q, s_u8.view(torch.float8_e8m0fnu)


def quantize_act_mxfp8_triton(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _launch_mxfp8(rows, swiglu=False)


def swiglu_quant_mxfp8_triton(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _launch_mxfp8(gate_up, swiglu=True)


class Mxfp8Linear(nn.Module):
    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        q, scale = quantize_tensor_mxfp8(linear.weight.detach())
        self.register_buffer("weight", q)
        self.register_buffer("weight_scale", scale)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().to(torch.bfloat16))

    @classmethod
    def empty(cls, in_features: int, out_features: int, *, bias: bool) -> Mxfp8Linear:
        layer: Mxfp8Linear = cls.__new__(cls)
        nn.Module.__init__(layer)
        layer.in_features, layer.out_features = in_features, out_features
        layer.register_buffer("weight", torch.empty(out_features, in_features, dtype=FP8_DTYPE))
        layer.register_buffer("weight_scale", torch.empty(ceil_div(out_features, 128) * 128 * ceil_div(in_features // MXFP8_BLOCK, 4) * 4, dtype=torch.float8_e8m0fnu))
        layer.register_buffer("bias", torch.empty(out_features, dtype=torch.bfloat16) if bias else None)
        return layer

    def forward_quantized(self, q_a: torch.Tensor, scale_a: torch.Tensor) -> torch.Tensor:
        return F.scaled_mm(q_a, self.weight.t(), scale_a=scale_a, scale_recipe_a=ScalingType.BlockWise1x32, swizzle_a=SwizzleType.SWIZZLE_32_4_4, scale_b=self.weight_scale, scale_recipe_b=ScalingType.BlockWise1x32, swizzle_b=SwizzleType.SWIZZLE_32_4_4, bias=self.bias, output_dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.reshape(-1, self.in_features)
        if x.is_cuda and _HAS_TRITON:
            with torch.autocast(device_type="cuda", enabled=False):
                return self.forward_quantized(*quantize_act_mxfp8_triton(rows)).view(*x.shape[:-1], self.out_features)
        return F.linear(dequant_mxfp8(*quantize_tensor_mxfp8(rows)), dequant_mxfp8(self.weight, self.weight_scale), None if self.bias is None else self.bias.float()).to(torch.bfloat16).view(*x.shape[:-1], self.out_features)


def quantize_linear(linear: nn.Linear, fmt: QuantFormat) -> nn.Module:
    if fmt == "bf16":
        return linear
    if fmt == "mxfp8":
        return Mxfp8Linear(linear)
    raise ValueError(f"unsupported quant format: {fmt!r}")
