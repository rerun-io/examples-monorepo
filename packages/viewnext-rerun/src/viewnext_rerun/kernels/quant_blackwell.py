"""Blackwell sm_120 quantized linears (`Mxfp8Linear`, `Nvfp4Linear`, `FusedFp8Linear`) and fused Triton kernels."""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import ScalingType, SwizzleType
from trtkit.nvfp4 import round_e2m1_codes

try:
    import triton
    import triton.language as tl

    _HAS_TRITON: bool = True
except ImportError:
    triton: Any = None
    tl: Any = None
    _HAS_TRITON = False

FP8_DTYPE: torch.dtype = torch.float8_e4m3fn
FP8_MAX, E2M1_MAX, E2M1_GRID, NVFP4_BLOCK, MXFP8_BLOCK, E8M0_BIAS, TINY_AMAX = float(torch.finfo(FP8_DTYPE).max), 6.0, (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), 16, 32, 127, 2.0**-100
QuantFormat = Literal["bf16", "fp8", "mxfp8", "nvfp4", "nvfp4_1lvl"]


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def swizzle_scales_32_4_4(scales: torch.Tensor) -> torch.Tensor:
    r, c = int(scales.shape[0]), int(scales.shape[1])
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


def dequant_nvfp4(packed: torch.Tensor, bs: torch.Tensor, gs: torch.Tensor | None, rows: int, cols: int) -> torch.Tensor:
    u8 = packed.view(torch.uint8)
    codes = torch.stack((u8 & 0xF, (u8 >> 4) & 0xF), dim=-1).reshape(rows, cols)
    grid = torch.tensor(E2M1_GRID, device=packed.device, dtype=torch.float32)
    vals = torch.where((codes & 8) > 0, -grid[(codes & 7).long()], grid[(codes & 7).long()])
    out = (vals.view(rows, cols // NVFP4_BLOCK, NVFP4_BLOCK) * unswizzle_scales_32_4_4(bs, rows, cols // NVFP4_BLOCK).float().unsqueeze(-1)).reshape(rows, cols)
    return out * gs.float() if gs is not None else out


def quantize_weight_nvfp4(weight: torch.Tensor, *, two_level: bool = True, four_over_six: bool = True, chunk_rows: int = 2048) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    n, k, dev = int(weight.shape[0]), int(weight.shape[1]), weight.device
    if k % NVFP4_BLOCK != 0:
        raise ValueError(f"NVFP4 requires K divisible by {NVFP4_BLOCK}, got {k}")
    encode_g = ((((6.0 * 256.0) if four_over_six else (6.0 * 448.0)) / weight.detach().float().abs().amax().clamp(min=1e-12)).reshape(1)) if two_level else torch.ones((1,), device=dev, dtype=torch.float32)
    decode_g: torch.Tensor | None = (1.0 / encode_g).to(torch.float32) if two_level else None
    cands, grid, g = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5) if four_over_six else (1.0,), torch.tensor(E2M1_GRID, device=dev, dtype=torch.float32), float(encode_g.item())
    packed_out, sb_out = torch.empty((n, k // 2), device=dev, dtype=torch.uint8), torch.empty((n, k // NVFP4_BLOCK), device=dev, dtype=FP8_DTYPE)
    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        blocks = weight[start:end].detach().float().view(end - start, k // NVFP4_BLOCK, NVFP4_BLOCK)
        bamax = blocks.abs().amax(dim=-1)
        best_err, best_sb, best_codes = torch.full_like(bamax, float("inf")), torch.zeros_like(bamax), torch.zeros_like(blocks, dtype=torch.uint8)
        for c in cands:
            sbf = (bamax / E2M1_MAX * c * g).clamp(min=2.0**-9, max=FP8_MAX).to(FP8_DTYPE).float()
            codes_c = round_e2m1_codes(blocks * (g / torch.where(sbf == 0, torch.ones_like(sbf), sbf)).unsqueeze(-1))
            if len(cands) == 1:
                best_sb, best_codes = sbf, codes_c
                break
            mag = grid[(codes_c & 7).long()]
            err = (torch.where((codes_c & 8) > 0, -mag, mag) * (sbf / g).unsqueeze(-1) - blocks).square().sum(dim=-1)
            better = err < best_err
            best_err, best_sb, best_codes = torch.where(better, err, best_err), torch.where(better, sbf, best_sb), torch.where(better.unsqueeze(-1), codes_c, best_codes)
        sb_out[start:end] = best_sb.to(FP8_DTYPE)
        fc = best_codes.view(end - start, k)
        packed_out[start:end] = fc[:, 0::2] | (fc[:, 1::2] << 4)
    return packed_out.view(torch.float4_e2m1fn_x2), swizzle_scales_32_4_4(sb_out), decode_g


def quantize_tensor_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r, k = int(x.shape[0]), int(x.shape[1])
    if k % MXFP8_BLOCK != 0:
        raise ValueError(f"MXFP8 requires K divisible by {MXFP8_BLOCK}, got {k}")
    xf = x.detach().float().view(r, k // MXFP8_BLOCK, MXFP8_BLOCK)
    bamax = xf.abs().amax(dim=-1)
    descale = bamax / FP8_MAX
    exp_u8 = torch.where(bamax == 0, torch.zeros((r, k // MXFP8_BLOCK), device=x.device, dtype=torch.uint8), (torch.ceil(torch.log2(descale.clamp(min=2.0**-126))).clamp(-E8M0_BIAS, E8M0_BIAS) + E8M0_BIAS).to(torch.uint8))
    scale_inv = torch.where(exp_u8 == 0, torch.ones_like(descale), torch.exp2(E8M0_BIAS - exp_u8.to(torch.float32)))
    return (xf * scale_inv.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE).reshape(r, k).contiguous(), swizzle_scales_32_4_4(exp_u8.view(torch.float8_e8m0fnu))


def dequant_mxfp8(q: torch.Tensor, scales_swizzled: torch.Tensor) -> torch.Tensor:
    r, k = int(q.shape[0]), int(q.shape[1])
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

    @triton.jit
    def _quant_fp8_rowwise_kernel(x_ptr, q_ptr, scale_ptr, n_cols, x_stride, q_stride, BLOCK: tl.constexpr):
        row, cols = tl.program_id(0).to(tl.int64), tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=0), 7.888609052210118e-31)
        tl.store(q_ptr + row * q_stride + cols, tl.clamp(x * (448.0 / amax), -448.0, 448.0).to(tl.float8e4nv), mask=mask)
        tl.store(scale_ptr + row, amax * (1.0 / 448.0))


def _launch_mxfp8(src: torch.Tensor, swiglu: bool) -> tuple[torch.Tensor, torch.Tensor]:
    m, k, src_c = int(src.shape[0]), int(src.shape[1]) // (2 if swiglu else 1), src.contiguous()
    n_rb, n_cb = ceil_div(m, 128), ceil_div(k // MXFP8_BLOCK, 4)
    q, s_u8 = torch.empty((m, k), device=src.device, dtype=FP8_DTYPE), torch.empty((n_rb * 128 * n_cb * 4,), device=src.device, dtype=torch.uint8)
    kernel: Any = _mxfp8_swizzled_kernel
    kernel[(n_rb * 4, n_cb)](src_c, q, s_u8, m, k, src_c.stride(0), q.stride(0), n_cb, SWIGLU=swiglu, num_warps=4)
    return q, s_u8.view(torch.float8_e8m0fnu)


def quantize_act_mxfp8_triton(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _launch_mxfp8(rows, swiglu=False)


def swiglu_quant_mxfp8_triton(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _launch_mxfp8(gate_up, swiglu=True)


def quantize_act_fp8_rowwise_triton(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k, rc = int(rows.shape[0]), int(rows.shape[1]), rows.contiguous()
    q, s, b = torch.empty((m, k), device=rows.device, dtype=FP8_DTYPE), torch.empty((m, 1), device=rows.device, dtype=torch.float32), 1 << (k - 1).bit_length()
    kernel: Any = _quant_fp8_rowwise_kernel
    kernel[(m,)](rc, q, s, k, rc.stride(0), q.stride(0), BLOCK=b, num_warps=8 if b <= 4096 else 16)
    return q, s


class Mxfp8Linear(nn.Module):
    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        q, scale = quantize_tensor_mxfp8(linear.weight.detach())
        self.register_buffer("weight", q)
        self.register_buffer("weight_scale", scale)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().to(torch.bfloat16))

    def forward_quantized(self, q_a: torch.Tensor, scale_a: torch.Tensor) -> torch.Tensor:
        return F.scaled_mm(q_a, self.weight.t(), scale_a=scale_a, scale_recipe_a=ScalingType.BlockWise1x32, swizzle_a=SwizzleType.SWIZZLE_32_4_4, scale_b=self.weight_scale, scale_recipe_b=ScalingType.BlockWise1x32, swizzle_b=SwizzleType.SWIZZLE_32_4_4, bias=self.bias, output_dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.reshape(-1, self.in_features)
        if x.is_cuda and _HAS_TRITON:
            with torch.autocast(device_type="cuda", enabled=False):
                return self.forward_quantized(*quantize_act_mxfp8_triton(rows)).view(*x.shape[:-1], self.out_features)
        return F.linear(dequant_mxfp8(*quantize_tensor_mxfp8(rows)), dequant_mxfp8(self.weight, self.weight_scale), None if self.bias is None else self.bias.float()).to(torch.bfloat16).view(*x.shape[:-1], self.out_features)


class Nvfp4Linear(nn.Module):
    def __init__(self, linear: nn.Linear, *, two_level: bool = True, four_over_six: bool = True) -> None:
        super().__init__()
        self.in_features, self.out_features, self.two_level = linear.in_features, linear.out_features, two_level
        w_fp4, w_bs, w_gs = quantize_weight_nvfp4(linear.weight.detach(), two_level=two_level, four_over_six=four_over_six)
        self.register_buffer("weight", w_fp4)
        self.register_buffer("weight_scale", w_bs)
        self.register_buffer("weight_global_scale", w_gs)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().to(torch.bfloat16))

    def forward_quantized(self, q_a: torch.Tensor, a_bs: torch.Tensor, a_gs: torch.Tensor | None) -> torch.Tensor:
        if self.two_level:
            assert a_gs is not None and self.weight_global_scale is not None
            return F.scaled_mm(q_a, self.weight.t(), scale_a=[a_bs, a_gs], scale_recipe_a=[ScalingType.BlockWise1x16, ScalingType.TensorWise], swizzle_a=[SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE], scale_b=[self.weight_scale, self.weight_global_scale], scale_recipe_b=[ScalingType.BlockWise1x16, ScalingType.TensorWise], swizzle_b=[SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE], bias=self.bias, output_dtype=torch.bfloat16)
        return F.scaled_mm(q_a, self.weight.t(), scale_a=a_bs, scale_recipe_a=ScalingType.BlockWise1x16, swizzle_a=SwizzleType.SWIZZLE_32_4_4, scale_b=self.weight_scale, scale_recipe_b=ScalingType.BlockWise1x16, swizzle_b=SwizzleType.SWIZZLE_32_4_4, bias=self.bias, output_dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.reshape(-1, self.in_features)
        a_fp4, a_bs, a_gs = quantize_weight_nvfp4(rows, two_level=self.two_level, four_over_six=False)
        if x.is_cuda:
            with torch.autocast(device_type="cuda", enabled=False):
                return self.forward_quantized(a_fp4, a_bs, a_gs).view(*x.shape[:-1], self.out_features)
        return F.linear(dequant_nvfp4(a_fp4, a_bs, a_gs, rows.shape[0], self.in_features), dequant_nvfp4(self.weight, self.weight_scale, self.weight_global_scale, self.out_features, self.in_features), None if self.bias is None else self.bias.float()).to(torch.bfloat16).view(*x.shape[:-1], self.out_features)


class FusedFp8Linear(nn.Module):
    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        w, self.in_features, self.out_features = linear.weight.detach(), linear.in_features, linear.out_features
        scale = w.float().abs().amax(dim=1, keepdim=True).clamp_(min=TINY_AMAX) / FP8_MAX
        self.register_buffer("weight", (w.float() / scale).to(FP8_DTYPE))
        self.register_buffer("weight_scale", scale.t().contiguous())
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().to(torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.reshape(-1, self.in_features)
        with torch.autocast(device_type=x.device.type, enabled=False):
            if x.is_cuda and _HAS_TRITON:
                q_a, scale_a = quantize_act_fp8_rowwise_triton(rows)
            else:
                amax = rows.to(torch.bfloat16).float().abs().amax(dim=-1, keepdim=True).clamp_(min=TINY_AMAX)
                scale_a, q_a = amax / FP8_MAX, (rows.to(torch.bfloat16).float() * (FP8_MAX / amax)).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
            out = torch._scaled_mm(q_a, self.weight.t(), scale_a=scale_a, scale_b=self.weight_scale, bias=self.bias, out_dtype=torch.bfloat16)
        return out.view(*x.shape[:-1], self.out_features)


def quantize_linear(linear: nn.Linear, fmt: QuantFormat, *, four_over_six: bool = True) -> nn.Module:
    if fmt == "bf16":
        return linear
    if fmt == "fp8":
        return FusedFp8Linear(linear)
    if fmt == "mxfp8":
        return Mxfp8Linear(linear)
    if fmt in ("nvfp4", "nvfp4_1lvl"):
        return Nvfp4Linear(linear, two_level=(fmt == "nvfp4"), four_over_six=four_over_six)
    raise ValueError(f"unsupported quant format: {fmt!r}")


def swizzle_index_closed_form(r: int, c: int, cols: int) -> int:
    return ((r // 128) * ceil_div(cols, 4) + (c // 4)) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (c % 4)


def round_up(x: int, multiple: int) -> int:
    return math.ceil(x / multiple) * multiple
