"""MXFP8 linear layers: 8-bit weights and activations with one power-of-two scale per 32 values, on Blackwell's FP8 units.

Weights are quantized once, activations at every call by a Triton kernel; cuBLASLt multiplies the two. That needs Triton
and a GPU with the product, and :func:`mxfp8_works` tries both. The module itself imports without Triton, and ``trtkit``
does not import it. A model that computes its activation in the same kernel calls :func:`store_mxfp8_tile` from its own.
"""

from typing import Any

import torch
from jaxtyping import Float, Shaped, UInt8
from torch import Tensor
from torch.nn.functional import ScalingType, SwizzleType, linear, scaled_mm

try:
    import triton
    import triton.language as tl
except ImportError:
    triton: Any = None
    tl: Any = None

BLOCK: int = 32
"""Values that share one scale."""
FP8_MAX: float = 448.0
"""Largest finite float8_e4m3fn value."""
EXPONENT_BIAS: int = 127
"""Of float8_e8m0fnu, which stores the scales as bare exponents."""


def ceil_div(size: int, block: int) -> int:
    return -(-size // block)


def swizzle(scales: UInt8[Tensor, "rows blocks"]) -> UInt8[Tensor, "n"]:
    """Order the scales as cuBLASLt wants them (its 32x4x4 block layout), padded to whole tiles."""
    row_tiles, column_tiles = ceil_div(scales.shape[0], 128), ceil_div(scales.shape[1], 4)
    padded: UInt8[Tensor, "r c"] = torch.zeros((row_tiles * 128, column_tiles * 4), device=scales.device, dtype=torch.uint8)
    padded[: scales.shape[0], : scales.shape[1]] = scales
    tiles: UInt8[Tensor, "tiles 4 32 4"] = padded.view(row_tiles, 128, column_tiles, 4).permute(0, 2, 1, 3).reshape(-1, 4, 32, 4)
    return tiles.transpose(1, 2).reshape(-1).contiguous()


def unswizzle(swizzled: UInt8[Tensor, "n"], rows: int, blocks: int) -> UInt8[Tensor, "rows blocks"]:
    """The scales of :func:`swizzle` by row and block again."""
    row_tiles, column_tiles = ceil_div(rows, 128), ceil_div(blocks, 4)
    tiles: UInt8[Tensor, "rt ct 32 4 4"] = swizzled.view(row_tiles, column_tiles, 32, 4, 4)
    ordered: UInt8[Tensor, "r c"] = tiles.transpose(2, 3).reshape(row_tiles, column_tiles, 128, 4).permute(0, 2, 1, 3).reshape(row_tiles * 128, -1)
    return ordered[:rows, :blocks]


def quantize(values: Float[Tensor, "rows columns"]) -> tuple[Shaped[Tensor, "rows columns"], Shaped[Tensor, "n"]]:
    """Reference quantization in plain PyTorch; returns FP8 values and swizzled scales.

    Raises:
        ValueError: If the row length is not a multiple of 32.
    """
    rows, columns = values.shape
    if columns % BLOCK:
        raise ValueError(f"MXFP8 needs rows of a multiple of {BLOCK} values, got {columns}.")
    blocks: Float[Tensor, "rows b 32"] = values.float().view(rows, -1, BLOCK)
    largest: Float[Tensor, "rows b"] = blocks.abs().amax(dim=-1)
    exponent: Float[Tensor, "rows b"] = torch.ceil(torch.log2((largest / FP8_MAX).clamp_min(2.0**-126)))
    stored: UInt8[Tensor, "rows b"] = torch.where(largest == 0, 0.0, exponent + EXPONENT_BIAS).to(torch.uint8)
    scale: Float[Tensor, "rows b"] = torch.where(largest == 0, 1.0, torch.exp2(exponent))
    fp8: Shaped[Tensor, "rows columns"] = (blocks / scale[..., None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(rows, columns)
    return fp8.contiguous(), swizzle(stored).view(torch.float8_e8m0fnu)


def dequantize(fp8: Shaped[Tensor, "rows columns"], scales: Shaped[Tensor, "n"]) -> Float[Tensor, "rows columns"]:
    """The float32 values that ``fp8`` and its swizzled scales stand for."""
    rows, columns = fp8.shape
    exponent: Float[Tensor, "rows b"] = unswizzle(scales.view(torch.uint8), rows, columns // BLOCK).float() - EXPONENT_BIAS
    return (fp8.float().view(rows, -1, BLOCK) * torch.exp2(exponent)[..., None]).view(rows, columns)


if triton is not None:

    @triton.jit
    def store_mxfp8_tile(x, q_ptr, s_ptr, pid_m, tile, M, K, q_stride, n_column_tiles):
        """Quantize and store one 32-row by 128-column tile of float32 values: block maxima, their exponents, FP8 values, swizzled scales."""
        r32 = tl.arange(0, 32).to(tl.int64)
        c4 = tl.arange(0, 4).to(tl.int64)
        rows = pid_m * 32 + r32
        columns = tile * 128 + tl.arange(0, 128).to(tl.int64)
        row_mask = rows < M
        blocks = tl.reshape(x, (32, 4, 32))
        largest = tl.max(tl.abs(blocks), axis=2)
        # Round largest / 448 up to a power of two by its bits.
        bits = tl.maximum(largest * (1.0 / 448.0), 1.17549435e-38).to(tl.float32).to(tl.int32, bitcast=True)
        exponent = tl.where(largest == 0.0, 0, tl.minimum(((bits + 0x007FFFFF) >> 23) & 0xFF, 254))
        inverse = (tl.where(exponent == 0, 127, 254 - exponent).to(tl.int32) << 23).to(tl.float32, bitcast=True)
        fp8 = tl.clamp(blocks * inverse[:, :, None], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + rows[:, None] * q_stride + columns[None, :], tl.reshape(fp8, (32, 128)), mask=row_mask[:, None] & (columns < K)[None, :])
        scale_ptrs = s_ptr + ((pid_m // 4) * n_column_tiles + tile) * 512 + r32[:, None] * 16 + (pid_m % 4) * 4 + c4[None, :]
        tl.store(scale_ptrs, tl.where(row_mask[:, None] & ((tile * 4 + c4[None, :]) < (K // 32)), exponent, 0).to(tl.uint8))

    @triton.jit
    def _quantize_kernel(in_ptr, q_ptr, s_ptr, M, K, in_stride, q_stride, n_column_tiles):
        pid_m = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1).to(tl.int64)
        rows = pid_m * 32 + tl.arange(0, 32).to(tl.int64)
        columns = tile * 128 + tl.arange(0, 128).to(tl.int64)
        x = tl.load(in_ptr + rows[:, None] * in_stride + columns[None, :], mask=(rows < M)[:, None] & (columns < K)[None, :], other=0.0)
        store_mxfp8_tile(x.to(tl.float32), q_ptr, s_ptr, pid_m, tile, M, K, q_stride, n_column_tiles)


def launch_mxfp8(kernel: Any, values: Shaped[Tensor, "rows n"], columns: int) -> tuple[Shaped[Tensor, "rows columns"], Shaped[Tensor, "blocks"]]:
    """Run a kernel that ends in :func:`store_mxfp8_tile` over ``values``; returns ``columns`` FP8 values per row and their scales."""
    rows: int = values.shape[0]
    values = values.contiguous()
    row_tiles, column_tiles = ceil_div(rows, 128), ceil_div(columns, 128)
    fp8: Shaped[Tensor, "rows columns"] = torch.empty((rows, columns), device=values.device, dtype=torch.float8_e4m3fn)
    scales: UInt8[Tensor, "blocks"] = torch.empty(row_tiles * column_tiles * 512, device=values.device, dtype=torch.uint8)
    kernel[(row_tiles * 4, column_tiles)](values, fp8, scales, rows, columns, values.shape[1], columns, column_tiles, num_warps=4)
    return fp8, scales.view(torch.float8_e8m0fnu)


def quantize_on_gpu(values: Float[Tensor, "rows columns"]) -> tuple[Shaped[Tensor, "rows columns"], Shaped[Tensor, "n"]]:
    """:func:`quantize` as one GPU kernel, for the activations of every call."""
    if triton is None:
        raise RuntimeError("The MXFP8 kernel needs Triton.")
    return launch_mxfp8(_quantize_kernel, values, values.shape[1])


class Mxfp8Linear(torch.nn.Module):
    """A linear layer with MXFP8 weights that quantizes its input on the fly and returns bfloat16.

    On the CPU it computes the same product from the dequantized values, for tests.
    """

    in_features: int
    out_features: int
    weight: Tensor
    weight_scale: Tensor
    bias: Tensor | None

    def __init__(self, weight: Float[Tensor, "out in"], bias: Float[Tensor, "out"] | None) -> None:
        super().__init__()
        self.out_features, self.in_features = weight.shape
        fp8, scales = quantize(weight)
        self.register_buffer("weight", fp8)
        self.register_buffer("weight_scale", scales)
        self.register_buffer("bias", None if bias is None else bias.detach().to(torch.bfloat16, copy=True))

    def forward_quantized(self, fp8: Shaped[Tensor, "n in"], scales: Shaped[Tensor, "blocks"]) -> Float[Tensor, "n out"]:
        """The product with an input that is already quantized; call it with autocast off."""
        return scaled_mm(
            fp8,
            self.weight.t(),
            scale_a=scales,
            scale_b=self.weight_scale,
            scale_recipe_a=ScalingType.BlockWise1x32,
            scale_recipe_b=ScalingType.BlockWise1x32,
            swizzle_a=SwizzleType.SWIZZLE_32_4_4,
            swizzle_b=SwizzleType.SWIZZLE_32_4_4,
            bias=self.bias,
            output_dtype=torch.bfloat16,
        )

    def forward(self, x: Float[Tensor, "*batch in"]) -> Float[Tensor, "*batch out"]:
        rows: Float[Tensor, "n in"] = x.reshape(-1, x.shape[-1])
        with torch.autocast(x.device.type, enabled=False):
            if x.is_cuda:
                product: Float[Tensor, "n out"] = self.forward_quantized(*quantize_on_gpu(rows))
            else:
                bias: Tensor | None = None if self.bias is None else self.bias.float()
                product = linear(dequantize(*quantize(rows)), dequantize(self.weight, self.weight_scale), bias).to(torch.bfloat16)
        return product.view(*x.shape[:-1], self.out_features)


def mxfp8_works() -> bool:
    """Whether this machine's GPU multiplies MXFP8 correctly: a small product, compared with float32."""
    if not torch.cuda.is_available():
        return False
    generator: torch.Generator = torch.Generator().manual_seed(0)
    weight: Float[Tensor, "256 256"] = torch.randn(256, 256, generator=generator)
    x: Float[Tensor, "256 256"] = torch.randn(256, 256, generator=generator)
    expected: Float[Tensor, "256 256"] = x @ weight.t()
    try:
        product: Float[Tensor, "256 256"] = Mxfp8Linear(weight.to("cuda"), None)(x.to("cuda", torch.bfloat16)).float().cpu()
    except RuntimeError:  # no Triton, "requires Blackwell" and the like
        return False
    return float((product - expected).norm() / expected.norm()) < 0.05
