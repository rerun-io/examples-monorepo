"""Selective quantization policies for the 4DAnyone DiT."""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch
from trtkit.mxfp8 import Mxfp8Linear, mxfp8_works, quantize_on_gpu

from fdanyone.model import fused

_DIT_PROJECTION_PATTERN: re.Pattern[str] = re.compile(
    r"blocks\.(?P<block>\d+)\."
    r"(?:(?:self_attn|self_attn_mvs|cross_attn)\.(?:q|k|v|o)|"
    r"ffn\.(?:0|2))"
)

QUANTIZED_BLOCK_RANGE: tuple[int, int] = (3, 26)
"""First and last DiT block in row-wise FP8; the outer three at each end stay BF16, as in the 5090 port."""

QUANTIZED_BLOCK_RANGE_MXFP8: tuple[int, int] = (0, 29)
"""First and last DiT block in MXFP8: all of them. Its scale per 32 values is finer than one per row, and on real cameras
the outer blocks cost no quality (README, "Speed")."""

FP8_DTYPE: torch.dtype = torch.float8_e4m3fn
FP8_MAX: float = float(torch.finfo(torch.float8_e4m3fn).max)
"""448: the largest finite e4m3fn value."""

FP8_ROW_CHUNK_BUDGET_BYTES: int = 1024**3
"""Bound on one row chunk's activation temporaries: a BF16 scaled copy (2 B) and an FP8 copy (1 B) per element."""

_TINY_AMAX: float = 2.0**-100
"""Floor of a row maximum, so an all-zero row gets a finite scale."""


def is_quantizable_dit_projection(
    fqn: str, block_range: tuple[int, int] = QUANTIZED_BLOCK_RANGE
) -> bool:
    """Return whether an FQN is an attention or FFN projection inside ``block_range``."""

    match: re.Match[str] | None = _DIT_PROJECTION_PATTERN.fullmatch(fqn)
    if match is None:
        return False
    block_index: int = int(match.group("block"))
    first_block, last_block = block_range
    return first_block <= block_index <= last_block


@dataclass(frozen=True, slots=True)
class FP8W8A8Report:
    """Summary of one W8A8 conversion."""

    module_count: int
    """Number of Linear modules replaced by FP8 linears."""
    mode: str
    """``MXFP8`` or ``row-wise FP8``."""


class Fp8RowwiseLinear(torch.nn.Module):
    """W8A8 linear: per-output-channel FP8 weight, per-token dynamic FP8 activation, BF16 output.

    Rows are quantized and multiplied in chunks, so the only temporaries beyond the BF16
    output are one chunk's BF16 scaled copy and FP8 copy. Every row has its own scale, so
    the result does not depend on the chunk size. The scale is applied in BF16 as
    ``bf16(448 / amax)``; the GEMM gets its exact FP32 reciprocal, and a row maximum lands
    at most 0.4% above 448, far below the 464 where e4m3fn rounding would reach NaN.
    """

    def __init__(self, linear: torch.nn.Linear, *, chunk_budget_bytes: int = FP8_ROW_CHUNK_BUDGET_BYTES) -> None:
        super().__init__()
        weight = linear.weight.detach()
        self.in_features: int = linear.in_features
        self.out_features: int = linear.out_features
        if self.in_features % 16 or self.out_features % 16:
            raise ValueError(f"FP8 GEMM needs dimensions divisible by 16, got {tuple(weight.shape)}.")
        weight_scale = weight.float().abs().amax(dim=1, keepdim=True).clamp_(min=_TINY_AMAX) / FP8_MAX
        self.register_buffer("weight", (weight.float() / weight_scale).to(FP8_DTYPE))  # [N, K]
        self.register_buffer("weight_scale", weight_scale.t().contiguous())  # [1, N] fp32
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().to(torch.bfloat16))
        self.chunk_budget_bytes: int = chunk_budget_bytes
        self.rows_per_chunk: int = max(16, chunk_budget_bytes // (3 * self.in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return project_fp8_shared((self,), x)[0]

    def _gemm(self, quantized: torch.Tensor, scale_a: torch.Tensor, out: torch.Tensor) -> None:
        torch._scaled_mm(
            quantized,
            self.weight.t(),  # column-major [K, N]
            scale_a=scale_a,  # [m, 1] fp32
            scale_b=self.weight_scale,  # [1, N] fp32
            bias=self.bias,
            out_dtype=torch.bfloat16,
            out=out,
        )


QuantizedLinear = Fp8RowwiseLinear | Mxfp8Linear
"""The two W8A8 linears: row-wise FP8, and MXFP8 on GPUs that multiply it (Blackwell)."""


def _quantize_rows_eager(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The eager reference of ``fused.quantize_rows_fp8``: e4m3fn rows and their FP32 dequantization scale."""

    chunk = rows.to(torch.bfloat16)  # the BF16 autocast contract of the replaced nn.Linear
    amax = torch.linalg.vector_norm(chunk, ord=float("inf"), dim=-1, keepdim=True, dtype=torch.float32)
    inverse_scale = (FP8_MAX / amax.clamp_(min=_TINY_AMAX)).to(torch.bfloat16)  # [m, 1]
    return chunk.mul(inverse_scale).to(FP8_DTYPE), inverse_scale.float().reciprocal()


def project_fp8_shared(
    linears: tuple[QuantizedLinear, ...], x: torch.Tensor, *, gelu: bool = False
) -> list[torch.Tensor]:
    """Apply W8A8 linears that read the same input, quantizing each row chunk of it once.

    ``gelu`` projects ``gelu_tanh(x)`` with the activation folded into the fused quantization; it has no eager form
    here (the eager caller applies ``gelu_tanh`` in place first).
    """

    first = linears[0]
    rows = x.reshape(-1, first.in_features)  # a copy for a strided input (the repeated cross-attention context)
    use_fused = fused.active(rows)
    if gelu and not use_fused:
        raise ValueError("The GELU-folded projection needs the fused path (fdanyone.model.fused.active).")
    if isinstance(first, Mxfp8Linear):
        outs = _project_mxfp8(linears, rows, gelu=gelu)
        return [out.view(*x.shape[:-1], linear.out_features) for linear, out in zip(linears, outs, strict=True)]
    outs = [torch.empty((rows.shape[0], linear.out_features), dtype=torch.bfloat16, device=x.device) for linear in linears]
    # The fused kernel keeps only the FP8 copy (1 B per element) of a chunk; eager also keeps a BF16 scaled copy.
    rows_per_chunk = max(16, first.chunk_budget_bytes // first.in_features) if use_fused else first.rows_per_chunk
    # Autocast would run the row-maximum reduction on an FP32 copy of each chunk.
    with torch.autocast(device_type=x.device.type, enabled=False):
        for start in range(0, rows.shape[0], rows_per_chunk):
            chunk = rows[start : start + rows_per_chunk]
            quantized, scale_a = fused.quantize_rows_fp8(chunk, gelu=gelu) if use_fused else _quantize_rows_eager(chunk)
            for linear, out in zip(linears, outs, strict=True):
                linear._gemm(quantized, scale_a, out[start : start + rows_per_chunk])
            del quantized, scale_a  # else the next chunk's allocation overlaps this one and doubles the budget
    return [out.view(*x.shape[:-1], linear.out_features) for linear, out in zip(linears, outs, strict=True)]


def _project_mxfp8(linears: tuple[Mxfp8Linear, ...], rows: torch.Tensor, *, gelu: bool) -> list[torch.Tensor]:
    """The products of ``rows``, quantized once per chunk; the chunks are whole 128-row tiles of the scale layout."""

    quantize = fused.quantize_gelu_mxfp8 if gelu else quantize_on_gpu
    rows_per_chunk = FP8_ROW_CHUNK_BUDGET_BYTES // rows.shape[1] // 128 * 128
    with torch.autocast(device_type=rows.device.type, enabled=False):
        if len(rows) <= rows_per_chunk:  # the products are the outputs: no second copy of them
            quantized, scales = quantize(rows)
            return [linear.forward_quantized(quantized, scales) for linear in linears]
        outs = [torch.empty((len(rows), linear.out_features), dtype=torch.bfloat16, device=rows.device) for linear in linears]
        for start in range(0, len(rows), rows_per_chunk):
            quantized, scales = quantize(rows[start : start + rows_per_chunk])
            for linear, out in zip(linears, outs, strict=True):
                out[start : start + rows_per_chunk] = linear.forward_quantized(quantized, scales)
            del quantized, scales  # before the next chunk allocates its own
    return outs


def quantize_dit_fp8_w8a8(dit: torch.nn.Module) -> FP8W8A8Report:
    """Replace the approved projections with W8A8 linears: MXFP8 where the DiT's GPU multiplies it, else row-wise FP8."""

    use_mxfp8 = next(dit.parameters()).is_cuda and mxfp8_works()
    block_range = QUANTIZED_BLOCK_RANGE_MXFP8 if use_mxfp8 else QUANTIZED_BLOCK_RANGE
    selected: list[str] = [
        fqn
        for fqn, module in dit.named_modules()
        if isinstance(module, torch.nn.Linear) and is_quantizable_dit_projection(fqn, block_range)
    ]
    for fqn in selected:
        parent_name, _, child_name = fqn.rpartition(".")
        parent = dit.get_submodule(parent_name)
        linear = parent.get_submodule(child_name)
        setattr(parent, child_name, Mxfp8Linear(linear.weight.detach(), linear.bias) if use_mxfp8 else Fp8RowwiseLinear(linear))
    return FP8W8A8Report(module_count=len(selected), mode="MXFP8" if use_mxfp8 else "row-wise FP8")
