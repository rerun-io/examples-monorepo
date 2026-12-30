"""MXFP8 pieces: the video VAE's layers by format, linears that wait on the CPU, and SwiGLU fused with the quantization of its result.

The format, the layer and the plain quantization kernel are trtkit's (:mod:`trtkit.mxfp8`).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

import torch
import torch.nn as nn
from trtkit.mxfp8 import Mxfp8Linear, launch_mxfp8

try:
    import triton
    import triton.language as tl
    from trtkit.mxfp8 import store_mxfp8_tile

    _HAS_TRITON: bool = True
except ImportError:
    triton: Any = None
    tl: Any = None
    store_mxfp8_tile: Any = None
    _HAS_TRITON = False

QuantFormat = Literal["bf16", "mxfp8"]


if _HAS_TRITON:

    @triton.jit
    def _swiglu_quantize_kernel(in_ptr, q_ptr, s_ptr, M, K, in_stride, q_stride, n_column_tiles):
        """Each row holds ``K`` gates, then ``K`` values: ``silu(gate) * value`` goes straight into FP8."""
        pid_m, tile = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
        rows, columns = pid_m * 32 + tl.arange(0, 32).to(tl.int64), tile * 128 + tl.arange(0, 128).to(tl.int64)
        mask = (rows < M)[:, None] & (columns < K)[None, :]
        ptrs = in_ptr + rows[:, None] * in_stride + columns[None, :]
        gate = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        x = (gate * tl.sigmoid(gate)) * tl.load(ptrs + K, mask=mask, other=0.0).to(tl.float32)
        store_mxfp8_tile(x, q_ptr, s_ptr, pid_m, tile, M, K, q_stride, n_column_tiles)


def swiglu_quant_mxfp8_triton(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return launch_mxfp8(_swiglu_quantize_kernel, gate_up, gate_up.shape[1] // 2)


def quantize_linear(linear: nn.Linear, fmt: QuantFormat) -> nn.Module:
    if fmt == "bf16":
        return linear
    if fmt == "mxfp8":
        return Mxfp8Linear(linear.weight.detach(), linear.bias)
    raise ValueError(f"unsupported quant format: {fmt!r}")


@torch.no_grad()
def quantize_linears_to_cpu(slots: Iterable[tuple[nn.Module, str]], device: torch.device) -> int:
    """Replace each `(parent, child name)` that is a linear of 32-aligned size by its MXFP8 twin on the CPU; returns how many.

    Each linear is quantized on `device` alone, so the GPU never holds more than one.
    """
    count: int = 0
    try:
        for parent, name in slots:
            linear = getattr(parent, name)
            if isinstance(linear, nn.Linear) and linear.in_features % 32 == 0 and linear.out_features % 32 == 0:
                setattr(parent, name, Mxfp8Linear(linear.weight.to(device), None if linear.bias is None else linear.bias.to(device)).to("cpu"))
                count += 1
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return count
