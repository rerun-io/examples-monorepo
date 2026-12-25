"""The Video VAE's MXFP8 layers and its fused SwiGLU kernel. The format itself is tested in trtkit."""

from __future__ import annotations

import pytest
import torch
from trtkit.mxfp8 import Mxfp8Linear, mxfp8_works, quantize

from viewnext_rerun.kernels.quant_blackwell import quantize_linear, swiglu_quant_mxfp8_triton


def test_a_format_picks_its_layer() -> None:
    linear: torch.nn.Linear = torch.nn.Linear(128, 64, dtype=torch.bfloat16)
    assert quantize_linear(linear, "bf16") is linear
    quantized: torch.nn.Module = quantize_linear(linear, "mxfp8")
    assert isinstance(quantized, Mxfp8Linear) and quantized.bias is not None


@pytest.mark.integration
def test_the_fused_kernel_quantizes_the_swiglu_of_its_input() -> None:
    if not mxfp8_works():  # here and not in a decorator, so that collecting the tests does not touch the GPU
        pytest.skip("needs a GPU that multiplies MXFP8 (Blackwell)")
    torch.manual_seed(0)
    gate_up: torch.Tensor = torch.randn(130, 2 * 160, device="cuda", dtype=torch.bfloat16)
    gate, up = gate_up.float().chunk(2, dim=-1)
    fp8, scales = swiglu_quant_mxfp8_triton(gate_up)
    expected_fp8, expected_scales = quantize(gate * torch.sigmoid(gate) * up)
    assert torch.equal(scales.view(torch.uint8), expected_scales.view(torch.uint8))
    # The sigmoid of Triton and PyTorch may differ in the last bit, which can move a tie to the next FP8 value.
    assert (fp8.float() - expected_fp8.float()).abs().le(expected_fp8.float().abs() / 8).all()
