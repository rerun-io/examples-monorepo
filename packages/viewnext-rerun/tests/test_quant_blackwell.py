"""CPU unit tests for Blackwell `SWIZZLE_32_4_4`, `Mxfp8Linear`, `Nvfp4Linear`, and `FusedFp8Linear`."""

from __future__ import annotations

import torch

from viewnext_rerun.kernels.quant_blackwell import (
    FusedFp8Linear,
    Mxfp8Linear,
    Nvfp4Linear,
    ceil_div,
    swizzle_index_closed_form,
    swizzle_scales_32_4_4,
    unswizzle_scales_32_4_4,
)


def _ref_to_blocked(mat: torch.Tensor) -> torch.Tensor:
    """Reference cuBLASLt SWIZZLE_32_4_4 rearrangement from PyTorch common_quantized.to_blocked."""
    rows, cols = mat.shape
    rb, cb = ceil_div(rows, 128), ceil_div(cols, 4)
    padded = torch.zeros((rb * 128, cb * 4), dtype=mat.dtype)
    padded[:rows, :cols] = mat
    blocks = padded.view(rb, 128, cb, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


def test_swizzle_matches_pytorch_to_blocked_and_closed_form() -> None:
    for rows, cols in ((37, 5), (128, 8), (260, 14)):
        src: torch.Tensor = torch.arange(rows * cols, dtype=torch.uint8).reshape(rows, cols)
        ours: torch.Tensor = swizzle_scales_32_4_4(src)
        ref: torch.Tensor = _ref_to_blocked(src)
        assert torch.equal(ours, ref)
        roundtrip: torch.Tensor = unswizzle_scales_32_4_4(ours, rows, cols)
        assert torch.equal(roundtrip, src)
        for r in (0, 1, 31, 32, rows - 1):
            for c in (0, 1, 3, cols - 1):
                idx: int = swizzle_index_closed_form(r, c, cols)
                assert int(ours[idx]) == int(src[r, c])


def test_mxfp8_linear_accuracy_on_cpu() -> None:
    torch.manual_seed(0)
    lin = torch.nn.Linear(128, 64, bias=True, dtype=torch.bfloat16)
    x = torch.randn(40, 128, dtype=torch.bfloat16)
    mx = Mxfp8Linear(lin)
    with torch.no_grad():
        ref = lin(x).float()
        out = mx(x).float()
    rel_err: float = float((out - ref).norm() / ref.norm())
    assert rel_err < 0.05


def test_nvfp4_linear_accuracy_on_cpu() -> None:
    torch.manual_seed(1)
    lin = torch.nn.Linear(128, 64, bias=True, dtype=torch.bfloat16)
    x = torch.randn(40, 128, dtype=torch.bfloat16)
    nv2 = Nvfp4Linear(lin, two_level=True, four_over_six=True)
    nv1 = Nvfp4Linear(lin, two_level=False, four_over_six=True)
    with torch.no_grad():
        ref = lin(x).float()
        err2: float = float((nv2(x).float() - ref).norm() / ref.norm())
        err1: float = float((nv1(x).float() - ref).norm() / ref.norm())
    assert err2 < 0.15
    assert err1 < 0.15


def test_mxfp8_beats_rowwise_fp8_under_channel_outliers() -> None:
    torch.manual_seed(3)
    lin = torch.nn.Linear(256, 64, bias=False, dtype=torch.bfloat16)
    x = torch.randn(32, 256, dtype=torch.bfloat16)
    # Realistic transformer outlier: large activation channel paired with small weight column.
    x[:, 0] *= 50000.0
    lin.weight.data[:, 0] *= 2e-5
    mx = Mxfp8Linear(lin)
    rw = FusedFp8Linear(lin)
    with torch.no_grad():
        ref = lin(x).float()
        err_mx: float = float((mx(x).float() - ref).norm() / ref.norm())
        err_rw: float = float((rw(x).float() - ref).norm() / ref.norm())
    assert err_mx < err_rw


def test_fused_fp8_linear_accuracy_on_cpu() -> None:
    torch.manual_seed(2)
    lin = torch.nn.Linear(128, 64, bias=False, dtype=torch.bfloat16)
    x = torch.randn(32, 128, dtype=torch.bfloat16)
    fp8 = FusedFp8Linear(lin)
    with torch.no_grad():
        ref = lin(x).float()
        out = fp8(x).float()
    rel_err: float = float((out - ref).norm() / ref.norm())
    assert rel_err < 0.04
