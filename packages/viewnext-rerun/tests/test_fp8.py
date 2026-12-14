"""W8A8 FP8 linears (per-output-channel weight scale, per-token dynamic activation scale) on the CPU kernel."""

import re
from typing import Any

import torch

from viewnext_rerun.kernels.fp8 import FP8_BLOCK_LINEAR, Fp8RowwiseLinear, is_fp8_target, quantize_dit_fp8


def relative_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm())


def bf16_linear(in_features: int, out_features: int, bias: bool = False, seed: int = 0) -> torch.nn.Linear:
    torch.manual_seed(seed)
    return torch.nn.Linear(in_features, out_features, bias=bias).to(torch.bfloat16)


def test_fp8_linear_is_close_to_bf16() -> None:
    linear: torch.nn.Linear = bf16_linear(256, 128, bias=True)
    x: torch.Tensor = torch.randn(64, 256, dtype=torch.bfloat16)
    out: torch.Tensor = Fp8RowwiseLinear(linear)(x)
    assert out.dtype == torch.bfloat16 and out.shape == (64, 128)
    assert relative_l2(out, linear(x)) < 0.05


def test_row_chunks_do_not_change_the_result() -> None:
    linear: torch.nn.Linear = bf16_linear(64, 32)
    x: torch.Tensor = torch.randn(100, 64, dtype=torch.bfloat16)
    whole: torch.Tensor = Fp8RowwiseLinear(linear)(x)
    chunked: torch.Tensor = Fp8RowwiseLinear(linear, chunk_budget_bytes=3 * 64 * 16)(x)   # 16 rows per chunk
    torch.testing.assert_close(chunked, whole, atol=0.0, rtol=0.0)


def test_outlier_and_zero_rows_stay_finite() -> None:
    linear: torch.nn.Linear = bf16_linear(64, 32)
    x: torch.Tensor = torch.randn(4, 64, dtype=torch.bfloat16)
    x[1] = 0
    x[2, 3] = 3e4
    out: torch.Tensor = Fp8RowwiseLinear(linear)(x)
    assert torch.isfinite(out).all()
    assert out[1].abs().max() == 0


def test_leading_axes_are_kept() -> None:
    linear: torch.nn.Linear = bf16_linear(64, 32)
    x: torch.Tensor = torch.randn(2, 5, 64, dtype=torch.bfloat16)
    assert Fp8RowwiseLinear(linear)(x).shape == (2, 5, 32)


def test_weight_is_stored_in_fp8_with_float32_scales() -> None:
    layer: Fp8RowwiseLinear = Fp8RowwiseLinear(bf16_linear(64, 32))
    assert layer.weight.dtype == torch.float8_e4m3fn and layer.weight.shape == (32, 64)
    assert layer.weight_scale.dtype == torch.float32 and layer.weight_scale.shape == (1, 32)


def test_targets_are_the_interior_block_projections() -> None:
    assert is_fp8_target("blocks.2.attn.qkv_proj", 50)
    assert is_fp8_target("blocks.47.mlp.fc2", 50)
    assert not is_fp8_target("blocks.1.attn.out_proj", 50)   # edge blocks stay BF16
    assert not is_fp8_target("blocks.48.mlp.fc1", 50)
    assert not is_fp8_target("blocks.10.camera_branch.qkv_down", 50)
    assert not is_fp8_target("token_refiner.blocks.0.attn.qkv_proj", 50)
    assert not is_fp8_target("blocks.10.adaln_proj.linear", 50)
    assert re.fullmatch(FP8_BLOCK_LINEAR, "blocks.3.mlp.fc1")


class Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = torch.nn.Module()
        self.attn.qkv_proj = torch.nn.Linear(32, 96, bias=False)
        self.attn.out_proj = torch.nn.Linear(32, 32, bias=False)
        self.mlp = torch.nn.Module()
        self.mlp.fc1 = torch.nn.Linear(32, 64, bias=False)
        self.mlp.fc2 = torch.nn.Linear(32, 32, bias=False)


class Dit(torch.nn.Module):
    def __init__(self, layers: int) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([Block() for _ in range(layers)])


def test_quantize_dit_replaces_4_linears_per_interior_block() -> None:
    dit: Dit = Dit(8).to(torch.bfloat16)
    report = quantize_dit_fp8(dit, device="cpu")
    assert report.modules == (8 - 4) * 4
    blocks: Any = dit.blocks
    assert isinstance(blocks[2].mlp.fc2, Fp8RowwiseLinear)
    assert isinstance(blocks[1].mlp.fc2, torch.nn.Linear) and isinstance(blocks[6].attn.qkv_proj, torch.nn.Linear)
    assert report.fp8_bytes == 4 * (96 * 32 + 32 * 32 + 64 * 32 + 32 * 32)
