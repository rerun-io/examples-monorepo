"""The SageAttention switch: which kernel a single-sequence attention call takes."""

import torch

from viewnext_rerun.kernels.attention import SAGE_HEAD_DIMS, attend_with


def test_sage_for_its_head_dims_and_the_fallback_for_others() -> None:
    calls: list[str] = []

    def sage(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
        calls.append("sage")
        return v

    def fallback(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
        calls.append("fallback")
        return v

    attend = attend_with(sage, fallback)
    for head_dim in (*SAGE_HEAD_DIMS, 192, 256):
        x: torch.Tensor = torch.zeros(1, 2, 4, head_dim, dtype=torch.bfloat16)
        attend(x, x, x, 0.1)
    assert calls == ["sage"] * len(SAGE_HEAD_DIMS) + ["fallback", "fallback"]


def test_float32_inputs_take_the_fallback() -> None:
    calls: list[str] = []
    attend = attend_with(lambda q, k, v, s: calls.append("sage") or v, lambda q, k, v, s: calls.append("fallback") or v)
    x: torch.Tensor = torch.zeros(1, 2, 4, 128)
    attend(x, x, x, 0.1)
    assert calls == ["fallback"]
