"""Optional SageAttention / cuDNN SDPA selection for H3 (`VIEWNEXT_ATTENTION`)."""

import os
from collections.abc import Callable
from typing import Literal, TypeAlias, cast, get_args

import torch

Attend: TypeAlias = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float], torch.Tensor]
AttentionChoice: TypeAlias = Literal["sdpa", "cudnn", "sage"]
ATTENTIONS: tuple[AttentionChoice, ...] = get_args(AttentionChoice)
SAGE_HEAD_DIMS: tuple[int, ...] = (64, 128)


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)


def cudnn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)


def sage(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    from sageattention import sageattn

    return sageattn(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=scale)


def attend_with(fast: Attend, fallback: Attend) -> Attend:
    return lambda q, k, v, scale: fast(q, k, v, scale) if (q.dtype in (torch.bfloat16, torch.float16) and q.shape[-1] in SAGE_HEAD_DIMS) else fallback(q, k, v, scale)


def install() -> AttentionChoice:
    picked: str = os.environ.get("VIEWNEXT_ATTENTION", "sdpa")
    if picked not in ATTENTIONS:
        raise ValueError(f"VIEWNEXT_ATTENTION must be one of {ATTENTIONS}, got {picked!r}")
    if picked != "sdpa":
        from diffsynth.models.minimax_h3_dit import set_single_sequence_attention

        if picked == "sage":
            import sageattention  # noqa: F401
        set_single_sequence_attention("sdpa", attend=attend_with(sage, sdpa) if picked == "sage" else cudnn)
    return cast(AttentionChoice, picked)
