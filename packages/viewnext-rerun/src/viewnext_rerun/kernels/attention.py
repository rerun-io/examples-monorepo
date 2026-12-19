"""Single-sequence attention for the H3 DiT (`VIEWNEXT_ATTENTION`): `sdpa` is the kernel the fast route is pixel-checked with; `cudnn` differs at BF16 rounding."""

import os
from typing import Literal, TypeAlias, get_args

import torch

AttentionChoice: TypeAlias = Literal["sdpa", "cudnn"]
ATTENTIONS: tuple[AttentionChoice, ...] = get_args(AttentionChoice)
UPSTREAM_ATTENTION: str = "flash (upstream default)"


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)


def cudnn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)


def install(default: AttentionChoice | None = None) -> str:
    """Install `VIEWNEXT_ATTENTION`, else `default`, else leave upstream's kernel. Returns the kernel that runs."""
    picked: str | None = os.environ.get("VIEWNEXT_ATTENTION", default)
    if picked is None:
        return UPSTREAM_ATTENTION
    if picked not in ATTENTIONS:
        raise ValueError(f"VIEWNEXT_ATTENTION must be one of {ATTENTIONS}, got {picked!r}")
    from diffsynth.models.minimax_h3_dit import set_single_sequence_attention

    set_single_sequence_attention("sdpa", attend=cudnn if picked == "cudnn" else sdpa)
    return picked
