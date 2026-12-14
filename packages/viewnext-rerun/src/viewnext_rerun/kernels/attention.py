"""Exact attention selection for H3 DiT (`VIEWNEXT_ATTENTION`: `sdpa` or `cudnn`)."""

import os
from typing import Literal, TypeAlias, get_args

import torch

AttentionChoice: TypeAlias = Literal["sdpa", "cudnn"]
ATTENTIONS: tuple[AttentionChoice, ...] = get_args(AttentionChoice)


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)


def cudnn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)


def install() -> AttentionChoice:
    picked: str = os.environ.get("VIEWNEXT_ATTENTION", "sdpa")
    if picked not in ATTENTIONS:
        raise ValueError(f"VIEWNEXT_ATTENTION must be one of {ATTENTIONS}, got {picked!r}")
    if picked != "sdpa":
        from diffsynth.models.minimax_h3_dit import set_single_sequence_attention

        set_single_sequence_attention("sdpa", attend=cudnn)
    return "cudnn" if picked == "cudnn" else "sdpa"
