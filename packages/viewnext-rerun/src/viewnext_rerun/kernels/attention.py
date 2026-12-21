"""Single-sequence attention for the H3 DiT on the fast route: the SDPA kernel the route is pixel-checked with."""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

UPSTREAM_ATTENTION: str = "flash (upstream default)"
_SDPA_BACKENDS: list[SDPBackend] = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    with sdpa_kernel(_SDPA_BACKENDS):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)


def install_sdpa() -> str:
    """Route the DiT's single-sequence attention through `sdpa`. Returns the kernel name for the start log."""
    from diffsynth.models.minimax_h3_dit import set_single_sequence_attention

    set_single_sequence_attention("sdpa", attend=sdpa)
    return "sdpa"
