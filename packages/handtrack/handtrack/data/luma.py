"""Grey images from decoded RGB frames: BT.709 luma, so a grey camera's frames pass through unchanged."""

import torch
from jaxtyping import UInt8
from torch import Tensor

BT709: tuple[float, float, float] = (0.2126, 0.7152, 0.0722)
"""Luma weights of R, G, B (BT.709)."""


LUMA_CHUNK: int = 4
"""Frames converted at once. Each producer thread converts a whole decode slice (64 frames); in float the slice's copy and the einsum
of 64 1080p frames took 3.5 GiB per thread, and six camera threads filled a 32 GB card. Per-pixel results do not depend on it."""


def grey_from_rgb(rgb: UInt8[Tensor, 'n 3 h w']) -> UInt8[Tensor, 'n h w']:
    """BT.709 luma of decoded RGB frames, on their device; a grey camera's frames (R = G = B) pass through unchanged."""
    weights: Tensor = torch.tensor(BT709, device=rgb.device)
    grey: UInt8[Tensor, 'n h w'] = torch.empty((rgb.shape[0], *rgb.shape[2:]), dtype=torch.uint8, device=rgb.device)
    for start in range(0, rgb.shape[0], LUMA_CHUNK):
        part: UInt8[Tensor, 'm 3 h w'] = rgb[start : start + LUMA_CHUNK]
        grey[start : start + LUMA_CHUNK] = torch.einsum('nchw,c->nhw', part.float(), weights).round().clamp(0.0, 255.0).to(torch.uint8)
    return grey
