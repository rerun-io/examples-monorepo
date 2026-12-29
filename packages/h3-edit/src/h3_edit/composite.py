"""The source's own pixels in the drawn picture, without a visible seam."""

import torch
from jaxtyping import Float
from torch import Tensor

MAX_SPREAD: float = 0.1
"""A pixel's error that is further than this from the median of its side is another content, not another tone."""
SMOOTH: float = 1 / 8
"""How far the correction may follow the seam: the reach of its blur, as a part of the seam's length."""


def _smooth(size: int, fade: int, first: bool, last: bool, like: Tensor) -> Float[Tensor, "size"]:
    """The source's weight along one side: 1, but from 0 to 1 over ``fade`` pixels at an end next to a band."""
    weight: Float[Tensor, "size"] = torch.ones(size, device=like.device, dtype=like.dtype)
    ramp: Float[Tensor, "fade"] = torch.linspace(0, 1, fade, device=like.device, dtype=like.dtype)
    ramp = ramp * ramp * (3 - 2 * ramp)
    if first:
        weight[:fade] = torch.minimum(weight[:fade], ramp)
    if last:
        weight[-fade:] = torch.minimum(weight[-fade:], ramp.flip(0))
    return weight


def _axis(total: int, start: int, size: int, fade_before: int, fade_after: int, like: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """For every pixel of one axis: the strength of the correction, how far it is before the kept part, and how far after."""
    places: Float[Tensor, "total"] = torch.arange(total, device=like.device, dtype=like.dtype)
    end: int = start + size
    amount: Float[Tensor, "total"] = torch.ones_like(places)
    if start:
        amount[:start] = (places[:start] + 1) / start
    if end < total:
        amount[end:] = (total - places[end:]) / (total - end)
    return amount, (start + fade_before - places).clamp_min(0), (places - (end - fade_after) + 1).clamp_min(0)


def _along(strip: Float[Tensor, "n 3 size deep"]) -> Float[Tensor, "n 3 size"]:
    """The error along a seam from a strip beside it; blurred, so that a detail does not print a stripe into the band."""
    middle: Float[Tensor, "n 3 1 1"] = strip.flatten(2).median(dim=2).values[:, :, None, None]
    error: Float[Tensor, "n 3 size"] = (middle + (strip - middle).clamp(-MAX_SPREAD, MAX_SPREAD)).mean(dim=3)
    size: int = error.shape[2]
    reach: float = max(1.0, size * SMOOTH)
    distance: Float[Tensor, "size size"] = torch.arange(size, device=error.device, dtype=error.dtype)[:, None] - torch.arange(size, device=error.device)
    kernel: Float[Tensor, "size size"] = torch.exp(-0.5 * (distance / reach) ** 2)
    return error @ (kernel / kernel.sum(dim=0))


def _spread(error: Float[Tensor, "n 3 size"], start: int, total: int) -> Float[Tensor, "n 3 total"]:
    """Values along the source's side, continued beyond its corners with the last one."""
    return error[:, :, (torch.arange(total, device=error.device) - start).clamp(0, error.shape[2] - 1)]


def composite(
    drawn: Float[Tensor, "n 3 th tw"], source: Float[Tensor, "n 3 h w"], left: int, top: int, fade_x: int, fade_y: int
) -> Float[Tensor, "n 3 th tw"]:
    """Match the bands' colour to the source at every seam, then put the source in.

    H3 also draws the source's border next to a band. There both pictures show the same thing, so their difference is H3's
    error in tone. The bands take the opposite of it, less and less towards their far edge. (The reference tool compares the
    band with the source beside it. Where an object ends at the seam, it takes the object for an error and tints the band.)

    Args:
        drawn: H3's frames, 0..1.
        source: The real frames, 0..1.
        left: Where the source goes.
        top: Where the source goes.
        fade_x: Width of the source's border, left and right, that H3 has drawn too; it fades into the band.
        fade_y: The same for the top and the bottom.
    """
    total_height, total_width = drawn.shape[2:]
    height, width = source.shape[2:]
    bottom, right = top + height, left + width
    fade_x, fade_y = min(fade_x, width // 2), min(fade_y, height // 2)
    amount_y, above, below = _axis(total_height, top, height, fade_y if top else 0, fade_y if bottom < total_height else 0, drawn)
    amount_x, before, after = _axis(total_width, left, width, fade_x if left else 0, fade_x if right < total_width else 0, drawn)
    error: Float[Tensor, "n 3 h w"] = drawn[:, :, top:bottom, left:right] - source
    down: Float[Tensor, "n 3 th tw"] = torch.zeros_like(drawn)
    across: Float[Tensor, "n 3 th tw"] = torch.zeros_like(drawn)
    for present, strip, reach in ((top > 0, error[:, :, :fade_y], above), (bottom < total_height, error[:, :, -fade_y:], below)):
        if present:
            down += reach[:, None] * _spread(_along(strip.transpose(2, 3)), left, total_width)[:, :, None, :]
    for present, strip, reach in ((left > 0, error[:, :, :, :fade_x], before), (right < total_width, error[:, :, :, -fade_x:], after)):
        if present:
            across += reach * _spread(_along(strip), top, total_height)[:, :, :, None]
    # In a corner two sides share a pixel, each by how far the pixel lies beyond it.
    far: Float[Tensor, "th tw"] = ((above + below)[:, None] + before + after).clamp_min(1)
    toned: Float[Tensor, "n 3 th tw"] = drawn - amount_y[:, None] * amount_x * (down + across) / far

    weight: Float[Tensor, "h w"] = _smooth(height, fade_y, top > 0, bottom < total_height, drawn)[:, None] * _smooth(width, fade_x, left > 0, right < total_width, drawn)
    inside: Float[Tensor, "n 3 h w"] = toned[:, :, top:bottom, left:right]
    toned[:, :, top:bottom, left:right] = torch.where(weight == 1, source, inside + weight * (source - inside))
    return toned.clamp(0, 1)
