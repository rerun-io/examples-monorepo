"""The still picture that shows the result's shape before a run."""

import torch
from jaxtyping import UInt8
from numpy import ndarray
from torch import Tensor

from h3_edit.canvas import Margins

LONGEST_SIDE: int = 640
"""Of the picture."""
GROUND: int = 46
"""Grey of the band that H3 will draw."""


def preview(frame: UInt8[Tensor, "3 h w"], margins: Margins) -> UInt8[ndarray, "th tw 3"]:
    """The first frame at its place in the result; the part to draw is hatched."""
    height, width = frame.shape[1] + margins.top + margins.bottom, frame.shape[2] + margins.left + margins.right
    scale: float = min(1.0, LONGEST_SIDE / max(height, width))
    ys, xs = torch.meshgrid(torch.arange(max(1, round(height * scale))), torch.arange(max(1, round(width * scale))), indexing="ij")
    picture: UInt8[Tensor, "th tw 3"] = (GROUND + 14 * ((xs + ys) % 16 < 8)).byte()[:, :, None].repeat(1, 1, 3)
    size: tuple[int, int] = (max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[2] * scale)))
    small: UInt8[Tensor, "h2 w2 3"] = torch.nn.functional.interpolate(frame[None].float(), size, mode="area")[0].round().byte().permute(1, 2, 0)
    top, left = min(round(margins.top * scale), picture.shape[0] - size[0]), min(round(margins.left * scale), picture.shape[1] - size[1])
    picture[top : top + size[0], left : left + size[1]] = small
    return picture.numpy()
