import math
from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, UInt8
from numpy import ndarray
from PIL import Image


@dataclass(frozen=True, slots=True)
class Bordered:
    """A picture on a larger black canvas."""

    rgb: UInt8[ndarray, "canvas_h canvas_w 3"]
    border: Bool[ndarray, "canvas_h canvas_w"]
    """True outside the picture."""
    top: int
    left: int


def add_border(rgb: UInt8[ndarray, "h w 3"], per_side: float) -> Bordered:
    """Put a black border around a picture.

    Args:
        rgb: The picture.
        per_side: Width of the border on each side, as a fraction of the picture's width or height.

    Returns:
        A canvas whose sides are multiples of 32, rounded up: rounding down would cut the picture when the border is thin.
    """
    height, width, _ = rgb.shape
    top: int = int(height * per_side)
    left: int = int(width * per_side)
    canvas_h: int = 32 * math.ceil((height + 2 * top) / 32)
    canvas_w: int = 32 * math.ceil((width + 2 * left) / 32)
    canvas: UInt8[ndarray, "canvas_h canvas_w 3"] = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[top : top + height, left : left + width] = rgb
    border: Bool[ndarray, "canvas_h canvas_w"] = np.ones((canvas_h, canvas_w), dtype=np.bool_)
    border[top : top + height, left : left + width] = False
    return Bordered(rgb=canvas, border=border, top=top, left=left)


def process_image(image: Image.Image, max_dimension: int = 1920) -> Image.Image:
    """The photo scaled down to fit ``max_dimension``, never up, with both sides rounded to multiples of 32 (at least 32).

    Args:
        image: The photo.
        max_dimension: Longest side of the result in pixels, a multiple of 32.
    """
    scale: float = min(1.0, max_dimension / max(image.size))
    width, height = (max(32, 32 * round(side * scale / 32)) for side in image.size)
    return image if (width, height) == image.size else image.resize((width, height), Image.Resampling.LANCZOS)
