"""Watermark for the fast routes: the Space's mask, cached per size and pasted with Pillow."""

from functools import lru_cache

import numpy as np
from PIL import Image


@lru_cache(maxsize=8)
def _alpha(width: int, height: int) -> tuple[tuple[int, int, int, int], Image.Image]:
    from viewnext.watermark import OPACITY, _mask  # pyrefly: ignore[missing-import]

    box, cov = _mask(width, height)
    return box, Image.fromarray(np.rint(cov[..., 0] * (255 * OPACITY)).astype(np.uint8))


def watermark(image: Image.Image) -> Image.Image:
    box, alpha = _alpha(*image.size)
    out: Image.Image = image.convert("RGB")
    out.paste((255, 255, 255), box, alpha)
    return out


def install_fast_postprocess(app: object) -> None:
    app.watermark = watermark  # type: ignore[attr-defined]
