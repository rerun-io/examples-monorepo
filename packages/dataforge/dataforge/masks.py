"""Segmentation masks as images the viewer draws over a camera: the two-colour palette PNG that MAMMA, MammaSyn and FORM-HOI log."""

import io

import cv2
import numpy as np
from numpy import ndarray
from PIL import Image

MASK_OPACITY: float = 0.5
"""Opacity the viewer draws a mask with; its background palette entry is transparent. Set explicitly: at the default (1.0)
Rerun 0.38 can draw a translucent PNG's transparent pixels black."""


def palette_png(gray: ndarray, size: tuple[int, int], colour: tuple[int, int, int]) -> bytes:
    """A 0/255 mask as a two-colour palette PNG at ``size``: index 1 inside (``colour``), index 0 transparent outside.

    A pixel is inside when most of the source pixels it covers are. The palette indices are the mask; a viewer draws the colours.
    """
    # No jaxtyping annotations on these locals: this runs on MASK_WORKERS threads, and the dev env's per-call check of a fresh
    # jaxtyping hint grows beartype's cache from every thread at once ("dictionary changed size during iteration").
    if gray.shape[::-1] != size:
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    ids = (gray >= 128).astype(np.uint8)
    paletted: Image.Image = Image.frombuffer("P", size, ids, "raw", "P", 0, 1)
    paletted.putpalette([0, 0, 0, *colour])
    buffer = io.BytesIO()
    paletted.save(buffer, format="PNG", transparency=bytes([0, 255]))
    return buffer.getvalue()
