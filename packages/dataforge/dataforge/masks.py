"""Two-colour palette PNG masks shared by MAMMA, MammaSyn and FORM-HOI."""

import io

import cv2
import numpy as np
from numpy import ndarray
from PIL import Image

MASK_OPACITY: float = 0.5  # explicit: at 1.0 Rerun 0.38 can draw translucent PNG transparent pixels black


def palette_png(gray: ndarray, size: tuple[int, int], colour: tuple[int, int, int]) -> bytes:
    """0/255 mask as two-colour palette PNG at ``size`` (index 1 = inside, index 0 = transparent)."""
    # No jaxtyping on locals: called from worker threads; concurrent beartype cache growth raises RuntimeError.
    if gray.shape[::-1] != size:
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    paletted: Image.Image = Image.frombuffer("P", size, (gray >= 128).astype(np.uint8), "raw", "P", 0, 1)
    paletted.putpalette([0, 0, 0, *colour])
    buffer = io.BytesIO()
    paletted.save(buffer, format="PNG", transparency=bytes([0, 255]))
    return buffer.getvalue()
