"""Shared image codecs and Rerun blob helpers for gauss-surf."""

from io import BytesIO
from typing import Any

import numpy as np
from jaxtyping import UInt8
from numpy import ndarray
from PIL import Image

from gauss_surf.catalog import _single_instance
from gauss_surf.contracts import RGB_JPEG_QUALITY


def blob_bytes(value: Any, component_name: str) -> bytes:
    """Unwrap one encoded Rerun blob instance from an Arrow cell."""
    blob_value: Any = _single_instance(value, component_name)
    return blob_value if isinstance(blob_value, bytes) else bytes(blob_value)


def encode_rgb_png(rgb_hw3: UInt8[ndarray, "h w 3"]) -> bytes:
    """Encode one uint8 RGB image as a lossless PNG."""
    if rgb_hw3.ndim != 3 or rgb_hw3.shape[-1] != 3 or rgb_hw3.dtype != np.uint8:
        raise ValueError("RGB image must be uint8 with shape (H, W, 3)")
    output: BytesIO = BytesIO()
    Image.fromarray(rgb_hw3, mode="RGB").save(output, format="PNG")
    return output.getvalue()


def encode_rgb_jpeg(rgb_hw3: UInt8[ndarray, "h w 3"], *, quality: int = RGB_JPEG_QUALITY) -> bytes:
    """Encode one uint8 RGB image as a JPEG at the requested quality."""
    if rgb_hw3.ndim != 3 or rgb_hw3.shape[-1] != 3 or rgb_hw3.dtype != np.uint8:
        raise ValueError("RGB image must be uint8 with shape (H, W, 3)")
    output: BytesIO = BytesIO()
    Image.fromarray(rgb_hw3, mode="RGB").save(output, format="JPEG", quality=quality)
    return output.getvalue()


def decode_rgb_image(image_bytes: bytes) -> UInt8[ndarray, "h w 3"]:
    """Decode stored image bytes to an owning uint8 RGB array."""
    with Image.open(BytesIO(image_bytes)) as image:
        rgb_hw3: UInt8[ndarray, "h w 3"] = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    return rgb_hw3
