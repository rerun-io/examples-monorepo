"""Bulk COLMAP reads backed by the packaged `_colsfm_bulk` C++ extension."""

from __future__ import annotations

import _colsfm_bulk as native  # pyrefly: ignore[missing-import]
import pycolmap
from jaxtyping import Float64, Int64
from numpy import ndarray


def range_candidates(model: pycolmap.Reconstruction, centre: Float64[ndarray, "3"], radius: float) -> list[int]:
    """Return untracked points and points outside the safe sphere, including NaNs, in model order."""
    return native.range_candidates(model, centre, radius)


def observation_arrays(image: pycolmap.Image) -> tuple[Float64[ndarray, "n 2"], Int64[ndarray, " n"]]:
    """Observed pixel positions and their point IDs, in image order."""
    return native.observation_arrays(image)
