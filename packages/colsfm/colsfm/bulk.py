"""Bulk COLMAP reads. The Python paths also work without the optional colsfm-build-bulk task."""

from __future__ import annotations

import numpy as np
import pycolmap
from jaxtyping import Bool, Float64, Int64
from numpy import ndarray

try:
    import _colsfm_bulk as native  # pyrefly: ignore[missing-import]
except ModuleNotFoundError:
    native = None


def range_candidates(model: pycolmap.Reconstruction, centre: Float64[ndarray, "3"], radius: float) -> list[int]:
    """Return untracked points and points outside the safe sphere, including NaNs, in model order."""
    if native is not None:
        return native.range_candidates(model, centre, radius)
    points: list[pycolmap.Point3D] = list(model.points3D.values())
    xyz: Float64[ndarray, "n 3"] = np.asarray([point.xyz for point in points], dtype=np.float64).reshape(-1, 3)
    tracked: Bool[ndarray, "n"] = np.fromiter((point.track.length() > 0 for point in points), dtype=bool, count=len(points))
    with np.errstate(invalid="ignore", over="ignore"):
        safe: Bool[ndarray, "n"] = tracked & (np.linalg.norm(xyz - centre, axis=1) <= radius)
    ids: list[int] = list(model.points3D)
    return [ids[i] for i in np.flatnonzero(~safe)]


def observation_arrays(image: pycolmap.Image) -> tuple[Float64[ndarray, "n 2"], Int64[ndarray, " n"]]:
    """Observed pixel positions and their point IDs, in image order."""
    if native is not None:
        return native.observation_arrays(image)
    observed: pycolmap.Point2DList = image.get_observation_points2D()
    xy: Float64[ndarray, "n 2"] = np.asarray([point.xy for point in observed], dtype=np.float64).reshape(-1, 2)
    return xy, np.fromiter((point.point3D_id for point in observed), dtype=np.int64, count=len(observed))
