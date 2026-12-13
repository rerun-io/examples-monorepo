"""Bulk COLMAP reads. The Python paths also work without the optional colsfm-build-bulk task."""

from __future__ import annotations

import numpy as np
import pycolmap
from jaxtyping import Bool, Float64, Int64, UInt8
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


def layer_points(
    model: pycolmap.Reconstruction, stamps: dict[int, int]
) -> tuple[Float64[ndarray, "n 3"], UInt8[ndarray, "n 3"], Int64[ndarray, " n"]]:
    """Point positions, colours and earliest observation times in model order."""
    if native is not None:
        return native.layer_points(model, stamps)
    points: list[pycolmap.Point3D] = list(model.points3D.values())
    xyz: Float64[ndarray, "n 3"] = np.asarray([p.xyz for p in points], dtype=np.float64).reshape(-1, 3)
    rgb: UInt8[ndarray, "n 3"] = np.asarray([p.color for p in points], dtype=np.uint8).reshape(-1, 3)
    times: Int64[ndarray, " n"] = np.fromiter((min(stamps[e.image_id] for e in p.track.elements) for p in points), dtype=np.int64, count=len(points))
    return xyz, rgb, times


def set_colours(model: pycolmap.Reconstruction, ids: Int64[ndarray, " n"], colours: UInt8[ndarray, "n 3"]) -> None:
    """Assign the samples only to points with usable observations."""
    if native is not None:
        native.set_colours(model, ids, colours)
        return
    for point_id, colour in zip(ids, colours, strict=True):
        model.point3D(int(point_id)).color = colour
