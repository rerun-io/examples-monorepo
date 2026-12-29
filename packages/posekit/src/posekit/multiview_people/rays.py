"""Where people stand: 3D geometry of detection boxes seen by calibrated cameras. World units are metres.

A box becomes a fan of rays through its vertical midline. A person's centre lies near some ray of the fan even when the
frame cuts the person (the box centre then sits too high or too low), while sideways the fan is as narrow as one ray:
that is the direction that tells people apart. Rays need no pixel threshold, so cameras of any size and lens mix.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from jaxtyping import Float64
from numpy import ndarray

Unproject: TypeAlias = Callable[[Float64[ndarray, "n 2"]], Float64[ndarray, "n 3"]]
"""Pixels to camera-frame rays of any length (x right, y down, z forward)."""
FAN_RAYS: int = 5
"""Rays from the top to the bottom of a box; odd, so that the middle one goes through the box centre."""
MIN_RAY_ANGLE_DEG: float = 5.0
"""Two rays closer to parallel than this fix no depth."""
MIN_DEPTH_M: float = 0.2
"""A person's centre is at least this far in front of a camera."""


@dataclass(frozen=True, slots=True)
class RayFan:
    """World-space unit rays through the vertical midline of one box, top to bottom."""

    origin: Float64[ndarray, "3"]
    """Camera centre."""
    directions: Float64[ndarray, "k 3"]
    """Unit directions."""

    @property
    def centre(self) -> Float64[ndarray, "3"]:
        """Direction through the box centre."""
        return self.directions[len(self.directions) // 2]


@dataclass(frozen=True, slots=True)
class RayGroup:
    """Boxes of different cameras that show one person."""

    rows: tuple[int, ...]
    """Indices of the member boxes, at most one per camera."""
    position: Float64[ndarray, "3"] | None
    """Where their rays meet; None for a person that one camera sees."""


def box_fan(box_xyxy: Float64[ndarray, "4"], unproject: Unproject, world_T_cam: Float64[ndarray, "4 4"]) -> RayFan:
    """The ray fan of one box."""
    x: float = float(box_xyxy[0] + box_xyxy[2]) / 2.0
    pixels: Float64[ndarray, "k 2"] = np.column_stack([np.full(FAN_RAYS, x), np.linspace(float(box_xyxy[1]), float(box_xyxy[3]), FAN_RAYS)])
    rays: Float64[ndarray, "k 3"] = unproject(pixels) @ world_T_cam[:3, :3].T
    return RayFan(origin=world_T_cam[:3, 3].astype(np.float64), directions=rays / np.linalg.norm(rays, axis=1, keepdims=True))


def fan_distance_m(fan: RayFan, point: Float64[ndarray, "3"]) -> float:
    """Distance of a point to the nearest ray of the fan; infinite behind the camera."""
    offset: Float64[ndarray, "3"] = point - fan.origin
    depth: Float64[ndarray, "k"] = fan.directions @ offset
    distance: Float64[ndarray, "k"] = np.linalg.norm(offset - depth[:, None] * fan.directions, axis=1)
    distance[depth < MIN_DEPTH_M] = np.inf
    return float(distance.min())


def _nearest_point(origins: Float64[ndarray, "n 3"], directions: Float64[ndarray, "n 3"], weights: Float64[ndarray, "n"]) -> Float64[ndarray, "3"] | None:
    """Weighted least-squares meeting point of rays; None when they are too close to parallel."""
    across: Float64[ndarray, "n 3 3"] = (np.eye(3) - directions[:, :, None] * directions[:, None, :]) * weights[:, None, None]
    normal: Float64[ndarray, "3 3"] = across.sum(axis=0)
    # The smallest eigenvalue is about the sum of sin^2 of the rays' angles to their common direction.
    if np.linalg.eigvalsh(normal)[0] < 0.5 * np.sin(np.radians(MIN_RAY_ANGLE_DEG)) ** 2 * weights.max():
        return None
    return np.linalg.solve(normal, (across @ origins[:, :, None]).sum(axis=0)[:, 0])


def meeting_point(fans: Sequence[RayFan], iterations: int = 5) -> Float64[ndarray, "3"] | None:
    """Robust 3D point where the centre rays meet (weights ``1 / (1 + (d / 0.15 m)^2)``, so an outlier camera fades).

    Returns:
        The point, or None for fewer than two cameras or rays without a common point in front of them.
    """
    if len(fans) < 2:
        return None
    origins: Float64[ndarray, "n 3"] = np.stack([fan.origin for fan in fans])
    directions: Float64[ndarray, "n 3"] = np.stack([fan.centre for fan in fans])
    weights: Float64[ndarray, "n"] = np.ones(len(fans))
    point: Float64[ndarray, "3"] | None = None
    for _ in range(iterations):
        point = _nearest_point(origins, directions, weights)
        if point is None:
            return None
        distances: Float64[ndarray, "n"] = np.array([fan_distance_m(fan, point) for fan in fans])
        if np.isfinite(distances).sum() < 2:
            return None  # behind or inside the cameras: rays from one place, or that part in front of them
        weights = 1.0 / (1.0 + (distances.clip(max=1e3) / 0.15) ** 2)
    return point


def group_rays(fans: Sequence[RayFan], cameras: Sequence[int], *, max_distance_m: float) -> list[RayGroup]:
    """Group boxes of several cameras into people, with no reference camera.

    Every pair of boxes from two cameras proposes the point where their rays meet; the nearest box of each camera within
    ``max_distance_m`` of it joins. The proposal with the most cameras (then the smallest mean distance) becomes a
    person, its boxes are taken, and the search repeats. Boxes that no other camera confirms are people of one camera.

    Args:
        fans: One ray fan per box.
        cameras: The camera of each box.
        max_distance_m: Largest distance of a box's fan to the common point.

    Returns:
        People seen by several cameras, best supported first, then those of one camera.
    """
    proposals: list[tuple[Float64[ndarray, "3"], Float64[ndarray, "n"]]] = []
    for a in range(len(fans)):
        for b in range(a + 1, len(fans)):
            if cameras[a] == cameras[b]:
                continue
            point: Float64[ndarray, "3"] | None = meeting_point([fans[a], fans[b]], iterations=1)
            if point is None:
                continue
            distances: Float64[ndarray, "n"] = np.array([fan_distance_m(fan, point) for fan in fans])
            if max(distances[a], distances[b]) <= max_distance_m:
                proposals.append((point, distances))
    free: set[int] = set(range(len(fans)))
    groups: list[RayGroup] = []
    while True:
        best: tuple[tuple[int, float], list[int]] | None = None
        for _, distances in proposals:
            nearest: dict[int, int] = {}
            for row in sorted(free, key=lambda r: distances[r]):
                if distances[row] <= max_distance_m:
                    nearest.setdefault(cameras[row], row)
            rows: list[int] = list(nearest.values())
            if len(rows) < 2:
                continue
            rank: tuple[int, float] = (len(rows), -float(distances[rows].mean()))
            if best is None or rank > best[0]:
                best = (rank, rows)
        if best is None:
            break
        groups.append(RayGroup(rows=tuple(sorted(best[1])), position=meeting_point([fans[row] for row in best[1]])))
        free -= set(best[1])
    return groups + [RayGroup(rows=(row,), position=None) for row in sorted(free)]
