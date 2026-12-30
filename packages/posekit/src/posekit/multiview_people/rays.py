"""Where people stand: 3D geometry of detection boxes seen by calibrated cameras. World units are metres.

A box becomes a fan of rays through its vertical midline. A person's centre lies near some ray of the fan even when the
frame cuts the person (the box centre then sits too high or too low), while sideways the fan is as narrow as one ray:
that is the direction that tells people apart. Rays need no pixel threshold, so cameras of any size and lens mix.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from jaxtyping import Bool, Float32, Float64, Int64
from numpy import ndarray

Unproject: TypeAlias = Callable[[Float64[ndarray, "n 2"]], Float64[ndarray, "n 3"]]
"""Pixels to camera-frame rays of any length (x right, y down, z forward)."""
FAN_RAYS: int = 5
"""Rays from the top to the bottom of a box; odd, so that the middle one goes through the box centre."""
MIN_RAY_ANGLE_DEG: float = 5.0
"""Two rays closer to parallel than this fix no depth."""
MIN_DEPTH_M: float = 0.2
"""A person's centre is at least this far in front of a camera."""
MAX_SIZE_RATIO: float = 1.6
"""Two whole boxes of one person give body heights (angle x distance) within this ratio; a sitting or bent person looks
shorter from no side by more."""


@dataclass(frozen=True, slots=True)
class RayFan:
    """World-space unit rays through the vertical midline of one box, top to bottom."""

    origin: Float64[ndarray, "3"]
    """Camera centre."""
    directions: Float64[ndarray, "k 3"]
    """Unit directions."""
    cut: bool = False
    """The frame cuts the box, so its height says nothing about the person's size."""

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


def box_fan(box_xyxy: Float64[ndarray, "4"], unproject: Unproject, world_T_cam: Float64[ndarray, "4 4"], *, cut: bool = False) -> RayFan:
    """The ray fan of one box; ``cut`` when the box touches the border of the frame."""
    x: float = float(box_xyxy[0] + box_xyxy[2]) / 2.0
    pixels: Float64[ndarray, "k 2"] = np.column_stack([np.full(FAN_RAYS, x), np.linspace(float(box_xyxy[1]), float(box_xyxy[3]), FAN_RAYS)])
    rays: Float64[ndarray, "k 3"] = unproject(pixels) @ world_T_cam[:3, :3].T
    return RayFan(origin=world_T_cam[:3, 3].astype(np.float64), directions=rays / np.linalg.norm(rays, axis=1, keepdims=True), cut=cut)


def _distances_m(points: Float64[ndarray, "m 3"], origins: Float64[ndarray, "n 3"], directions: Float64[ndarray, "n k 3"]) -> Float64[ndarray, "m n"]:
    """Distance of every point to the nearest ray of every fan; infinite behind the camera."""
    offsets: Float64[ndarray, "m n 1 3"] = (points[:, None] - origins[None])[:, :, None]
    depth: Float64[ndarray, "m n k"] = (offsets * directions[None]).sum(axis=3)
    distance: Float64[ndarray, "m n k"] = np.linalg.norm(offsets - depth[..., None] * directions[None], axis=3)
    return np.where(depth < MIN_DEPTH_M, np.inf, distance).min(axis=2)


def fan_distance_m(fan: RayFan, point: Float64[ndarray, "3"]) -> float:
    """Distance of a point to the nearest ray of the fan; infinite behind the camera."""
    return float(_distances_m(point[None], fan.origin[None], fan.directions[None])[0, 0])


def meeting_point(fans: Sequence[RayFan], iterations: int = 5) -> Float64[ndarray, "3"] | None:
    """Robust 3D point where the centre rays meet (weights ``1 / (1 + (d / 0.15 m)^2)``, so an outlier camera fades).

    Returns:
        The point, or None for fewer than two cameras or rays without a common point in front of them.
    """
    if len(fans) < 2:
        return None
    origins: Float64[ndarray, "n 3"] = np.stack([fan.origin for fan in fans])
    directions: Float64[ndarray, "n k 3"] = np.stack([fan.directions for fan in fans])
    centres: Float64[ndarray, "n 3"] = directions[:, FAN_RAYS // 2]
    across: Float64[ndarray, "n 3 3"] = np.eye(3) - centres[:, :, None] * centres[:, None, :]
    weights: Float64[ndarray, "n"] = np.ones(len(fans))
    point: Float64[ndarray, "3"] = np.zeros(3)
    for _ in range(iterations):
        normal: Float64[ndarray, "3 3"] = (across * weights[:, None, None]).sum(axis=0)
        # The smallest eigenvalue is about the sum of sin^2 of the rays' angles to their common direction.
        if np.linalg.eigvalsh(normal)[0] < 0.5 * np.sin(np.radians(MIN_RAY_ANGLE_DEG)) ** 2 * weights.max():
            return None
        point = np.linalg.solve(normal, (across @ origins[:, :, None] * weights[:, None, None]).sum(axis=0)[:, 0])
        distances: Float64[ndarray, "n"] = _distances_m(point[None], origins, directions)[0]
        if np.isfinite(distances).sum() < 2:
            return None  # behind or inside the cameras: rays from one place, or that part in front of them
        weights = 1.0 / (1.0 + (distances.clip(max=1e3) / 0.15) ** 2)
    return point


def group_rays(
    fans: Sequence[RayFan], cameras: Sequence[int], *, max_distance_m: float, looks: Float32[ndarray, "n d"] | None = None
) -> list[RayGroup]:
    """Group boxes of several cameras into people, with no reference camera.

    Every pair of boxes from two cameras proposes the point where their rays meet. Cameras at one height make almost any
    two rays meet, so the body heights that the two boxes imply at that point must agree as well. The nearest box of each camera within
    ``max_distance_m`` of it joins. The proposal with the most cameras (then the smallest mean distance and size misfit) becomes a
    person, its boxes are taken, and the search repeats. Boxes that no other camera confirms are people of one camera.

    Args:
        fans: One ray fan per box.
        cameras: The camera of each box.
        max_distance_m: Largest distance of a box's fan to the common point.
        looks: Unit appearance vector per box. With two cameras at one height, two ways to pair the boxes can fit equally
            well; the more similar looks win then. A look never forbids a group.

    Returns:
        People seen by several cameras, best supported first, then those of one camera.
    """
    if not fans:
        return []
    camera_of: Int64[ndarray, "n"] = np.asarray(cameras, dtype=np.int64)
    origins: Float64[ndarray, "n 3"] = np.stack([fan.origin for fan in fans])
    directions: Float64[ndarray, "n k 3"] = np.stack([fan.directions for fan in fans])
    first, second = np.triu_indices(len(fans), k=1)
    apart: Bool[ndarray, "p"] = camera_of[first] != camera_of[second]
    first, second = first[apart], second[apart]
    a: Float64[ndarray, "p 3"] = directions[first, FAN_RAYS // 2]
    b: Float64[ndarray, "p 3"] = directions[second, FAN_RAYS // 2]
    # The middle of the shortest segment between the two centre rays.
    baseline: Float64[ndarray, "p 3"] = origins[second] - origins[first]
    cosine: Float64[ndarray, "p"] = (a * b).sum(axis=1)
    sine2: Float64[ndarray, "p"] = 1.0 - cosine**2
    steep: Bool[ndarray, "p"] = sine2 > np.sin(np.radians(MIN_RAY_ANGLE_DEG)) ** 2
    first, second, a, b, baseline, cosine, sine2 = (v[steep] for v in (first, second, a, b, baseline, cosine, sine2))
    along_a: Float64[ndarray, "p"] = ((baseline * a).sum(axis=1) - cosine * (baseline * b).sum(axis=1)) / sine2
    along_b: Float64[ndarray, "p"] = (cosine * (baseline * a).sum(axis=1) - (baseline * b).sum(axis=1)) / sine2
    points: Float64[ndarray, "p 3"] = (origins[first] + along_a[:, None] * a + origins[second] + along_b[:, None] * b) / 2.0
    # Body height at that point: angle of the box times distance. The log ratio also ranks proposals.
    angle: Float64[ndarray, "n"] = np.arccos(np.clip((directions[:, 0] * directions[:, -1]).sum(axis=1), -1.0, 1.0))
    whole: Bool[ndarray, "p"] = ~np.array([fan.cut for fan in fans])[first] & ~np.array([fan.cut for fan in fans])[second]
    heights: Float64[ndarray, "2 p"] = np.maximum(np.stack([angle[first] * along_a, angle[second] * along_b]), 1e-3)
    misfit: Float64[ndarray, "p"] = np.where(whole, np.abs(np.log(heights[0] / heights[1])), 0.5 * np.log(MAX_SIZE_RATIO))
    look_gap: Float64[ndarray, "p"] = np.zeros(len(first)) if looks is None else 1.0 - (looks[first] * looks[second]).sum(axis=1).astype(np.float64)
    ahead: Bool[ndarray, "p"] = np.minimum(along_a, along_b) >= MIN_DEPTH_M
    near: Bool[ndarray, "p"] = np.linalg.norm(origins[first] + along_a[:, None] * a - points, axis=1) <= max_distance_m
    fits: Bool[ndarray, "p"] = ahead & near & (misfit <= np.log(MAX_SIZE_RATIO))
    distances: Float64[ndarray, "p n"] = _distances_m(points[fits], origins, directions)
    misfit = misfit[fits] + look_gap[fits]
    distances[distances > max_distance_m] = np.inf

    n_cameras: int = int(camera_of.max()) + 1
    free: Bool[ndarray, "n"] = np.ones(len(fans), dtype=bool)
    groups: list[RayGroup] = []
    while len(distances):
        # Per proposal and camera, the nearest free box.
        nearest: Int64[ndarray, "p c"] = np.zeros((len(distances), n_cameras), dtype=np.int64)
        reach: Float64[ndarray, "p c"] = np.full((len(distances), n_cameras), np.inf)
        for camera in range(n_cameras):
            boxes: Int64[ndarray, "b"] = np.flatnonzero((camera_of == camera) & free)
            if len(boxes):
                nearest[:, camera] = boxes[distances[:, boxes].argmin(axis=1)]
                reach[:, camera] = distances[:, boxes].min(axis=1)
        joined: Bool[ndarray, "p c"] = np.isfinite(reach)
        count: Int64[ndarray, "p"] = joined.sum(axis=1)
        mean: Float64[ndarray, "p"] = np.where(joined, reach, 0.0).sum(axis=1) / np.maximum(count, 1) + max_distance_m * misfit
        best: int = int(np.lexsort((mean, -count))[0])
        if count[best] < 2:
            break
        members: list[int] = sorted(nearest[best, joined[best]].tolist())
        groups.append(RayGroup(rows=tuple(members), position=meeting_point([fans[row] for row in members])))
        free[members] = False
    return groups + [RayGroup(rows=(row,), position=None) for row in np.flatnonzero(free).tolist()]
