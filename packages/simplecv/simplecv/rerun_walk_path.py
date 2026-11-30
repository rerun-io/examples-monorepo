"""A run's walk path under ``/world/runs/<run>``, in dataforge's names; slam-rs, colsfm and dataforge all write it here.

- ``<run>/trail``: one row per camera frame on ``video_time``, stamped at the frame's last pose, its strip every pose since
  the previous row's last pose (the first row starts with a zero-length step), so a view's cursor window over the trail
  draws the full track while holding no more rows than video frames. A track no faster than the camera keeps one
  two-point row per pose, as before. Rows, not points, are what a window costs: a 1 kHz trail of one row per pose put
  9,200 rows in a 10 s window and took 34 ms of every viewer frame (``trail_row_ends``; dataforge's ``schema.trail_path``).
- ``<run>/trajectory``: the whole path as one row at a given stamp, usually the last pose, so no whole path stands over a
  cursor halfway through a clip, through the trail's poses: one per camera frame (``path_indices``; dataforge's
  ``schema.trajectory_path``).
- ``<run>/endpoints/start`` (a dot and a ring, static) and ``<run>/endpoints/end`` (a dot, from the given stamp on).

The walk gradient (``walk_colors``) runs green at the first pose through yellow to red at the last. Every stroke width is
in ui points: a walk can be hundreds of metres long, so a metric width is invisible in an overview of all of it.

Only numpy and rerun here: dataforge depends on simplecv, not back, so its leaf names are restated and a test in each
consumer pins them.
"""

import colorsys
from typing import Final

import numpy as np
import rerun as rr
from jaxtyping import Float64, Int64, UInt8
from numpy import ndarray

TRAIL: Final[str] = "trail"
"""The per-frame trail under a run (dataforge's ``schema.trail_path``)."""
TRAJECTORY: Final[str] = "trajectory"
"""The whole path under a run (dataforge's ``schema.trajectory_path``)."""
ENDPOINTS: Final[str] = "endpoints"
"""The start and end dots under a run."""
TIMELINE: Final[str] = "video_time"
"""The base video's timeline every row is on."""
WALK_GO_HUE: Final[float] = 120.0
"""Hue of a path at its first pose: green."""
WALK_STOP_HUE: Final[float] = 0.0
"""Hue of a path at its last pose: red, through yellow and orange (HSV, so no muddy brown between)."""
WALK_SATURATION: Final[float] = 0.85
"""Saturation of the walk gradient."""
PATH_RADIUS_UI: Final[float] = 2.0
"""Stroke of a path, ui points."""
ENDPOINT_RADIUS_UI: Final[float] = 9.0
"""Radius of the start and end dots, ui points."""
START_RING_M: Final[float] = 0.25
"""Radius of the ring around the start dot, metres: a walk that passes its start again keeps the start readable."""
START_RING_RADIUS_UI: Final[float] = 2.5
"""Stroke of the ring, ui points."""
RING_POINTS: Final[int] = 49
"""Points on the ring (the first repeated last)."""
TRAIL_RATE_TOLERANCE: Final[float] = 0.05
"""How much faster than the camera a track may run and still keep one row per pose: clock drift and jitter between two
streams at the same nominal rate, not a faster sensor."""
TRAIL_FALLBACK_PERIOD_NS: Final[int] = 33_333_333
"""Spacing of a trail's rows when the caller has no camera frame times: 30 rows a second from the first pose."""


def walk_colors(t_ns: Int64[ndarray, " n"], first_ns: int, last_ns: int) -> UInt8[ndarray, "n 3"]:
    """The walk gradient at each stamp: green at ``first_ns``, through yellow, to red at ``last_ns``."""
    fraction: Float64[ndarray, " n"] = np.clip((t_ns - first_ns) / max(last_ns - first_ns, 1), 0.0, 1.0)
    rgb: list[tuple[float, float, float]] = [colorsys.hsv_to_rgb((WALK_GO_HUE + (WALK_STOP_HUE - WALK_GO_HUE) * f) / 360.0, WALK_SATURATION, 1.0) for f in fraction]
    return np.round(np.asarray(rgb, dtype=np.float64).reshape(-1, 3) * 255.0).astype(np.uint8)


def segments(positions: Float64[ndarray, "n 3"]) -> Float64[ndarray, "s 2 3"]:
    """Consecutive positions as two-point segments (``n - 1`` of them)."""
    return np.stack([positions[:-1], positions[1:]], axis=1)


def path_indices(t_ns: Int64[ndarray, " n"], frame_times_ns: Int64[ndarray, " f"] | None) -> Int64[ndarray, " k"]:
    """The poses a whole path keeps: the first, then each trail row's last (``trail_row_ends``), so one per camera frame.

    The trail's rule, so the two views of one track agree point for point: a track no faster than the camera keeps
    every pose, however long, and a faster one keeps a pose per frame. A path's cost is its point count (733,691 points
    of an MSD session's 1 kHz gt took 3.4 ms of every viewer frame over two 3D views; a point per frame, about 0.1 ms),
    and a frame is as much detail as the video shows; a fixed point budget would instead thin a long walk and cut its
    corners.
    """
    return np.unique(np.append(0, trail_row_ends(t_ns, frame_times_ns))) if len(t_ns) else np.zeros(0, dtype=np.int64)


def _at(timeline: str, t_ns: Int64[ndarray, " n"]) -> list[rr.TimeColumn]:
    return [rr.TimeColumn(timeline, duration=t_ns.astype("timedelta64[ns]"))]


def trail_row_ends(t_ns: Int64[ndarray, " n"], frame_times_ns: Int64[ndarray, " f"] | None) -> Int64[ndarray, " r"]:
    """The last pose of each trail row: one row per camera frame, holding the poses after the previous frame up to this one.

    A pose at a frame's own time belongs to that frame; the poses after the last frame close one more row; a frame with no
    pose gets no row. A track no faster than the camera (median intervals, within ``TRAIL_RATE_TOLERANCE``) keeps one row
    per pose: it is already at the camera's rate, and grouping it would only merge the odd pair of poses its clock jitter
    puts in one frame. A single frame has no rate to compare against and only splits the track at it.

    Args:
        t_ns: Pose times, ascending.
        frame_times_ns: Camera frame times, ascending, on the same timeline; ``None`` stands in a frame every
            ``TRAIL_FALLBACK_PERIOD_NS`` from the first pose.

    Returns:
        Indices into ``t_ns``, ascending; the last is always the last pose.
    """
    every_pose: Int64[ndarray, " n"] = np.arange(len(t_ns), dtype=np.int64)
    if len(t_ns) < 2:
        return every_pose
    if frame_times_ns is None:
        frame_times_ns = np.arange(t_ns[0], t_ns[-1] + TRAIL_FALLBACK_PERIOD_NS, TRAIL_FALLBACK_PERIOD_NS, dtype=np.int64)
    if len(frame_times_ns) >= 2 and (1.0 + TRAIL_RATE_TOLERANCE) * np.median(np.diff(t_ns)) >= np.median(np.diff(frame_times_ns)):
        return every_pose
    frame_of_pose: Int64[ndarray, " n"] = np.searchsorted(frame_times_ns, t_ns, side="left").astype(np.int64)
    return np.flatnonzero(np.append(frame_of_pose[1:] != frame_of_pose[:-1], True)).astype(np.int64)


def send_trail(
    entity: str,
    t_ns: Int64[ndarray, " n"],
    positions: Float64[ndarray, "n 3"],
    colors: UInt8[ndarray, "n 3"] | tuple[int, int, int],
    *,
    frame_times_ns: Int64[ndarray, " f"] | None = None,
    timeline: str = TIMELINE,
    radius_ui: float = PATH_RADIUS_UI,
    recording: rr.RecordingStream | None = None,
) -> None:
    """Send a trail at ``entity``: one row per camera frame (``trail_row_ends``), stamped at its last pose, whose strip
    runs from the previous row's last pose through every pose of the row (the first row starts with a zero-length step
    at the first pose), in the colour of its last pose, or in one colour for every row (static, with the ui-point radius)."""
    flat: bool = isinstance(colors, tuple)
    if len(t_ns):
        ends: Int64[ndarray, " r"] = trail_row_ends(t_ns, frame_times_ns)
        starts: Int64[ndarray, " r"] = np.append(0, ends[:-1])
        strips: list[Float64[ndarray, "p 3"]] = [positions[start : end + 1] for start, end in zip(starts, ends, strict=True)]
        strips[0] = np.concatenate([positions[:1], strips[0]])
        columns = rr.LineStrips3D.columns(strips=strips, colors=None if flat else colors[ends]).partition([1] * len(strips))
        rr.send_columns(entity, indexes=_at(timeline, t_ns[ends]), columns=columns, recording=recording)
    rr.log(entity, rr.LineStrips3D.from_fields(colors=colors if flat else None, radii=rr.Radius.ui_points(radius_ui)), static=True, recording=recording)


def send_trajectory(
    entity: str,
    t_ns: Int64[ndarray, " n"],
    positions: Float64[ndarray, "n 3"],
    colors: UInt8[ndarray, "n 3"] | tuple[int, int, int],
    *,
    frame_times_ns: Int64[ndarray, " f"] | None = None,
    timeline: str = TIMELINE,
    radius_ui: float = PATH_RADIUS_UI,
    recording: rr.RecordingStream | None = None,
) -> None:
    """Send the whole path at ``entity`` as one row at the last pose, through one pose per camera frame
    (``path_indices``), each segment in the colour of its later pose, or in one colour (static, with the ui-point radius)."""
    flat: bool = isinstance(colors, tuple)
    kept: Int64[ndarray, " k"] = path_indices(t_ns, frame_times_ns)
    strips = rr.LineStrips3D.columns(strips=list(segments(positions[kept])), colors=None if flat else colors[kept[1:]])
    rr.send_columns(entity, indexes=_at(timeline, t_ns[-1:]), columns=strips.partition([len(kept) - 1]), recording=recording)
    rr.log(entity, rr.LineStrips3D.from_fields(colors=colors if flat else None, radii=rr.Radius.ui_points(radius_ui)), static=True, recording=recording)


def send_endpoints(
    entity: str,
    at_ns: int,
    start: Float64[ndarray, " 3"],
    end: Float64[ndarray, " 3"],
    colors: tuple[UInt8[ndarray, " 3"], UInt8[ndarray, " 3"]],
    *,
    timeline: str = TIMELINE,
    recording: rr.RecordingStream | None = None,
) -> None:
    """Send ``<entity>/start``, a dot, and ``<entity>/start_ring``, a ring around it (static: where the walk began shows
    from the first frame), and ``<entity>/end``, a dot at ``at_ns`` (from then on)."""
    radius = rr.Radius.ui_points(ENDPOINT_RADIUS_UI)
    rr.log(f"{entity}/start", rr.Points3D([start], colors=[colors[0]], radii=radius, labels=["start"], show_labels=True), static=True, recording=recording)
    angles: Float64[ndarray, " k"] = np.linspace(0.0, 2.0 * np.pi, RING_POINTS)
    ring: Float64[ndarray, "k 3"] = start + START_RING_M * np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1)
    rr.log(f"{entity}/start_ring", rr.LineStrips3D([ring], colors=[colors[0]], radii=rr.Radius.ui_points(START_RING_RADIUS_UI)), static=True, recording=recording)
    columns = rr.Points3D.columns(positions=[end], colors=[colors[1]])
    rr.send_columns(f"{entity}/end", indexes=_at(timeline, np.array([at_ns], dtype=np.int64)), columns=columns, recording=recording)
    rr.log(f"{entity}/end", rr.Points3D.from_fields(radii=radius, labels=["end"], show_labels=True), static=True, recording=recording)


def send_walk_path(
    run: str,
    t_ns: Int64[ndarray, " n"],
    positions: Float64[ndarray, "n 3"],
    color: tuple[int, int, int] | None = None,
    *,
    timeline: str = TIMELINE,
    radius_ui: float = PATH_RADIUS_UI,
    recording: rr.RecordingStream | None = None,
) -> None:
    """Send a run's whole walk path under ``run``: the trail, the trajectory and the end dot at the last pose, and the
    start dot and ring; in the walk gradient, or in one ``color``. Nothing with fewer than two poses."""
    if len(t_ns) < 2:
        return
    gradient: UInt8[ndarray, "n 3"] = walk_colors(t_ns, int(t_ns[0]), int(t_ns[-1])) if color is None else np.tile(np.asarray(color, dtype=np.uint8), (len(t_ns), 1))
    path_colors: UInt8[ndarray, "n 3"] | tuple[int, int, int] = gradient if color is None else color
    send_trail(f"{run}/{TRAIL}", t_ns, positions, path_colors, timeline=timeline, radius_ui=radius_ui, recording=recording)
    send_trajectory(f"{run}/{TRAJECTORY}", t_ns, positions, path_colors, timeline=timeline, radius_ui=radius_ui, recording=recording)
    send_endpoints(f"{run}/{ENDPOINTS}", int(t_ns[-1]), positions[0], positions[-1], (gradient[0], gradient[-1]), timeline=timeline, recording=recording)
