"""Shared camera-following Rerun blueprints for every slam-rs viewer entry point.

One source of truth for the `exoego:v2` entity paths, chase-camera orbital eye (`dataforge.blueprints.chase_eye_controls`
geometry), Z-up ground grid, and sliding trail window used across:

- iPad `SlamViewer` (Live `slam-rs`, Live `+ ARKit`, and Catalog/Replay via ``slam_viewer_blueprint``),
- Python `slam-rs replay` / `robocap_probe` (via ``chase_eye_controls`` and ``ground_grid`` in ``slam_rs.vio_log``),
- External SLAM viewers such as K1 (`booster-k1-rerun`) that import ``slam_rs.blueprint`` from the core `slam-rs` package.

Depends only on ``rerun-sdk`` (no ``dataforge`` runtime dependency) so the core ``slam-rs`` package works identically on
Linux, macOS, and external consumer repos. Parity with ``dataforge.blueprints`` and ``dataforge.schema`` is enforced by
``tests/test_blueprint.py``. Note that Rust ``re_sdk`` 0.46 does not expose ``EyeControls3D`` or ``LineGrid3D`` on
``Spatial3DView``, so Rust viewers (iPad, RoboCap, K1) consume ``.rbl`` files generated from this module.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import rerun as rr
import rerun.blueprint as rrb
from rerun.blueprint.api import VisualizerLike
from rerun.encodings import EntityPathLike

type ViewOverride = VisualizerLike | Iterable[VisualizerLike]
"""One entity's override in a 3D view (matches ``dataforge.blueprints.ViewOverride``)."""

APPLICATION_ID: str = "ipad-live"
"""Application id shared by iPad live layers and catalog runs so the blueprint applies to every recording."""
TIMELINE: str = "video_time"
"""Primary elapsed-seconds timeline across all ``exoego:v2`` recordings (matches ``dataforge.schema.TIMELINE``)."""
RIG: str = "/world/rig_00"
"""Primary rig root in ``exoego:v2``."""
CAMERA: str = f"{RIG}/cam_00"
"""Primary camera entity under ``RIG``."""
PINHOLE: str = f"{CAMERA}/pinhole"
"""Primary camera pinhole entity under ``CAMERA``."""
TRACKS: str = f"{PINHOLE}/tracks"
"""2D tracked keypoints overlaid on the camera pane (excluded from the 3D frustum view)."""
KEYPOINTS: str = f"{PINHOLE}/keypoints"
"""2D keypoints path used by Python ``slam_rs.vio_log`` (excluded from the 3D frustum view)."""
IMU: str = f"{RIG}/imu_00"
"""Primary IMU entity under ``RIG``."""
SLAM_RUN: str = "/world/runs/slam_rs"
"""Canonical ``slam-rs`` run root in ``exoego:v2``."""
SLAM_TRAIL: str = f"{SLAM_RUN}/trail"
"""Per-step sliding trail logged by live and catalog ``slam-rs`` runs."""
SLAM_TRAJECTORY: str = f"{SLAM_RUN}/trajectory"
"""Full static/accumulated trajectory logged by live and catalog ``slam-rs`` runs."""
RIG_TRAIL: str = "/world/runs/rig_00/trail"
"""Optional device-pose trail (e.g. ARKit) whose blueprint overrides stay inert when absent."""

TRAIL_WINDOW_S: float = 1.5
"""Short sliding trail window (s) so the tracked trail's bounding box stays near the camera pinhole at walking speed."""
TRAIL_RADIUS_UI_POINTS: float = 2.5
"""Stroke of a trail in screen space (matches ``dataforge.blueprints.TRAIL_RADIUS_UI_POINTS``)."""
DIM_TRAJECTORY_COLOR: tuple[int, int, int] = (90, 110, 140)
"""Cool desaturated slate for the full path behind the bright trail (matches ``dataforge.blueprints.DIM_TRAJECTORY_COLOR``)."""
TRAJECTORY_RADIUS_UI_POINTS: float = 1.0
"""Stroke of the thin full path in screen space (matches ``dataforge.blueprints.DIM_TRAJECTORY_RADIUS_UI_POINTS``)."""
CHASE_DISTANCE_M: float = 2.5
"""Orbital follow distance (m) behind/above the tracked trail (a ``dataforge.blueprints.ChaseEye`` at this distance; ``test_blueprint`` checks the eye)."""
CHASE_RISE: float = 0.6
"""Eye elevation ratio (matches ``dataforge.blueprints.CHASE_RISE``): looks down at ~31 degrees."""
FLOOR_M: float = -1.2
"""Default Z-up floor grid height (m) below the starting camera."""


def trail_window(window_s: float = TRAIL_WINDOW_S, *, timeline: str = TIMELINE) -> rrb.VisibleTimeRanges:
    """Sliding cursor-relative window of ``window_s`` seconds ending at the playback cursor."""
    return rrb.VisibleTimeRanges(
        [
            rrb.VisibleTimeRange(
                timeline,
                start=rrb.TimeRangeBoundary.cursor_relative(seconds=-window_s),
                end=rrb.TimeRangeBoundary.cursor_relative(),
            )
        ]
    )


def chase_eye_controls(
    tracking_entity: str = SLAM_TRAIL,
    *,
    distance_m: float = CHASE_DISTANCE_M,
    rise: float = CHASE_RISE,
) -> rrb.EyeControls3D:
    """Orbital eye that follows ``tracking_entity`` over a Z-up world (``dataforge.blueprints.chase_eye_controls``).

    Tracking the sliding trail (not the transform-only rig node or the pinhole projection) matches every ``dataforge``
    rig/SLAM blueprint: an orbital eye tracks an entity via its bounding box, so tracking the last ``TRAIL_WINDOW_S``
    of motion keeps the camera frustum, trail, and nearby landmarks framed without snapping into first-person pinhole
    projection or staying fixed at the world origin.
    """
    return rrb.EyeControls3D(
        kind=rrb.Eye3DKind.Orbital,
        tracking_entity=tracking_entity,
        position=[0.0, -distance_m, distance_m * rise],
        look_target=[0.0, 0.0, 0.0],
        eye_up=[0.0, 0.0, 1.0],
    )


def ground_grid(*, floor_m: float = FLOOR_M) -> rrb.archetypes.LineGrid3D:
    """Horizontal XY ground grid at ``floor_m`` for a Z-up world."""
    return rrb.archetypes.LineGrid3D(visible=True, plane=rr.components.Plane3D.XY.with_distance(floor_m))


def trail_overrides(
    runs: Sequence[str] = ("slam_rs", "rig_00"),
    *,
    window_s: float = TRAIL_WINDOW_S,
    timeline: str = TIMELINE,
) -> dict[EntityPathLike, ViewOverride]:
    """Per-run trail (sliding window) and full trajectory overrides; missing runs stay inert."""
    overrides: dict[EntityPathLike, ViewOverride] = {}
    for run in runs:
        overrides[f"/world/runs/{run}/trail"] = [
            trail_window(window_s, timeline=timeline),
            rr.LineStrips3D.from_fields(radii=rr.Radius.ui_points(TRAIL_RADIUS_UI_POINTS)),
        ]
        overrides[f"/world/runs/{run}/trajectory"] = [
            rr.LineStrips3D.from_fields(
                colors=DIM_TRAJECTORY_COLOR,
                radii=rr.Radius.ui_points(TRAJECTORY_RADIUS_UI_POINTS),
            ),
        ]
    return overrides


def slam_world_view(
    *,
    name: str = "World (following camera)",
    contents: Sequence[str] = ("$origin/**", f"- {IMU}/**", f"- {TRACKS}/**", f"- {KEYPOINTS}/**"),
    tracking_entity: str = SLAM_TRAIL,
    distance_m: float = CHASE_DISTANCE_M,
    rise: float = CHASE_RISE,
    floor_m: float = FLOOR_M,
    runs: Sequence[str] = ("slam_rs", "rig_00"),
    window_s: float = TRAIL_WINDOW_S,
    extra_overrides: Mapping[EntityPathLike, ViewOverride] | None = None,
    background: rrb.Background | None = None,
) -> rrb.Spatial3DView:
    """Shared camera-following 3D world view on ``exoego:v2`` paths."""
    overrides: dict[EntityPathLike, ViewOverride] = trail_overrides(runs, window_s=window_s)
    if extra_overrides:
        overrides.update(extra_overrides)
    return rrb.Spatial3DView(
        name=name,
        origin="/world",
        contents=list(contents),
        background=background,
        line_grid=ground_grid(floor_m=floor_m),
        eye_controls=chase_eye_controls(tracking_entity, distance_m=distance_m, rise=rise),
        overrides=overrides,
    )


def camera_pane(pinhole: str = PINHOLE, *, name: str = "Camera (tracked keypoints)") -> rrb.Spatial2DView:
    """2D camera view rooted at ``pinhole`` showing the image/video and overlaid keypoints."""
    return rrb.Spatial2DView(name=name, origin=pinhole, contents=[f"{pinhole}/**"])


def imu_row(imu: str = IMU) -> rrb.Horizontal:
    """Side-by-side gyroscope and accelerometer time-series row with legends visible (matches ``dataforge.blueprints.sensor_plot``)."""
    return rrb.Horizontal(
        rrb.TimeSeriesView(name="Gyroscope", origin=imu, contents=f"{imu}/gyro", plot_legend=rrb.PlotLegend(visible=True)),
        rrb.TimeSeriesView(name="Accelerometer", origin=imu, contents=f"{imu}/accel", plot_legend=rrb.PlotLegend(visible=True)),
    )


def slam_viewer_blueprint(*, portrait: bool) -> rrb.Blueprint:
    """Unified SlamViewer layout shared by Live (`slam-rs`, `+ ARKit`) and Catalog/Replay modes."""
    world: rrb.Spatial3DView = slam_world_view()
    camera: rrb.Spatial2DView = camera_pane()
    imu: rrb.Horizontal = imu_row()
    body: rrb.Vertical
    if portrait:
        body = rrb.Vertical(world, camera, imu, row_shares=[5, 4, 2])
    else:
        body = rrb.Vertical(
            rrb.Horizontal(world, camera, column_shares=[3, 2]),
            imu,
            row_shares=[4, 1],
        )
    return rrb.Blueprint(
        body,
        rrb.TimePanel(timeline=TIMELINE, state="collapsed"),
        rrb.BlueprintPanel(state="hidden"),
        rrb.SelectionPanel(state="hidden"),
        auto_layout=False,
        auto_views=False,
    )
