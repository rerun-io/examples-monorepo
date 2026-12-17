"""The blueprint pieces every dataforge dataset builds its layout out of.

A capture rig's viewer layout is the same shape whatever device recorded it: the
world in two 3D views beside a grid of camera panes, over a row of sensor plots.
The Overview shows the whole path thin and dim with its last seconds bright; the Now
view chases the trail from behind and above at a fixed world angle. Only the panes,
the plots, the world up axis and the run source of the derived trajectory change, so
those are the arguments and everything else lives here once (trails plan, 2026-12-01).

The overrides name entities a base-only recording does not have. That is
deliberate: an override on a missing entity is inert, so the layout is already
right the moment a pose or ground-truth layer stacks onto the same segment.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeAlias

import rerun as rr
import rerun.blueprint as rrb
from rerun.blueprint.api import VisualizerLike
from rerun.encodings import EntityPathLike
from simplecv.rerun_eye_controls import eye_controls_from_pose as eye_controls_from_pose
from simplecv.rerun_eye_controls import follow_eye_controls
from simplecv.rerun_follow_frame import FOLLOW_FORWARD, FOLLOW_UP

from dataforge import schema
from dataforge.world_up import WorldUpAxis, unit_vector
from dataforge.writing import blueprint_views, view_rules

TRAIL_WINDOW_S: float = 10.0
"""How far back of the cursor the Overview's bright trail (and a worn dataset's scene trail) reaches, in seconds."""
NOW_TRAIL_S: float = 5.0
"""How far back of the cursor the segment view's Now (chase) view draws the trail."""
CARD_TRAIL_S: float = 4.0
"""How far back of the cursor a table card draws the trail: about 4-5 m at walking speed, which a chase eye keeps in frame."""
TRAIL_RADIUS_UI_POINTS: float = 2.5
"""Stroke of a trail in every view, in ui points (screen space, the same at any zoom)."""
DIM_TRAJECTORY_COLOR: tuple[int, int, int] = (90, 110, 140)
"""Tint the Overview repaints the full path in: cool and desaturated, so it sits behind the trail."""
DIM_TRAJECTORY_RADIUS_UI_POINTS: float = 1.0
"""How thin the Overview draws the full path, in ui points."""
CHASE_RISE: float = 0.6
"""The chase eye's height over its distance behind the trail: it looks down at about 31 degrees."""
CAMERA_GRID_COLUMNS: int = 2
"""Columns in the synchronized-camera grid; two keeps a stereo pair side by side."""
RIG_COLUMN_SHARES: tuple[int, int] = (3, 2)
"""Width split between the 3D column and the camera grid."""
PLOT_ROW_SHARES: tuple[int, int] = (3, 1)
"""Height split between the views and the sensor plots."""
EXOEGO_SHARES: tuple[int, int] = (4, 1)
"""Split of the exo/ego layout, both ways: 3D view to ego column, and everything above to the exo strip."""
INSTRUCTION_SHARES: tuple[int, int] = (5, 1)
"""Height split between the 3D view and the instruction strip under it."""
EXO_PANES_PER_TAB: int = 9
"""Most exo panes one strip shows; a larger rig continues in further tabs, filled in order."""

SMALL_SCREEN_ROW_SHARES: tuple[int, int, int] = (3, 3, 3)
"""Height split of a phone in portrait: Now, the first camera, the tabs."""
TABLET_PORTRAIT_ROW_SHARES: tuple[int, int, int] = (3, 4, 1)
"""Height split of a tablet in portrait: Now, the camera grid, the sensor plots."""


class ScreenShape(StrEnum):
    """The screen a single-rig layout is arranged for (``rig_blueprint(shape=...)``).

    A recording and a live stream carry ``DESKTOP``; a client that knows its screen opens the matching variant. The values
    name the variant files, and ``scripts/ios/ScreenShape.swift`` (the iOS apps' selector) spells them the same way.
    ``TABLET_LANDSCAPE`` is the desktop arrangement on purpose: a landscape tablet is as wide as a laptop; it keeps its own
    name so a tablet layout can diverge later without touching the apps.
    """

    DESKTOP = "desktop"
    TABLET_LANDSCAPE = "tablet-landscape"
    TABLET_PORTRAIT = "tablet-portrait"
    PHONE_PORTRAIT = "phone-portrait"
    PHONE_LANDSCAPE = "phone-landscape"


ViewOverride: TypeAlias = VisualizerLike | Iterable[VisualizerLike]
"""One entity's override in a view: a time range, a visibility, archetype fields, or a list of them (rerun's own type)."""


@dataclass(frozen=True, slots=True)
class ChaseEye:
    """How a rig dataset's chase views look at its device: from behind and above, at a fixed world angle."""

    world_up: WorldUpAxis
    """The world's up axis, as the base layer's root ``ViewCoordinates`` states it."""
    distance_m: float
    """How far the eye sits from the trail it tracks; the viewer refits it to the trail's size when tracking starts."""
    floor_m: float = 0.0
    """Height of the floor along ``world_up``, where the ground grid lies; 0 for a world whose origin is on the floor."""

    @property
    def up(self) -> tuple[float, float, float]:
        """``world_up`` as a unit vector."""
        return unit_vector(self.world_up)


@dataclass(frozen=True, slots=True)
class FollowChase:
    """A chase view that rides a run's level follow frame (``schema.follow_path``, written by the ``trail`` layer or
    slam-rs): it turns with the device's heading and keeps the horizon level.

    For a device that turns more than it walks (a handheld scan): ``ChaseEye``'s ``tracking_entity`` moves the eye with
    the trail's position only, so it stays aimed at one wall while the device pans. The eye is fixed in the follow frame
    (x = heading, z = up, ``simplecv.rerun_follow_frame``), which is why this type builds it instead of taking one."""

    world_up: WorldUpAxis
    """The world's up axis, for the ground grid of the views that stay rooted at the world (the Overview)."""
    back_m: float
    """Distance behind the device, along its heading."""
    up_m: float
    """Height above the device."""
    ahead_m: float
    """Distance in front of the device that the eye aims at."""
    floor_m: float = 0.0
    """Height of the floor along ``world_up``, for the world-rooted views' ground grid."""
    aim_down_m: float = 0.0
    """How far below the device the aim point sits."""
    side_m: float = 0.0
    """Offset to the device's right, for a three-quarter view."""

    @property
    def up(self) -> tuple[float, float, float]:
        """``world_up`` as a unit vector."""
        return unit_vector(self.world_up)

    @property
    def eye(self) -> rrb.EyeControls3D:
        """The orbital eye, in the follow frame."""
        return follow_eye_controls(
            FOLLOW_FORWARD, FOLLOW_UP, back_m=self.back_m, up_m=self.up_m, ahead_m=self.ahead_m, aim_down_m=self.aim_down_m, side_m=self.side_m
        )


Chase: TypeAlias = ChaseEye | FollowChase
"""How a chase view looks at the device: from a fixed world angle, or riding its level follow frame."""


@dataclass(frozen=True, slots=True)
class ChaseFields:
    """The parts of a chase view that depend on the kind of chase."""

    origin: str
    """The view's origin: the world, or the run's follow frame."""
    line_grid: rrb.archetypes.LineGrid3D | bool
    """The ground grid; none in a follow view, where it would lie on the follow frame's plane, not the floor."""
    eye: rrb.EyeControls3D
    """The eye, in the origin's frame."""


def chase_fields(chase: Chase, run_source: str) -> ChaseFields:
    """Origin, grid and eye of a chase view of ``run_source``: the one place that decides what each kind of chase means."""
    if isinstance(chase, FollowChase):
        return ChaseFields(schema.follow_path(run_source), False, chase.eye)
    return ChaseFields("/", ground_grid(chase), chase_eye_controls(chase, run_source))


BACK_AXIS: dict[str, tuple[float, float, float]] = {"x": (0.0, -1.0, 0.0), "y": (0.0, 0.0, 1.0), "z": (0.0, -1.0, 0.0)}
"""A horizontal world axis to sit behind, per up axis (the direction only; nothing in the data has a "forward")."""


def chase_eye_controls(chase: ChaseEye, source: str) -> rrb.EyeControls3D:
    """The eye of a world-rooted chase view: it tracks ``source``'s trail at a fixed world direction, from behind and above.

    Tracking the trail, not the rig: an orbital eye tracks an entity through its bounding box, and a rig node holds only a
    transform (no box), so tracking it leaves the eye at the world origin. The trail's box is the last few seconds of
    motion, so the eye stays on them at any scale, from a head (cm) to a drone (tens of m).
    """
    up: tuple[float, float, float] = chase.up
    back: tuple[float, float, float] = BACK_AXIS[chase.world_up[-1]]
    return rrb.EyeControls3D(
        kind=rrb.Eye3DKind.Orbital,
        tracking_entity=schema.trail_path(source),
        position=[chase.distance_m * (b + CHASE_RISE * u) for b, u in zip(back, up, strict=True)],
        look_target=[0.0, 0.0, 0.0],
        eye_up=list(up),
    )


def ground_grid(chase: Chase) -> rrb.archetypes.LineGrid3D:
    """The ground grid of a world-rooted view: on the plane normal to the world's up axis, at the floor height (a y-up
    world such as MSD, 7-Scenes or KITTI draws it on z-x, not on the default x-y wall)."""
    return rrb.archetypes.LineGrid3D(visible=True, plane=rr.encodings.Plane3D(chase.up, chase.floor_m))


def trail_style(window_s: float, color: tuple[int, int, int] | None = None) -> list[VisualizerLike]:
    """A trail shown through the last ``window_s`` before the cursor, at the shared stroke; ``color`` overrides the layer's."""
    return [cursor_window(window_s), rr.LineStrips3D.from_fields(radii=rr.Radius.ui_points(TRAIL_RADIUS_UI_POINTS), colors=color)]


def time_panel(timeline: str = schema.TIMELINE) -> rrb.TimePanel:
    """The time panel of every dataforge blueprint: on ``video_time`` (GSI: ``capture_time``, the clock of its videos),
    collapsed to the timeline bar (no streams tree).

    Every ``rrb.Blueprint`` in dataforge passes this, so the rule holds for a dataset that does not exist yet
    (``test_blueprints`` checks it). An explicit TimePanel is not collapsed by ``collapse_panels``, so it states its own
    state; a blueprint without one gets the viewer's expanded default.
    """
    return rrb.TimePanel(timeline=timeline, state="collapsed")


def camera_view(
    name: str,
    rig: int,
    cam: int,
    *,
    contents: list[str] | None = None,
    overrides: Mapping[EntityPathLike, ViewOverride] | None = None,
    visual_bounds: rrb.VisualBounds2D | None = None,
) -> rrb.Spatial2DView:
    """One camera's 2D pane.

    The origin is the ``pinhole`` node, not the camera node, so the pane *is*
    that camera's projection and anything logged beneath it (the video, later a
    keypoint overlay) lands in the same image space.

    Args:
        name: Pane label, whatever the dataset calls the stream.
        rig: Rig index the camera hangs off.
        cam: Camera index within the rig.
        contents: Optional entity filters; defaults to the camera subtree.
        overrides: Optional per-entity behaviour, e.g. a layer hidden by default.
        visual_bounds: The image rectangle, for a pane whose contents report no 2D bounds (a mask).

    Returns:
        The pane every dataset's camera grid is built from.
    """
    return rrb.Spatial2DView(
        name=name,
        origin=schema.pinhole_path(rig, cam),
        contents=contents if contents is not None else f"{schema.pinhole_path(rig, cam)}/**",
        overrides=overrides,
        visual_bounds=visual_bounds,
    )


def sensor_plot(name: str, origin: str, contents: str) -> rrb.TimeSeriesView:
    """One sensor channel's plot pane, with the legend visible.

    The legend is on because the channels are three unlabelled scalars each;
    without it a reader cannot tell the axes apart.

    Args:
        name: Pane label (``"Gyroscope"``, ``"Magnetometer"``, …).
        origin: Sensor node the pane is rooted at.
        contents: Channel entity to plot beneath it.

    Returns:
        The plot pane the bottom row of a rig layout is built from.
    """
    return rrb.TimeSeriesView(name=name, origin=origin, contents=contents, plot_legend=rrb.PlotLegend(visible=True))


def imu_plots(rig: int, imu: int) -> list[rrb.TimeSeriesView]:
    """One IMU's two plot panes, gyroscope then accelerometer, as every rig layout's bottom row starts."""
    return [
        sensor_plot("Gyroscope", schema.imu_path(rig, imu), schema.gyro_path(rig, imu)),
        sensor_plot("Accelerometer", schema.imu_path(rig, imu), schema.accel_path(rig, imu)),
    ]


def headset_eye_controls(forward: tuple[float, float, float], up: tuple[float, float, float]) -> rrb.EyeControls3D:
    """Three-quarter over-the-shoulder eye for a 3D view whose origin rides a moving headset.

    It rides the headset and aims below it at the hands, so a card or a scene view keeps the
    headset cameras and the hands in shot however far the wearer walks.

    Args:
        forward: Where the headset looks, in the view origin's frame (a camera's optical axis); unit length.
        up: The headset's up, in the view origin's frame (the camera's shown image up); unit length.
    """
    return follow_eye_controls(forward, up, back_m=0.4, up_m=0.45, ahead_m=0.5, aim_down_m=0.4, side_m=0.15)


def cursor_window(start_s: float | None) -> rrb.VisibleTimeRanges:
    """A visible time range from ``start_s`` before the cursor (None: the start of the recording) to the cursor, on
    ``video_time`` and on the preview layer's ``preview_time`` (a view uses the range of the timeline it plays).

    What makes data logged once at its own time accumulate in a 3D view: a path drawn a segment a pose, or a cloud logged
    a keyframe at a time. A bounded start keeps the query small on a long clip.
    """
    start: rrb.TimeRangeBoundary = rrb.TimeRangeBoundary.infinite() if start_s is None else rrb.TimeRangeBoundary.cursor_relative(seconds=-start_s)
    return rrb.VisibleTimeRanges(
        [rrb.VisibleTimeRange(timeline, start=start, end=rrb.TimeRangeBoundary.cursor_relative()) for timeline in (schema.TIMELINE, schema.PREVIEW_TIMELINE)]
    )


def video_exclusions(slots: Iterable[tuple[int, int]]) -> list[str]:
    """Content rules that drop each ``(rig, cam)`` video, and anything beneath it, from a view.

    A segment-table card excludes every video but the one its pane decodes. (Rerun 0.38.1 does
    not decode a video hidden in a 3D view either: docs/mamma.md.)

    Args:
        slots: ``(rig, cam)`` of each camera whose video is dropped.

    Returns:
        One ``- <video path>/**`` rule per slot, in slot order.
    """
    return [f"- {schema.video_path(rig, cam)}/**" for rig, cam in slots]


def exoego_table_blueprint(scene: rrb.Spatial3DView, pane: rrb.Spatial2DView, timeline: str = schema.TIMELINE) -> rrb.Blueprint:
    """The segment-table preview card of an exo/ego dataset: the scene beside one camera pane.

    Every visible table row renders its card at once, so a card decodes exactly one stream:
    ``pane``'s. ``scene`` must drop every video through ``video_exclusions``. A card gives each
    view the same width, so the container carries no shares.

    Args:
        scene: The 3D view, with every video excluded.
        pane: The one camera pane the card decodes.
        timeline: The time panel's timeline (``time_panel``).

    Returns:
        The blueprint registered with ``DatasetEntry.register_table_blueprint``.
    """
    return rrb.Blueprint(rrb.Horizontal(scene, pane), time_panel(timeline), collapse_panels=True)


def now_view(
    chase: Chase,
    run_source: str,
    sources: Sequence[str],
    *,
    window_s: float,
    colors: Mapping[str, tuple[int, int, int]],
    exclude: Sequence[str] = (),
    overrides: Mapping[EntityPathLike, ViewOverride] | None = None,
) -> rrb.Spatial3DView:
    """The chase view a segment layout and a table card share: rooted at the world over its ground grid, the eye tracking
    ``run_source``'s trail (``chase_eye_controls``), each source's trail through the last ``window_s``, no whole path.

    A ``FollowChase`` roots it at ``run_source``'s level follow frame instead (``chase_fields``).

    Args:
        chase: The chase eye: a world angle (``ChaseEye``) or the follow frame (``FollowChase``).
        run_source: Source whose trail the eye tracks.
        sources: Every run source; each gets its trail style and loses its whole path.
        window_s: Seconds of trail before the cursor.
        colors: Run source -> trail colour, overriding the layer's own.
        exclude: Further content rules (``- <path>/**``), before the whole-path ones.
        overrides: Further per-entity overrides; they win over the trail styles.
    """
    fields: ChaseFields = chase_fields(chase, run_source)
    return rrb.Spatial3DView(
        name="Now",
        origin=fields.origin,
        contents=["/**", *exclude, *(f"- {schema.trajectory_path(source)}/**" for source in sources)],
        line_grid=fields.line_grid,
        overrides={**{schema.trail_path(source): trail_style(window_s, colors.get(source)) for source in sources}, **(overrides or {})},
        eye_controls=fields.eye,
    )


def rig_blueprint(
    camera_panes: Sequence[rrb.Spatial2DView],
    *,
    rig: int,
    run_source: str,
    chase: Chase,
    plots: Sequence[rrb.TimeSeriesView],
    extra_run_sources: Sequence[str] = (),
    overview_exclude: Sequence[str] = (),
    path_colors: Mapping[str, tuple[int, int, int]] | None = None,
    now_exclude: Sequence[str] = (),
    overview_overrides: Mapping[EntityPathLike, ViewOverride] | None = None,
    now_overrides: Mapping[EntityPathLike, ViewOverride] | None = None,
    column_shares: tuple[int, int] = RIG_COLUMN_SHARES,
    shape: ScreenShape = ScreenShape.DESKTOP,
) -> rrb.Blueprint:
    """The default layout of a single-rig capture: an Overview over a Now view, beside the cameras, over the sensor plots.

    Both 3D views are rooted at the world and draw its ground grid. The Overview shows the whole path thin and dim with the
    last ``TRAIL_WINDOW_S`` of it bright and a dot on the rig ("which part of the path is now"), from the viewer's fitted
    eye. Now is the chase view: the eye tracks the last ``NOW_TRAIL_S`` of trail from behind and above at a fixed world
    angle (``chase_eye_controls``), and the whole path is dropped.

    Args:
        camera_panes: One pane per camera, in display order.
        rig: Rig index the Overview marks with its dot.
        run_source: Processing source whose trajectory and trail the views name (``"gt"``, ``"slam_rs"``, …); Now
            tracks its trail.
        chase: Now's chase (``ChaseEye`` or ``FollowChase``); its world up also lays the Overview's ground grid.
        plots: Sensor plot panes for the bottom row.
        extra_run_sources: Further run sources whose trajectory and trail get the same overrides, for a dataset that
            carries more than one pose layer.
        overview_exclude: Entity paths the Overview drops (with their subtrees), e.g. a depth stream that would
            otherwise be back-projected over the paths.
        path_colors: Run source -> colour of its trajectory and trail in both views (a figure legend), overriding the
            layer's own colours; a source left out gets the dim path and its layer's trail colour.
        now_exclude: Entity paths the Now view drops (with their subtrees).
        overview_overrides: Further per-entity overrides of the Overview; they win over the shared ones.
        now_overrides: The same for the Now view.
        column_shares: Width split between the 3D column and the camera grid (landscape frames want a wider grid).
        shape: The screen to arrange for. ``DESKTOP`` (and ``TABLET_LANDSCAPE``) is the layout above. The others drop the
            Overview and keep the frustum videos out of Now, so only the shown camera panes decode video (WebKit
            measured ~180 -> ~70 decodes/s): a tablet in portrait stacks Now over the camera grid over the plots; a phone
            shows Now and the first camera, with the other cameras and the plots as tabs, stacked in portrait and side by
            side in landscape.

    Returns:
        The blueprint embedded in the dataset's rrds and registered as the catalog dataset's default (``DESKTOP``).
    """
    sources: tuple[str, ...] = (run_source, *extra_run_sources)
    colors: Mapping[str, tuple[int, int, int]] = path_colors or {}
    desktop: bool = shape in (ScreenShape.DESKTOP, ScreenShape.TABLET_LANDSCAPE)
    now: rrb.Spatial3DView = now_view(
        chase,
        run_source,
        sources,
        window_s=NOW_TRAIL_S,
        colors=colors,
        exclude=[
            *(f"- {path}/**" for path in now_exclude),
            *([] if desktop else video_exclusions((rig, cam) for cam in range(len(camera_panes)))),
        ],
        overrides=now_overrides,
    )
    grid: rrb.Grid = rrb.Grid(*camera_panes, grid_columns=CAMERA_GRID_COLUMNS, name="Synchronized cameras")
    # A rig with no sensor plots (a camera-only benchmark) gets no empty plot row.
    plot_rows: list[rrb.Horizontal] = [rrb.Horizontal(*plots)] if plots else []
    root: rrb.Container
    match shape:
        case ScreenShape.DESKTOP | ScreenShape.TABLET_LANDSCAPE:
            overview: rrb.Spatial3DView = rrb.Spatial3DView(
                name="Overview",
                origin="/",
                # One rule per item: a newline-joined string reaches the 0.42 viewer as a single entity path, which matches nothing.
                contents=["$origin/**", *(f"- {path}/**" for path in overview_exclude)],
                line_grid=ground_grid(chase),
                overrides={
                    # The rig is centimetres on a path that can be kilometres, so the Overview marks its current
                    # pose with a screen-space dot: a point at the rig's own origin rides the rig transform, and a
                    # UI-point radius keeps the same pixel size at any zoom. Display only.
                    schema.rig_path(rig): rr.Points3D(
                        [[0.0, 0.0, 0.0]], radii=rr.Radius.ui_points(9.0), colors=[255, 220, 0], labels=["rig"], show_labels=True
                    ),
                    **{
                        schema.trajectory_path(source): rr.LineStrips3D.from_fields(
                            colors=colors.get(source, DIM_TRAJECTORY_COLOR), radii=rr.Radius.ui_points(DIM_TRAJECTORY_RADIUS_UI_POINTS)
                        )
                        for source in sources
                    },
                    **{schema.trail_path(source): trail_style(TRAIL_WINDOW_S, colors.get(source)) for source in sources},
                    **(overview_overrides or {}),
                },
            )
            root = rrb.Vertical(
                rrb.Horizontal(rrb.Vertical(overview, now), grid, column_shares=list(column_shares)),
                *plot_rows,
                row_shares=list(PLOT_ROW_SHARES) if plots else None,
            )
        case ScreenShape.TABLET_PORTRAIT:
            root = rrb.Vertical(now, grid, *plot_rows, row_shares=list(TABLET_PORTRAIT_ROW_SHARES[: 2 + len(plot_rows)]))
        case ScreenShape.PHONE_PORTRAIT:
            first, *rest = camera_panes
            root = rrb.Vertical(now, first, rrb.Tabs(*rest, *plots, active_tab=0), row_shares=list(SMALL_SCREEN_ROW_SHARES))
        case ScreenShape.PHONE_LANDSCAPE:
            first, *rest = camera_panes
            root = rrb.Horizontal(now, rrb.Vertical(first, rrb.Tabs(*rest, *plots, active_tab=0)), column_shares=[1, 1])
    return rrb.Blueprint(root, time_panel(), collapse_panels=True)


def exoego_blueprint(
    world_view: rrb.Spatial3DView | rrb.Tabs,
    *,
    ego_panes: Sequence[rrb.Spatial2DView],
    exo_panes: Sequence[rrb.Spatial2DView],
    instruction: rrb.TextDocumentView | None = None,
    per_tab: int = EXO_PANES_PER_TAB,
    exo_name: str = "Cameras",
    more_strips: Sequence[tuple[str, Sequence[rrb.Spatial2DView]]] = (),
) -> rrb.Blueprint:
    """The default layout of a multi-camera exo/ego capture.

    The 3D view fills the top left, the worn cameras stack in a column to its right,
    and the static cameras run in one strip along the bottom. A rig with more than
    ``per_tab`` static cameras continues the strip in further tabs, filled in camera
    order. A dataset that ships a task instruction gets it as a strip under
    the 3D view. A dataset with more streams of the same static cameras (depth,
    masks) passes them as ``more_strips``: the camera row then becomes tabs, one
    strip each. This is simplecv's ``view_exoego`` arrangement, kept so every exoego
    dataset reads the same.

    Args:
        world_view: The scene view, or tabs of scene views.
        ego_panes: One pane per worn camera, top to bottom.
        exo_panes: One pane per static camera, left to right.
        instruction: The instruction pane, for a dataset that has one.
        per_tab: Most exo panes one tab shows.
        exo_name: Tab name of the ``exo_panes`` strip when ``more_strips`` makes the row tabs.
        more_strips: Named strips of the same static cameras, paged like ``exo_panes`` at ``per_tab``.

    Returns:
        The blueprint embedded in the dataset's rrds and registered as the
        catalog dataset's default.
    """
    top: rrb.Container | rrb.View = world_view if instruction is None else rrb.Vertical(world_view, instruction, row_shares=list(INSTRUCTION_SHARES))
    if ego_panes:
        top = rrb.Horizontal(top, rrb.Vertical(*ego_panes), column_shares=list(EXOEGO_SHARES))
    root: rrb.Container | rrb.View = top
    if exo_panes:
        strips: list[tuple[str, Sequence[rrb.Spatial2DView]]] = [(exo_name, exo_panes), *more_strips] if more_strips else [("", exo_panes)]
        tabs: list[rrb.Horizontal] = []
        for name, panes in strips:
            pages: list[Sequence[rrb.Spatial2DView]] = [panes[start : start + per_tab] for start in range(0, len(panes), per_tab)]
            for number, page in enumerate(pages, start=1):
                if name:  # a named strip: its name, and the page when it pages
                    label: str = name if len(pages) == 1 else f"{name} {number}/{len(pages)}"
                else:  # the camera row alone: its camera range, as before
                    label = str(page[0].name) if len(page) == 1 else f"{page[0].name} – {page[-1].name}"
                tabs.append(rrb.Horizontal(*page, name=label))
        strip: rrb.Container = rrb.Horizontal(*exo_panes) if len(tabs) == 1 and not more_strips else rrb.Tabs(*tabs, active_tab=0)
        root = rrb.Vertical(top, strip, row_shares=list(EXOEGO_SHARES))
    return rrb.Blueprint(root, time_panel(), collapse_panels=True)


def table_blueprint(
    num_cameras: int,
    *,
    rig: int,
    run_source: str,
    chase: ChaseEye,
    front_pane: rrb.Spatial2DView,
    depth_cameras: Sequence[int] = (),
    exclude: Sequence[str] = (),
    extra_run_sources: Sequence[str] = (),
    path_colors: Mapping[str, tuple[int, int, int]] | None = None,
    overrides: Mapping[EntityPathLike, ViewOverride] | None = None,
) -> rrb.Blueprint:
    """The segment-table card of a rig dataset: a world chase view of the last ``CARD_TRAIL_S`` of motion beside one video.

    Every visible table row renders through this at once, so exactly one stream is decoded: the other cameras' videos are
    **excluded** rather than hidden, because a hidden entity is still decoded. The whole path is excluded too: the card
    shows where the device is and where it is going, over the ground grid, from the chase eye of ``chase_eye_controls``.

    Args:
        num_cameras: Cameras the rig carries; all their video is excluded, and the one pane that decodes is ``front_pane``.
        rig: Rig index whose cameras' videos are excluded.
        run_source: Processing source whose trail the eye tracks.
        chase: World up and distance of the chase eye.
        front_pane: The single 2D pane the card decodes.
        depth_cameras: Cameras carrying a depth stream; excluded too, since a 3D view back-projects every depth image.
        exclude: Further entity paths the card drops (with their subtrees), e.g. derived images.
        extra_run_sources: Further run sources whose trail the card shows through the same window and whose path it drops.
        path_colors: Run source -> trail colour (a figure legend), overriding the layer's own.
        overrides: Further per-entity overrides of the chase view (``now_view``).

    Returns:
        The blueprint registered with ``DatasetEntry.register_table_blueprint``.
    """
    sources: tuple[str, ...] = (run_source, *extra_run_sources)
    colors: Mapping[str, tuple[int, int, int]] = path_colors or {}
    return rrb.Blueprint(
        rrb.Horizontal(
            now_view(
                chase,
                run_source,
                sources,
                window_s=CARD_TRAIL_S,
                colors=colors,
                exclude=[
                    *video_exclusions((rig, index) for index in range(num_cameras)),
                    *(f"- {schema.depth_path(rig, index)}/**" for index in depth_cameras),
                    *(f"- {path}/**" for path in exclude),
                ],
                overrides=overrides,
            ),
            front_pane,
            column_shares=list(RIG_COLUMN_SHARES),
        ),
        time_panel(),
    )


def with_head_trails(layout: rrb.Blueprint, rigs: Sequence[int], window_s: float, *, whole_path: bool) -> rrb.Blueprint:
    """``layout`` with the derived head trails (``dataforge.trail``) of ``rigs`` in every 3D view, through the last
    ``window_s`` before the cursor.

    ``whole_path`` draws each rig's derived whole path thin and dim; without it the views drop that path. A card drops it (it
    shows where the wearer is going, not where they have been), and so does a segment layout whose dataset ships its own path
    of the same poses (``path_sources``). The view's own contents and overrides stay; its eye and grid too. Applied by
    ``dataforge-register`` to every dataset with ``trail_rigs``, so no dataset's layout code changes.
    """
    # In place, never via copy.deepcopy: a deep copy turns the eye's arrow fields nullable and the 0.44 viewer then rejects
    # the whole blueprint ("unexpected encodings"), falling back to its heuristic layout. Callers pass a freshly built layout.
    # A view without contents keeps the viewer's default ($origin/**) under its added rules.
    sources: list[str] = [schema.rig_source(rig) for rig in rigs]
    added: dict[EntityPathLike, ViewOverride] = {schema.trail_path(source): trail_style(window_s) for source in sources}
    if whole_path:
        dim: rr.LineStrips3D = rr.LineStrips3D.from_fields(colors=DIM_TRAJECTORY_COLOR, radii=rr.Radius.ui_points(DIM_TRAJECTORY_RADIUS_UI_POINTS))
        added.update({schema.trajectory_path(source): dim for source in sources})

    for view in blueprint_views(layout):
        if isinstance(view, rrb.Spatial3DView):
            view.contents = [*view_rules(view), *((f"- {schema.trajectory_path(source)}/**" for source in sources) if not whole_path else ())]
            view.visualizer_overrides = {**(view.visualizer_overrides or {}), **added}
    return layout
