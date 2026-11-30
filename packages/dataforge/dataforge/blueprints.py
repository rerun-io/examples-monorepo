"""The blueprint pieces every dataforge dataset builds its layout out of.

A capture rig's viewer layout is the same shape whatever device recorded it: the
rig in 3D beside a grid of camera panes, over a row of sensor plots, with a
follow camera that rides the rig once a pose layer animates it. Only the panes,
the plots, the eye and the run source of the derived trajectory change, so those
are the arguments and everything else lives here once — including the overrides
that make the pair of 3D views complementary. The overview shows the whole path
and hides the trail; the follow view keeps both, with the path repainted thin
and dim so it reads as context under the highlighted trail rather than as a
second stroke competing with it.

The overrides name entities a base-only recording does not have. That is
deliberate: an override on a missing entity is inert, so the layout is already
right the moment a pose or ground-truth layer stacks onto the same segment.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TypeAlias

import rerun as rr
import rerun.blueprint as rrb
from rerun.blueprint.api import VisualizerLike
from rerun.encodings import EntityPathLike
from simplecv.rerun_eye_controls import eye_controls_from_pose as eye_controls_from_pose
from simplecv.rerun_eye_controls import follow_eye_controls as follow_eye_controls

from dataforge import schema

TRAIL_WINDOW_S: float = 10.0
"""How far back of the cursor the follow view's motion trail reaches, in seconds."""
DIM_TRAJECTORY_COLOR: tuple[int, int, int] = (90, 110, 140)
"""Tint the follow view repaints the full path in: cool and desaturated, so it sits behind the trail."""
DIM_TRAJECTORY_RADIUS_UI_POINTS: float = 1.0
"""How thin the follow view draws the full path, in ui points; the trail is three."""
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

ViewOverride: TypeAlias = VisualizerLike | Iterable[VisualizerLike]
"""One entity's override in a view: a time range, a visibility, archetype fields, or a list of them (rerun's own type)."""


def time_panel() -> rrb.TimePanel:
    """The time panel of every dataforge blueprint: on ``video_time``, collapsed to the timeline bar (no streams tree).

    Every ``rrb.Blueprint`` in dataforge passes this, so the rule holds for a dataset that does not exist yet
    (``test_blueprints`` checks it). An explicit TimePanel is not collapsed by ``collapse_panels``, so it states its own
    state; a blueprint without one gets the viewer's expanded default.
    """
    return rrb.TimePanel(timeline=schema.TIMELINE, state="collapsed")


def camera_view(
    name: str, rig: int, cam: int, *, contents: list[str] | None = None, overrides: Mapping[EntityPathLike, ViewOverride] | None = None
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

    Returns:
        The pane every dataset's camera grid is built from.
    """
    return rrb.Spatial2DView(
        name=name,
        origin=schema.pinhole_path(rig, cam),
        contents=contents if contents is not None else f"{schema.pinhole_path(rig, cam)}/**",
        overrides=overrides,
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


def trail_window_range() -> rrb.VisibleTimeRanges:
    """The cursor-relative window every 3D view shows a motion trail through: the last ``TRAIL_WINDOW_S`` on ``video_time``.

    The rule for a moving rig: its layer logs the trail once, one segment per pose
    (``logging_toolkit.log_trail_segments`` at ``schema.trail_path(source)``), and the blueprint
    limits it to this window. A trail precomputed as a rolling window on every row (each row of GSI's
    ``/slam/trail`` holds the last 29 segments) stores every position again and again, and an unlimited one is the path.
    """
    return cursor_window(TRAIL_WINDOW_S)


def cursor_window(start_s: float | None) -> rrb.VisibleTimeRanges:
    """A visible time range on ``video_time`` from ``start_s`` before the cursor (None: the start of the recording) to the cursor.

    What makes data logged once at its own time accumulate in a 3D view: a path drawn a segment a pose, or a cloud logged
    a keyframe at a time. A bounded start keeps the query small on a long clip.
    """
    return rrb.VisibleTimeRanges(
        rrb.VisibleTimeRange(
            schema.TIMELINE,
            start=rrb.TimeRangeBoundary.infinite() if start_s is None else rrb.TimeRangeBoundary.cursor_relative(seconds=-start_s),
            end=rrb.TimeRangeBoundary.cursor_relative(),
        )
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


def exoego_table_blueprint(scene: rrb.Spatial3DView, pane: rrb.Spatial2DView) -> rrb.Blueprint:
    """The segment-table preview card of an exo/ego dataset: the scene beside one camera pane.

    Every visible table row renders its card at once, so a card decodes exactly one stream:
    ``pane``'s. ``scene`` must drop every video through ``video_exclusions``. A card gives each
    view the same width, so the container carries no shares.

    Args:
        scene: The 3D view, with every video excluded.
        pane: The one camera pane the card decodes.

    Returns:
        The blueprint registered with ``DatasetEntry.register_table_blueprint``.
    """
    return rrb.Blueprint(rrb.Horizontal(scene, pane), time_panel(), collapse_panels=True)


def rig_blueprint(
    camera_panes: Sequence[rrb.Spatial2DView],
    *,
    rig: int,
    run_source: str,
    eye_controls: rrb.EyeControls3D,
    plots: Sequence[rrb.TimeSeriesView],
    extra_run_sources: Sequence[str] = (),
    overview_exclude: Sequence[str] = (),
    path_colors: Mapping[str, tuple[int, int, int]] | None = None,
    follow_exclude: Sequence[str] = (),
    overview_overrides: Mapping[EntityPathLike, ViewOverride] | None = None,
    follow_overrides: Mapping[EntityPathLike, ViewOverride] | None = None,
) -> rrb.Blueprint:
    """The default layout of a single-rig capture: 3D and cameras over the sensor plots.

    Two 3D views on purpose. The overview is rooted at the world and shows the
    whole derived path with its cursor trail hidden; the follow view is rooted at
    the rig and highlights the last ``TRAIL_WINDOW_S`` of motion over the same
    path drawn thin and dim, so the two together read as "where it went" and
    "where it is going".
    Only the overview draws the ground grid: the grid lives in the view origin's
    frame, and in the rig frame there is no fixed ground plane to draw it on.

    Args:
        camera_panes: One pane per camera, in display order.
        rig: Rig index the follow view is rooted at.
        run_source: Processing source whose trajectory and trail the overrides
            name (``"gt"``, ``"basalt"``, …).
        eye_controls: Eye of the follow view.
        plots: Sensor plot panes for the bottom row.
        extra_run_sources: Further run sources whose trajectory and trail get the
            same overrides, for a dataset that carries more than one pose layer.
        overview_exclude: Entity paths the overview drops (with their subtrees), e.g. a
            depth stream that would otherwise be back-projected over the paths.
        path_colors: Run source -> colour of its trajectory and trail in both views (a
            figure legend), overriding the layer's own colours; a source left out keeps
            the dim follow path and its layer's colours.
        follow_exclude: Entity paths the follow view drops (with their subtrees).
        overview_overrides: Further per-entity overrides of the overview, e.g. a time range on a layer's own entities;
            they win over the shared ones.
        follow_overrides: The same for the follow view.

    Returns:
        The blueprint embedded in the dataset's rrds and registered as the
        catalog dataset's default.
    """
    sources: tuple[str, ...] = (run_source, *extra_run_sources)
    colors: Mapping[str, tuple[int, int, int]] = path_colors or {}
    trail_window: rrb.VisibleTimeRanges = trail_window_range()
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Vertical(
                    rrb.Spatial3DView(
                        name="Rig",
                        origin="/",
                        # One rule per item: a newline-joined string reaches the 0.42 viewer as a single entity path, which matches nothing.
                        contents=["$origin/**", *(f"- {path}/**" for path in overview_exclude)],
                        line_grid=True,
                        overrides={
                            # The rig is centimetres on a path that can be kilometres, so the
                            # overview marks its current pose with a screen-space dot: a point
                            # at the rig's own origin rides the rig transform, and a UI-point
                            # radius keeps the same pixel size at any zoom. Display only: no
                            # recorded geometry or calibration changes, and Follow never sees it.
                            schema.rig_path(rig): rr.Points3D(
                                [[0.0, 0.0, 0.0]], radii=rr.Radius.ui_points(9.0), colors=[255, 220, 0], labels=["rig"], show_labels=True
                            ),
                            **{schema.trail_path(source): rrb.EntityBehavior(visible=False) for source in sources},
                            **{schema.trajectory_path(source): rr.LineStrips3D.from_fields(colors=color) for source, color in colors.items()},
                            **(overview_overrides or {}),
                        },
                    ),
                    rrb.Spatial3DView(
                        name="Follow",
                        origin=schema.rig_path(rig),
                        contents=["/**", *(f"- {path}/**" for path in follow_exclude)],
                        # No grid: LineGrid3D draws on the origin frame's z = 0 plane,
                        # and this view's origin is the rig, whose z axis is nowhere
                        # near vertical on a worn device — the grid stood as a wall
                        # beside the trail. The world ground is a moving plane in the
                        # rig frame, so no fixed plane setting can represent it; the
                        # overview above keeps the real ground.
                        line_grid=False,
                        overrides={
                            # Not hidden: with the path gone the highlighted trail
                            # floated with nothing to place it against, so it stays
                            # as thin dim context underneath.
                            **{
                                schema.trajectory_path(source): rr.LineStrips3D.from_fields(
                                    colors=colors.get(source, DIM_TRAJECTORY_COLOR), radii=rr.Radius.ui_points(DIM_TRAJECTORY_RADIUS_UI_POINTS)
                                )
                                for source in sources
                            },
                            **{
                                schema.trail_path(source): (
                                    [trail_window, rr.LineStrips3D.from_fields(colors=colors[source])] if source in colors else trail_window
                                )
                                for source in sources
                            },
                            **(follow_overrides or {}),
                        },
                        eye_controls=eye_controls,
                    ),
                ),
                rrb.Grid(*camera_panes, grid_columns=CAMERA_GRID_COLUMNS, name="Synchronized cameras"),
                column_shares=list(RIG_COLUMN_SHARES),
            ),
            # A rig with no sensor plots (a camera-only benchmark) gets no empty plot row.
            *([rrb.Horizontal(*plots)] if plots else []),
            row_shares=list(PLOT_ROW_SHARES) if plots else None,
        ),
        time_panel(),
        collapse_panels=True,
    )


def exoego_blueprint(
    world_view: rrb.Spatial3DView,
    *,
    ego_panes: Sequence[rrb.Spatial2DView],
    exo_panes: Sequence[rrb.Spatial2DView],
    instruction: rrb.TextDocumentView | None = None,
    per_tab: int = EXO_PANES_PER_TAB,
) -> rrb.Blueprint:
    """The default layout of a multi-camera exo/ego capture.

    The 3D view fills the top left, the worn cameras stack in a column to its right,
    and the static cameras run in one strip along the bottom. A rig with more than
    ``per_tab`` static cameras continues the strip in further tabs, filled in camera
    order. A dataset that ships a task instruction gets it as a strip under
    the 3D view. This is simplecv's ``view_exoego`` arrangement, kept so every exoego
    dataset reads the same.

    Args:
        world_view: The scene view.
        ego_panes: One pane per worn camera, top to bottom.
        exo_panes: One pane per static camera, left to right.
        instruction: The instruction pane, for a dataset that has one.
        per_tab: Most exo panes one tab shows.

    Returns:
        The blueprint embedded in the dataset's rrds and registered as the
        catalog dataset's default.
    """
    top: rrb.Container | rrb.View = world_view if instruction is None else rrb.Vertical(world_view, instruction, row_shares=list(INSTRUCTION_SHARES))
    if ego_panes:
        top = rrb.Horizontal(top, rrb.Vertical(*ego_panes), column_shares=list(EXOEGO_SHARES))
    root: rrb.Container | rrb.View = top
    if exo_panes:
        tabs: list[Sequence[rrb.Spatial2DView]] = [
            exo_panes[start : start + per_tab] for start in range(0, len(exo_panes), per_tab)
        ]
        strip: rrb.Container = (
            rrb.Horizontal(*tabs[0])
            if len(tabs) == 1
            else rrb.Tabs(
                *(rrb.Horizontal(*tab, name=tab[0].name if len(tab) == 1 else f"{tab[0].name} – {tab[-1].name}") for tab in tabs), active_tab=0
            )
        )
        root = rrb.Vertical(top, strip, row_shares=list(EXOEGO_SHARES))
    return rrb.Blueprint(root, time_panel(), collapse_panels=True)


def table_blueprint(
    num_cameras: int,
    *,
    rig: int,
    run_source: str,
    eye_controls: rrb.EyeControls3D,
    front_pane: rrb.Spatial2DView,
    depth_cameras: Sequence[int] = (),
    exclude: Sequence[str] = (),
    path_colors: Mapping[str, tuple[int, int, int]] | None = None,
) -> rrb.Blueprint:
    """The segment-table preview card: the follow-framed rig beside one video pane.

    Every visible table row renders through this at once, so exactly one stream
    is decoded: the other cameras' videos and the motion trail are **excluded**
    rather than hidden, because a hidden entity is still decoded.

    Args:
        num_cameras: Cameras the rig carries; all their video is excluded, and
            the one pane that decodes is ``front_pane``.
        rig: Rig index the 3D view is rooted at.
        run_source: Processing source whose trail is excluded.
        eye_controls: Eye of the 3D view.
        front_pane: The single 2D pane the card decodes.
        depth_cameras: Cameras carrying a depth stream; excluded too, since a 3D view
            back-projects every depth image into a point cloud.
        exclude: Further entity paths the card drops (with their subtrees), e.g. derived images.
        path_colors: Run source -> trajectory colour (a figure legend), overriding the layer's own.

    Returns:
        The blueprint registered with ``DatasetEntry.register_table_blueprint``.
    """
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                name="Follow",
                origin=schema.rig_path(rig),
                contents=[
                    "/**",
                    *video_exclusions((rig, index) for index in range(num_cameras)),
                    *(f"- {schema.depth_path(rig, index)}/**" for index in depth_cameras),
                    *(f"- {path}/**" for path in exclude),
                    f"- {schema.trail_path(run_source)}/**",
                ],
                line_grid=False,  # rig-rooted, same reason as rig_blueprint's Follow view
                overrides={schema.trajectory_path(source): rr.LineStrips3D.from_fields(colors=color) for source, color in (path_colors or {}).items()},
                eye_controls=eye_controls,
            ),
            front_pane,
            column_shares=list(RIG_COLUMN_SHARES),
        ),
        time_panel(),
    )
