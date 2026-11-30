"""Stage layouts for a catalog segment with the SLAM results layer."""

from collections.abc import Sequence

import rerun as rr
import rerun.blueprint as rrb
from rerun.blueprint.api import VisualizerLike
from rerun.blueprint.encodings import TextLogColumn
from rerun.encodings import EntityPathLike
from simplecv.rerun_blueprints import NORMALIZED_EYE

from slam_rs.rig import IMU_ENTITY as IMU
from slam_rs.rig import RIG_ENTITY as RIG
from slam_rs.rig import TIMELINE as VIDEO_TIME
from slam_rs.stage_schema import AXIS_COLORS, CAUSAL_COLOR, CORRECTED_COLOR, EVENTS, FINAL_COLOR, MAP, MAP_FRAME, STATS, VIO

OVERVIEW = "Overview"
PATH_COLORS = "Blue: causal VIO · Amber: loop/PGO · Green: final after BA"
MAP_EYE = rrb.EyeControls3D(kind=rrb.Eye3DKind.Orbital, position=NORMALIZED_EYE, look_target=(0, 0, 0), eye_up=(0, 0, 1))
FOLLOW_EYE = rrb.EyeControls3D(
    kind=rrb.Eye3DKind.Orbital, position=(-2.5, -1.5, 1.35), look_target=(0.7, 0.0, -0.10), eye_up=(0.0, 0.0, 1.0),
)


def camera_grid(positions: Sequence[int], *, tracks: bool = False, tails: bool = False, base_fallback: bool = False) -> rrb.Grid:
    """Build one image-plane view per recorded camera index."""
    views: list[rrb.Spatial2DView] = []
    for index, position in enumerate(positions):
        plane: str = f"{RIG}/cam_{position:02d}/pinhole"
        base: str = f"{plane}/video"
        synced: str = f"{plane}/slam_sync_video"
        contents: list[str] = [synced, f"{plane}/keypoints"] if tracks else [base]
        overrides: dict[EntityPathLike, VisualizerLike] = {}
        if base_fallback:
            # Prefer the estimator's exact lens stamp. Older layers only have the base stream.
            contents.append(base)
            overrides[base] = rr.VideoStream.from_fields(draw_order=-21)
            overrides[synced] = rr.VideoFrameReference.from_fields(draw_order=-20)
        if tails:
            contents.append(f"{plane}/slam_tracks")
        state: str = " · blue tracked, amber new, green matched" if tracks and tails and index == 0 else ""
        views.append(rrb.Spatial2DView(origin=plane, contents=contents, name=f"Camera {position:02d}{state}", overrides=overrides))
    return rrb.Grid(*views, grid_columns=min(2, max(1, len(views))))


def event_view() -> rrb.TextLogView:
    """Events share the video timeline with the images and poses."""
    return rrb.TextLogView(origin=EVENTS, contents=[EVENTS], name="SLAM events")


def world_view(
    name: str, contents: Sequence[str], *, trails: bool = False, focus: str = "/world",
    eye: rrb.EyeControls3D | None = None, overrides: dict[EntityPathLike, list[VisualizerLike]] | None = None,
) -> rrb.Spatial3DView:
    """Draw a selected set of spatial entities with the same metric origin."""
    history: rrb.VisibleTimeRanges = rrb.VisibleTimeRanges(
        rrb.VisibleTimeRange(VIDEO_TIME, start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.cursor_relative())
    )
    styles: dict[EntityPathLike, list[VisualizerLike]] = dict(overrides or {})
    if trails:
        for run, colour in ((VIO, CAUSAL_COLOR), (MAP, FINAL_COLOR)):
            styles[f"{run}/trail"] = [history, rr.LineStrips3D.from_fields(colors=colour, radii=rr.Radius.ui_points(2))]
            styles[f"{run}/trajectory"] = [rr.LineStrips3D.from_fields(colors=colour, radii=rr.Radius.ui_points(2))]
        styles[f"{MAP}/pgo/trajectory"] = [rr.LineStrips3D.from_fields(colors=CORRECTED_COLOR, radii=rr.Radius.ui_points(1.5))]
    return rrb.Spatial3DView(origin=focus, name=name, contents=list(contents), overrides=styles, eye_controls=eye, line_grid=False)


def catalog_blueprints(
    tracked: Sequence[int], recorded: Sequence[int],
) -> tuple[tuple[str, rrb.Blueprint], ...]:
    """Return the seven approved layouts for this dataset's camera profile."""
    rig: list[str] = [f"{VIO}/rig", *(f"{VIO}/rig/cam_{i:02d}/pinhole" for i in range(len(tracked)))]
    rig_images: list[str] = [f"{pinhole}/video" for pinhole in rig[1:]]
    textured_rig: list[str] = [*rig, *rig_images]
    predicted: list[str] = [entity.replace(f"{VIO}/rig", f"{VIO}/imu_prediction/rig") for entity in rig]
    local_plane: str = f"{RIG}/cam_{tracked[0]:02d}/pinhole"
    follow: str = f"{VIO}/follow"
    imu_rig_styles: dict[EntityPathLike, list[VisualizerLike]] = {
        entity: [rr.Pinhole.from_fields(image_plane_distance=0.030, color=color)]
        for lenses, color in ((rig[1:], FINAL_COLOR), (predicted[1:], CORRECTED_COLOR))
        for entity in lenses
    }
    for entity in (rig[0], predicted[0]):
        imu_rig_styles[entity] = [rr.TransformAxes3D(0.030)]
    cloud: str = f"{MAP}/map/points/**"
    # Rerun can draw an image plane in the scaled map frame, but the pinhole outline needs an isometric transform.
    map_contents: list[str] = [
        rig[0], *rig_images, f"{VIO}/trail", f"{MAP}/trail",
        f"{MAP}/pgo/trajectory", f"{MAP}/keyframes", cloud,
    ]
    final_contents: list[str] = [
        rig[0], f"{VIO}/trajectory", f"{MAP}/pgo/trajectory", f"{MAP}/trajectory", cloud, f"{MAP}/gba/keyframes",
    ]
    raw_imu = rrb.Horizontal(
        *(rrb.TimeSeriesView(origin=IMU, contents=[f"{IMU}/{sensor}"], name=name,
                             overrides={f"{IMU}/{sensor}": rr.SeriesLines(names=["X", "Y", "Z"], colors=AXIS_COLORS)})
          for sensor, name in (("gyro", "Gyro (rad/s)"), ("accel", "Accel (m/s²)"))),
    )
    loop_images = rrb.Horizontal(
        *(rrb.Grid(
            *(rrb.Spatial2DView(
                origin=f"{MAP}/loop_review/{side}/cam_{camera:02d}/pinhole", name=f"{side.title()} camera {camera:02d}",
            ) for camera in tracked),
            grid_columns=1 if len(tracked) <= 2 else 2,
        ) for side in ("query", "candidate")),
    )
    loop_scene: str = f"{MAP}/loop_review/scene"
    correction: list[str] = [
        cloud, f"{loop_scene}/**", f"{MAP}/pgo/event/**", f"{MAP}/loops",
        f"- {loop_scene}/query/cam_00/pinhole", f"- {loop_scene}/candidate/cam_00/pinhole",
    ]
    layouts: tuple[tuple[str, rrb.Container], ...] = (
        (OVERVIEW, rrb.Vertical(
            rrb.Horizontal(world_view(PATH_COLORS, map_contents, trails=True), camera_grid(tracked, tracks=True, base_fallback=True), column_shares=[2, 1]),
            event_view(), row_shares=[4, 1],
        )),
        ("Front end", rrb.Vertical(
            camera_grid(tracked, tracks=True, tails=True),
            rrb.Horizontal(
                rrb.Tabs(*(rrb.TimeSeriesView(origin=f"{STATS}/frontend/cam_{i:02d}", name=f"Camera {i:02d} · feature counts") for i in tracked)),
                rrb.TimeSeriesView(origin="/stats/vio/stage_ms", contents=[f"/stats/vio/stage_ms/frontend_{stage}" for stage in ("pyramid", "detect", "track", "stereo", "imu")], name="Frontend timing (ms)"),
            ), row_shares=[3, 1],
        )),
        ("IMU preintegration", rrb.Vertical(
            rrb.Horizontal(
                world_view("Amber IMU prediction · Green solved rig", [*rig, *predicted],
                           focus=follow, overrides=imu_rig_styles,
                           eye=rrb.EyeControls3D(kind=rrb.Eye3DKind.Orbital, position=(-0.36, -0.22, 0.20), look_target=(0, 0, 0), eye_up=(0, 0, 1))),
                rrb.Tabs(
                    *(rrb.TimeSeriesView(origin=f"{STATS}/imu/span", contents=[f"{STATS}/imu/span/{series}"], name=name)
                      for series, name in (("delta_rot_deg", "Delta rotation (deg)"), ("delta_p_m", "Delta position (m)"),
                                           ("delta_v_ms", "Delta velocity (m/s)"), ("dt_ms", "Span (ms)"))),
                    rrb.Vertical(
                        *(rrb.TimeSeriesView(origin=f"{STATS}/imu", contents=[f"{STATS}/imu/prediction_error_{unit}"], name=name)
                          for unit, name in (("cm", "Position error (cm)"), ("deg", "Rotation error (deg)"))),
                        name="Prediction error",
                    ),
                ),
            ), raw_imu, row_shares=[2, 1],
        )),
        ("Local estimator", rrb.Vertical(
            rrb.Horizontal(
                world_view("Blue keyframes · yellow long-term · red marginalized", [
                    *textured_rig, f"{VIO}/window/**", f"{VIO}/marginalized/**", f"{VIO}/landmarks",
                ], focus=follow, eye=FOLLOW_EYE,
                   overrides={f"{VIO}/landmarks": [rr.Points3D.from_fields(radii=rr.Radius.ui_points(1.55))]}),
                rrb.Spatial2DView(origin=local_plane, contents=[f"{local_plane}/slam_sync_video", f"{local_plane}/slam_window_landmarks"],
                                  name=f"Camera {tracked[0]:02d} · local landmarks"), column_shares=[2, 1],
            ),
            rrb.Tabs(
                rrb.Horizontal(
                    rrb.TimeSeriesView(origin=f"{STATS}/vio", contents=[f"{STATS}/vio/lm_accepted_reduction"], name="LM objective reduction (accepted steps)"),
                    rrb.TimeSeriesView(origin=f"{STATS}/vio", contents=[f"{STATS}/vio/visual_cost", f"{STATS}/vio/imu_cost"], name="Factor costs"),
                    name="Residuals",
                ),
                rrb.Horizontal(
                    rrb.TimeSeriesView(origin=f"{STATS}/vio", contents=[f"{STATS}/vio/gyro_bias_rad_s"], name="Gyro bias (rad/s)"),
                    rrb.TimeSeriesView(origin=f"{STATS}/vio", contents=[f"{STATS}/vio/accel_bias_ms2"], name="Accel bias (m/s²)"),
                    name="Biases",
                ),
                rrb.Horizontal(
                    rrb.TimeSeriesView(origin=f"{STATS}/window", contents=[
                        f"{STATS}/window/cam0_connected_fraction", f"{STATS}/window/vote_threshold",
                    ], name="Keyframe vote"),
                    rrb.TextLogView(origin=f"{STATS}/window/events", name="Window events"),
                    name="Keyframes",
                ),
            ), row_shares=[2, 1],
        )),
        ("Loop closure", rrb.Vertical(
            rrb.Tabs(
                rrb.Vertical(
                    rrb.Horizontal(loop_images, world_view("Map, verified loop and correction arrows", correction, focus=MAP_FRAME, eye=MAP_EYE), column_shares=[3, 2]),
                    rrb.Horizontal(
                        rrb.TimeSeriesView(origin=f"{STATS}/loop", contents=[f"{STATS}/loop/{name}" for name in (
                            "retrieved", "initial_matches", "island_matches", "pnp_inliers", "reprojection_matches", "reprojection_inliers",
                        )], name="Candidate funnel · counts"),
                        rrb.TimeSeriesView(origin=f"{STATS}/loop", contents=[f"{STATS}/loop/drift_m"], name="Translation (m)"),
                        rrb.TimeSeriesView(origin=f"{STATS}/loop", contents=[f"{STATS}/loop/drift_deg"], name="Rotation (deg)"),
                        rrb.TextLogView(
                            origin=f"{STATS}/loop/candidate", name="Candidate and decision",
                            columns=rrb.TextLogColumns(text_log_columns=[
                                TextLogColumn("EntityPath", visible=False), TextLogColumn("LogLevel", visible=False), TextLogColumn("Body"),
                            ]),
                        ),
                    ),
                    name="Evidence", row_shares=[4, 1],
                ),
                rrb.Vertical(
                    world_view("Graph and node motion over the map", [*correction, f"{MAP}/pose_graph"], focus=MAP_FRAME, eye=MAP_EYE),
                    rrb.Horizontal(
                        rrb.TextDocumentView(origin=f"{STATS}/pgo/status", name="PGO status"),
                        rrb.TimeSeriesView(origin=f"{STATS}/pgo", name="Solve summary"),
                    ), name="Correction", row_shares=[3, 1],
                ),
            ), event_view(), row_shares=[4, 1],
        )),
        ("Final map & global BA", rrb.Tabs(
            world_view(PATH_COLORS, final_contents, trails=True, focus=MAP_FRAME, eye=MAP_EYE),
            rrb.Vertical(
                rrb.TimeSeriesView(origin="/stats/gba", contents=["/stats/gba/cost"], name="Cost · gba_attempt"),
                rrb.TimeSeriesView(origin="/stats/gba", contents=["/stats/gba/accepted", "/stats/gba/cg_iterations"], name="BA attempts"),
                name="Global BA · select gba_attempt",
            ),
        )),
        ("Sensors & timing", rrb.Vertical(
            camera_grid(recorded),
            rrb.Horizontal(
                rrb.TimeSeriesView(origin=f"{STATS}/input", contents=[f"{STATS}/input/**"], name="Frameset timing"),
                rrb.TextLogView(origin=f"{STATS}/input/events", name="Input events"),
            ), row_shares=[3, 1],
        )),
    )
    return tuple((name, rrb.Blueprint(layout, rrb.TimePanel(timeline=VIDEO_TIME, state="collapsed"), collapse_panels=True)) for name, layout in layouts)
