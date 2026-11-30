"""Stage layouts for a catalog segment with the SLAM results layer."""

from collections.abc import Sequence
from pathlib import Path

import rerun as rr
import rerun.blueprint as rrb
import rerun_bindings
from dataforge.datasets.insta360_blueprint import walk_eye
from jaxtyping import Float64
from numpy import ndarray
from rerun.blueprint.api import VisualizerLike
from rerun.encodings import EntityPathLike
from rerun.recording_stream import RecordingStream

OVERVIEW = "Overview"
VIDEO_TIME = "video_time"
RIG = "/world/rig_00"
IMU = f"{RIG}/imu_00"
VIO = "/world/runs/slam_rs_vio"
MAP = "/world/runs/slam_rs"
STATS = "/stats/slam"
EVENTS = f"{STATS}/events"
CAUSAL_COLOR = (101, 171, 255)
CORRECTED_COLOR = (255, 187, 89)
FINAL_COLOR = (101, 227, 149)
AXIS_COLORS = ((246, 99, 99), (106, 221, 126), (101, 171, 255))
PATH_COLORS = "Blue: causal VIO · Amber: loop/PGO · Green: final after BA"
TEXTURED_FRUSTUM_DEPTH_M = 0.10


def save_named_blueprint(blueprint: rrb.Blueprint, dataset_name: str, path: Path) -> None:
    """Write a blueprint store without a playback or default activation command."""
    # Blueprint.save emits an activation command that competes with the dataset default.
    stream: RecordingStream = RecordingStream._from_native(
        rerun_bindings.new_blueprint(
            application_id=dataset_name, make_default=False, make_thread_default=False, default_enabled=True
        )
    )
    stream.save(path)
    try:
        stream.set_time("blueprint", sequence=0)
        blueprint._log_to_stream(stream)
        stream.flush()
    finally:
        stream.disconnect()


def camera_grid(positions: Sequence[int], *, tracks: bool = False, tails: bool = False) -> rrb.Grid:
    """Build one image-plane view per recorded camera index."""
    views: list[rrb.Spatial2DView] = []
    for index, position in enumerate(positions):
        plane: str = f"{RIG}/cam_{position:02d}/pinhole"
        contents: list[str] = [f"{plane}/slam_sync_video" if tracks else f"{plane}/video"]
        if tracks:
            contents.append(f"{plane}/keypoints")
        if tails:
            contents.append(f"{plane}/slam_tracks")
        state: str = " · blue tracked, amber new, green matched" if tracks and tails and index == 0 else ""
        views.append(rrb.Spatial2DView(origin=plane, contents=contents, name=f"Camera {position:02d}{state}"))
    return rrb.Grid(*views, grid_columns=min(2, max(1, len(views))))


def event_view() -> rrb.TextLogView:
    """Events share the video timeline with the images and poses."""
    return rrb.TextLogView(origin=EVENTS, contents=[EVENTS], name="SLAM events")


def world_view(
    name: str, contents: Sequence[str], *, trails: bool = False, focus: str = "/world",
    eye: rrb.EyeControls3D | None = None, rig_scale: float | None = None, local_landmarks: bool = False,
) -> rrb.Spatial3DView:
    """Draw a selected set of spatial entities with the same metric origin."""
    if focus.endswith("/follow") and eye is None:
        eye = rrb.EyeControls3D(
            kind=rrb.Eye3DKind.Orbital, position=(-2.5, -1.5, 1.35), look_target=(0.7, 0.0, -0.10), eye_up=(0.0, 0.0, 1.0),
        )
    history: rrb.VisibleTimeRanges = rrb.VisibleTimeRanges(
        rrb.VisibleTimeRange(VIDEO_TIME, start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.cursor_relative())
    )
    overrides: dict[EntityPathLike, list[VisualizerLike]] = {}
    if trails:
        for run, colour in ((VIO, CAUSAL_COLOR), (MAP, FINAL_COLOR)):
            overrides[f"{run}/trail"] = [history, rr.LineStrips3D.from_fields(colors=colour, radii=rr.Radius.ui_points(2))]
            overrides[f"{run}/trajectory"] = [rr.LineStrips3D.from_fields(colors=colour, radii=rr.Radius.ui_points(2))]
        overrides[f"{MAP}/pgo/trajectory"] = [rr.LineStrips3D.from_fields(colors=CORRECTED_COLOR, radii=rr.Radius.ui_points(1.5))]
    if rig_scale is not None:
        for entity in contents:
            if entity.endswith("/pinhole"):
                colour = CORRECTED_COLOR if "/imu_prediction/" in entity else FINAL_COLOR
                overrides[entity] = [rr.Pinhole.from_fields(image_plane_distance=rig_scale, color=colour)]
        for entity in (f"{VIO}/rig", f"{VIO}/imu_prediction/rig"):
            overrides[entity] = [rr.TransformAxes3D(rig_scale)]
    if local_landmarks:
        overrides[f"{VIO}/landmarks"] = [rr.Points3D.from_fields(radii=rr.Radius.ui_points(1.55))]
    return rrb.Spatial3DView(origin=focus, name=name, contents=list(contents), overrides=overrides, eye_controls=eye, line_grid=False)


def catalog_blueprints(
    tracked: Sequence[int], recorded: Sequence[int], walk: Float64[ndarray, "n 3"] | None = None,
) -> tuple[tuple[str, rrb.Blueprint], ...]:
    """Return the seven approved layouts for this dataset's camera profile."""
    rig: list[str] = [f"{VIO}/rig", *(f"{VIO}/rig/cam_{i:02d}/pinhole" for i in range(len(tracked)))]
    textured_rig: list[str] = [*rig, *(f"{pinhole}/video" for pinhole in rig[1:])]
    predicted: list[str] = [entity.replace(f"{VIO}/rig", f"{VIO}/imu_prediction/rig") for entity in rig]
    local_plane: str = f"{RIG}/cam_{tracked[0]:02d}/pinhole"
    follow: str = f"{VIO}/follow"
    overview_eye: rrb.EyeControls3D | None = None if walk is None or len(walk) < 2 else walk_eye(walk, aspect=1.3)
    if overview_eye is not None:
        overview_eye.spin_speed = None
    cloud: str = f"{MAP}/map/points/**"
    map_contents: list[str] = [
        *textured_rig, f"{VIO}/trail", f"{MAP}/trail",
        f"{MAP}/pgo/trajectory", f"{MAP}/keyframes", cloud,
    ]
    final_contents: list[str] = [
        *rig, f"{VIO}/trajectory", f"{MAP}/pgo/trajectory", f"{MAP}/trajectory", cloud, f"{MAP}/gba/keyframes",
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
    correction: list[str] = [cloud, f"{MAP}/loop_review/scene/**", f"{MAP}/pgo/event/**", f"{MAP}/loops"]
    layouts: tuple[tuple[str, rrb.Container], ...] = (
        (OVERVIEW, rrb.Vertical(
            rrb.Horizontal(world_view(PATH_COLORS, map_contents, trails=True, eye=overview_eye), camera_grid(tracked, tracks=True), column_shares=[2, 1]),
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
                           focus=follow, rig_scale=0.030,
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
                ], focus=follow, local_landmarks=True),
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
                    rrb.Horizontal(loop_images, world_view("Map, verified loop and correction arrows", correction, eye=overview_eye), column_shares=[3, 2]),
                    rrb.Horizontal(
                        rrb.TimeSeriesView(origin=f"{STATS}/loop", contents=[f"{STATS}/loop/{name}" for name in (
                            "retrieved", "initial_matches", "island_matches", "pnp_inliers", "reprojection_matches", "reprojection_inliers",
                        )], name="Candidate funnel · counts"),
                        rrb.TimeSeriesView(origin=f"{STATS}/loop", contents=[f"{STATS}/loop/drift_m"], name="Translation (m)"),
                        rrb.TimeSeriesView(origin=f"{STATS}/loop", contents=[f"{STATS}/loop/drift_deg"], name="Rotation (deg)"),
                    ),
                    name="Evidence", row_shares=[4, 1],
                ),
                rrb.Vertical(
                    world_view("Graph and node motion over the map", [*correction, f"{MAP}/pose_graph"], eye=overview_eye),
                    rrb.Horizontal(
                        rrb.TextDocumentView(origin=f"{STATS}/pgo/status", name="PGO status"),
                        rrb.TimeSeriesView(origin=f"{STATS}/pgo", name="Solve summary"),
                    ), name="Correction", row_shares=[3, 1],
                ),
            ), event_view(), row_shares=[4, 1],
        )),
        ("Final map & global BA", rrb.Tabs(
            world_view(PATH_COLORS, final_contents, trails=True, eye=overview_eye),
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
