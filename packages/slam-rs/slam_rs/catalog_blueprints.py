"""Stage layouts for a catalog segment with the SLAM results layer."""

from collections.abc import Sequence
from pathlib import Path

import rerun.blueprint as rrb
import rerun_bindings
from rerun.recording_stream import RecordingStream

OVERVIEW = "Overview"
VIDEO_TIME = "video_time"
RIG = "/world/rig_00"
IMU = f"{RIG}/imu_00"
VIO = "/world/runs/slam_rs_vio"
MAP = "/world/runs/slam_rs"
STATS = "/stats/slam"
EVENTS = f"{STATS}/events"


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
    for position in positions:
        plane: str = f"{RIG}/cam_{position:02d}/pinhole"
        contents: list[str] = [f"{plane}/slam_sync_video" if tracks else f"{plane}/video"]
        if tracks:
            contents.extend((f"{plane}/keypoints", f"{plane}/slam_new"))
        if tails:
            contents.append(f"{plane}/slam_tracks")
        views.append(rrb.Spatial2DView(origin=plane, contents=contents, name=f"Camera {position:02d}"))
    return rrb.Grid(*views, grid_columns=2)


def event_view() -> rrb.TextLogView:
    """Events share the video timeline with the images and poses."""
    return rrb.TextLogView(origin=EVENTS, contents=[EVENTS], name="SLAM events")


def world_view(name: str, contents: Sequence[str], *, trails: bool = False) -> rrb.Spatial3DView:
    """Draw a selected set of spatial entities with the same metric origin."""
    if not trails:
        return rrb.Spatial3DView(origin="/world", contents=list(contents), name=name)
    history: rrb.VisibleTimeRanges = rrb.VisibleTimeRanges(
        rrb.VisibleTimeRange(VIDEO_TIME, start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.cursor_relative())
    )
    return rrb.Spatial3DView(
        origin="/world", name=name, contents=list(contents),
        overrides={f"{run}/trail": history for run in (VIO, MAP)},
    )


def catalog_blueprints(tracked: Sequence[int], recorded: Sequence[int]) -> tuple[tuple[str, rrb.Blueprint], ...]:
    """Return the seven approved layouts for this dataset's camera profile."""
    rig: list[str] = [f"{VIO}/rig", *(f"{VIO}/rig/cam_{i:02d}/pinhole" for i in range(len(tracked)))]
    map_contents: list[str] = [
        *rig, f"{VIO}/trail", f"{MAP}/trail",
        f"{MAP}/trajectory", f"{MAP}/keyframes", f"{MAP}/map/points/**",
    ]
    raw_imu = rrb.Horizontal(
        rrb.TimeSeriesView(origin=IMU, contents=[f"{IMU}/gyro"], name="Gyro (rad/s)"),
        rrb.TimeSeriesView(origin=IMU, contents=[f"{IMU}/accel"], name="Accel (m/s²)"),
    )
    loop_images = rrb.Horizontal(
        *(rrb.Grid(
            *(rrb.Spatial2DView(
                origin=f"{MAP}/loop_review/{side}/cam_{camera:02d}/pinhole", name=f"{side.title()} camera {camera:02d}",
            ) for camera in tracked),
            grid_columns=2,
        ) for side in ("query", "candidate")),
    )
    layouts: tuple[tuple[str, rrb.Container], ...] = (
        (OVERVIEW, rrb.Vertical(
            rrb.Horizontal(world_view("Rig, trajectories & map", map_contents, trails=True), camera_grid(tracked, tracks=True), column_shares=[2, 1]),
            event_view(), row_shares=[4, 1],
        )),
        ("Front end", rrb.Vertical(
            camera_grid(tracked, tracks=True, tails=True),
            rrb.Horizontal(
                rrb.TimeSeriesView(origin=f"{STATS}/frontend", name="Feature and track counts"),
                rrb.TimeSeriesView(origin="/stats/vio/stage_ms", contents=[f"/stats/vio/stage_ms/frontend_{stage}" for stage in ("pyramid", "detect", "track", "stereo", "imu")], name="Frontend timing (ms)"),
            ), row_shares=[3, 1],
        )),
        ("IMU preintegration", rrb.Vertical(
            rrb.Horizontal(
                world_view("Predicted and solved rig", [*rig, f"{VIO}/imu_prediction/**"]),
                rrb.Tabs(
                    *(rrb.TimeSeriesView(origin=f"{STATS}/imu/span", contents=[f"{STATS}/imu/span/{series}"], name=name)
                      for series, name in (("dt_ms", "Span (ms)"), ("delta_rot_deg", "Delta rotation (deg)"),
                                           ("delta_v_ms", "Delta velocity (m/s)"), ("delta_p_m", "Delta position (m)")))
                ),
            ), raw_imu, row_shares=[2, 1],
        )),
        ("Local estimator", rrb.Vertical(
            world_view("Rig, window & local landmarks", [
                *rig, f"{VIO}/window/**", f"{VIO}/marginalized/**", f"{VIO}/landmarks",
            ]),
            rrb.Tabs(
                rrb.Horizontal(
                    rrb.TimeSeriesView(origin="/stats/vio", contents=["/stats/vio/lm_error_before", "/stats/vio/lm_error_after"], name="LM objective"),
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
                rrb.Vertical(loop_images, rrb.TimeSeriesView(origin=f"{STATS}/loop", name="Candidate funnel"), name="Evidence", row_shares=[3, 1]),
                rrb.Vertical(
                    world_view("Graph and node motion", [f"{MAP}/pgo/event/**", f"{MAP}/pose_graph", f"{MAP}/loops"]),
                    rrb.TimeSeriesView(origin=f"{STATS}/pgo", name="Solve summary"), name="Correction", row_shares=[3, 1],
                ),
            ), event_view(), row_shares=[4, 1],
        )),
        ("Final map & global BA", rrb.Tabs(
            world_view("Final map and paths", [*map_contents, f"{MAP}/gba/**"], trails=True),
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
