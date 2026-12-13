"""The SlamViewer layouts (live and replay), after dataforge's ARKitScenes rig layout (``arkitscenes_blueprint.capture_layout``,
``blueprints.rig_blueprint``): a large 3D view of the world with slam-rs's and ARKit's trails beside the camera pane, over
the IMU plots, with the tracker's numbers in a thin strip. The app opens the file that matches its screen's orientation.

Entity paths are crates/slam-rs-ios/src/viz.rs ``paths`` (the dataforge schema). Writes ``slam_viewer_{portrait,landscape}.rbl``.

    pixi run -e slam-rs-dev --frozen python packages/slam-rs/apple/host/live_blueprint.py --out packages/slam-rs/apple/blueprints
"""

from dataclasses import dataclass
from pathlib import Path

import rerun as rr
import rerun.blueprint as rrb
import tyro

APPLICATION_ID: str = "slam_rs_ipad"
"""The recordings' application id (viz.rs): a blueprint applies to every recording of it."""
TIMELINE: str = "video_time"
RIG: str = "/world/rig_00"
PINHOLE: str = f"{RIG}/cam_00/pinhole"
IMU: str = f"{RIG}/imu_00"
RUNS: tuple[str, ...] = ("slam_rs", "arkit")
"""Pose sources: slam-rs always, ARKit in the side-by-side mode."""
TRAIL_WINDOW_S: float = 10.0
"""dataforge's TRAIL_WINDOW_S: the bright part of a path."""
TRAIL_RADIUS_UI_POINTS: float = 2.5
TRAJECTORY_RADIUS_UI_POINTS: float = 1.0
FLOOR_M: float = -1.2
"""The live world starts at the iPad (z up): dataforge's ARKitScenes floor estimate, 1.2 m below the start."""


@dataclass(frozen=True, slots=True)
class Config:
    out: Path
    """Directory the two .rbl files are written to."""


def trail_window() -> rrb.VisibleTimeRanges:
    """The last ``TRAIL_WINDOW_S`` before the cursor: trail segments logged at their own time accumulate into a trail."""
    return rrb.VisibleTimeRanges(
        [rrb.VisibleTimeRange(TIMELINE, start=rrb.TimeRangeBoundary.cursor_relative(seconds=-TRAIL_WINDOW_S), end=rrb.TimeRangeBoundary.cursor_relative())]
    )


def world_view() -> rrb.Spatial3DView:
    """The world: the camera frustum with the live image, both paths (dim whole, bright trail) and slam-rs's landmarks."""
    overrides: dict[str, list] = {}
    for run in RUNS:
        overrides[f"/world/runs/{run}/trail"] = [trail_window(), rr.LineStrips3D.from_fields(radii=rr.Radius.ui_points(TRAIL_RADIUS_UI_POINTS))]
        overrides[f"/world/runs/{run}/trajectory"] = [rr.LineStrips3D.from_fields(radii=rr.Radius.ui_points(TRAJECTORY_RADIUS_UI_POINTS))]
    return rrb.Spatial3DView(
        name="World: slam-rs (blue) and ARKit (orange)",
        origin="/world",
        contents=["$origin/**", f"- {IMU}/**"],
        line_grid=rrb.archetypes.LineGrid3D(visible=True, plane=rr.components.Plane3D.XY.with_distance(FLOOR_M)),
        overrides=overrides,
    )


def camera_pane() -> rrb.Spatial2DView:
    """The wide camera as slam-rs sees it (gray, 640x480, sensor orientation) with its tracked features."""
    return rrb.Spatial2DView(name="wide (slam-rs input, tracks)", origin=PINHOLE, contents=[f"{PINHOLE}/**"])


def bottom_row() -> rrb.Horizontal:
    """The IMU plots, then the tracker's timing and the readout: small, one row."""
    return rrb.Horizontal(
        rrb.TimeSeriesView(name="Gyroscope", origin=IMU, contents=f"{IMU}/gyro", plot_legend=rrb.PlotLegend(visible=False)),
        rrb.TimeSeriesView(name="Accelerometer", origin=IMU, contents=f"{IMU}/accel", plot_legend=rrb.PlotLegend(visible=False)),
        rrb.TimeSeriesView(name="track / worker ms", origin="/stats", contents=["/stats/track_ms", "/stats/worker_ms"], plot_legend=rrb.PlotLegend(visible=False)),
        rrb.TextDocumentView(name="readout", origin="/stats/readout"),
        column_shares=[2, 2, 2, 3],
    )


def blueprint(*, portrait: bool) -> rrb.Blueprint:
    """Landscape: 3D beside the camera (dataforge's 3:2 split), over the bottom row. Portrait: the 3D view over the camera
    pane (a 4:3 image fills the width), over the bottom row."""
    if portrait:
        body = rrb.Vertical(world_view(), camera_pane(), bottom_row(), row_shares=[5, 4, 2])
    else:
        body = rrb.Vertical(rrb.Horizontal(world_view(), camera_pane(), column_shares=[3, 2]), bottom_row(), row_shares=[4, 1])
    return rrb.Blueprint(
        body,
        rrb.TimePanel(timeline=TIMELINE, state="collapsed"),
        rrb.BlueprintPanel(state="hidden"),
        rrb.SelectionPanel(state="hidden"),
        auto_layout=False,
        auto_views=False,
    )


def main(config: Config) -> None:
    config.out.mkdir(parents=True, exist_ok=True)
    for name, portrait in (("portrait", True), ("landscape", False)):
        path = config.out / f"slam_viewer_{name}.rbl"
        blueprint(portrait=portrait).save(APPLICATION_ID, str(path))
        print(path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    main(tyro.cli(Config))
