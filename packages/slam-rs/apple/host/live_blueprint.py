"""Generate mode-aware SlamViewer blueprints (``slam_viewer_{slam,arkit}_{portrait,landscape}.rbl``).

- ``slam`` (Catalog streaming and Live slam-rs-only): 3D view shows slam-rs trajectory (blue) and landmarks (orange),
  with no ARKit legend.
- ``arkit`` (Live side-by-side with ARKit): 3D view shows slam-rs (blue), ARKit's rig (orange), and landmarks (yellow).

Run:
    pixi run -e slam-rs-dev --frozen python packages/slam-rs/apple/host/live_blueprint.py --out packages/slam-rs/apple/blueprints
"""

from dataclasses import dataclass
from pathlib import Path

import rerun as rr
import rerun.blueprint as rrb
import tyro

APPLICATION_ID: str = "ipad-live"
"""Application id shared by live layers and catalog runs so each blueprint applies to every recording."""
TIMELINE: str = "video_time"
RIG: str = "/world/rig_00"
PINHOLE: str = f"{RIG}/cam_00/pinhole"
IMU: str = f"{RIG}/imu_00"
TRAIL_WINDOW_S: float = 10.0
TRAIL_RADIUS_UI_POINTS: float = 2.5
TRAJECTORY_RADIUS_UI_POINTS: float = 1.0
FLOOR_M: float = -1.2


@dataclass(frozen=True, slots=True)
class Config:
    out: Path
    """Directory the four mode-specific .rbl files are written to."""


def trail_window() -> rrb.VisibleTimeRanges:
    return rrb.VisibleTimeRanges(
        [
            rrb.VisibleTimeRange(
                TIMELINE,
                start=rrb.TimeRangeBoundary.cursor_relative(seconds=-TRAIL_WINDOW_S),
                end=rrb.TimeRangeBoundary.cursor_relative(),
            )
        ]
    )


def world_view(*, with_arkit: bool) -> rrb.Spatial3DView:
    runs: tuple[str, ...] = ("slam_rs", "rig_00") if with_arkit else ("slam_rs",)
    overrides: dict[str, list] = {}
    for run in runs:
        overrides[f"/world/runs/{run}/trail"] = [
            trail_window(),
            rr.LineStrips3D.from_fields(radii=rr.Radius.ui_points(TRAIL_RADIUS_UI_POINTS)),
        ]
        overrides[f"/world/runs/{run}/trajectory"] = [
            rr.LineStrips3D.from_fields(radii=rr.Radius.ui_points(TRAJECTORY_RADIUS_UI_POINTS)),
        ]
    title: str = (
        "World: slam-rs (blue), ARKit rig (orange) & landmarks (yellow)"
        if with_arkit
        else "World: slam-rs trajectory (blue) & landmarks (orange)"
    )
    return rrb.Spatial3DView(
        name=title,
        origin="/world",
        contents=["$origin/**", f"- {IMU}/**"],
        line_grid=rrb.archetypes.LineGrid3D(visible=True, plane=rr.components.Plane3D.XY.with_distance(FLOOR_M)),
        overrides=overrides,
    )


def camera_pane() -> rrb.Spatial2DView:
    return rrb.Spatial2DView(name="Camera (tracked keypoints)", origin=PINHOLE, contents=[f"{PINHOLE}/**"])


def bottom_row() -> rrb.Horizontal:
    return rrb.Horizontal(
        rrb.TimeSeriesView(name="Gyroscope", origin=IMU, contents=f"{IMU}/gyro", plot_legend=rrb.PlotLegend(visible=False)),
        rrb.TimeSeriesView(name="Accelerometer", origin=IMU, contents=f"{IMU}/accel", plot_legend=rrb.PlotLegend(visible=False)),
    )


def blueprint(*, portrait: bool, with_arkit: bool) -> rrb.Blueprint:
    if portrait:
        body = rrb.Vertical(world_view(with_arkit=with_arkit), camera_pane(), bottom_row(), row_shares=[5, 4, 2])
    else:
        body = rrb.Vertical(
            rrb.Horizontal(world_view(with_arkit=with_arkit), camera_pane(), column_shares=[3, 2]),
            bottom_row(),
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


def main(config: Config) -> None:
    config.out.mkdir(parents=True, exist_ok=True)
    for mode, with_arkit in (("slam", False), ("arkit", True)):
        for orient, portrait in (("portrait", True), ("landscape", False)):
            path: Path = config.out / f"slam_viewer_{mode}_{orient}.rbl"
            blueprint(portrait=portrait, with_arkit=with_arkit).save(APPLICATION_ID, str(path))
            print(path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    main(tyro.cli(Config))
