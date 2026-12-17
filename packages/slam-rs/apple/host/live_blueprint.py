"""Generate unified camera-following SlamViewer blueprints (``slam_viewer_{portrait,landscape}.rbl``).

One blueprint serves all SlamViewer modes — Live (`slam-rs` only or side-by-side with `ARKit`) and Catalog/Replay
streaming. Overrides for ARKit's ``/world/runs/rig_00/{trail,trajectory}`` are inert when absent, and the 3D view's
orbital eye tracks ``/world/runs/slam_rs/trail`` over a sliding window — the exact ``chase_eye_controls`` mechanism
used across ``dataforge.blueprints``.

Run:
    pixi run -e slam-rs-dev --frozen python packages/slam-rs/apple/host/live_blueprint.py --out packages/slam-rs/apple/blueprints
"""

from dataclasses import dataclass
from pathlib import Path

import rerun as rr
import rerun.blueprint as rrb
import tyro

APPLICATION_ID: str = "ipad-live"
"""Application id shared by live layers and catalog runs so the blueprint applies to every recording."""
TIMELINE: str = "video_time"
RIG: str = "/world/rig_00"
CAMERA: str = f"{RIG}/cam_00"
PINHOLE: str = f"{CAMERA}/pinhole"
IMU: str = f"{RIG}/imu_00"
SLAM_TRAIL: str = "/world/runs/slam_rs/trail"
TRAIL_WINDOW_S: float = 1.5
"""Short sliding trail window so the tracked trail's bounding box stays near the camera pinhole at walking speed."""
TRAIL_RADIUS_UI_POINTS: float = 2.5
TRAJECTORY_RADIUS_UI_POINTS: float = 1.0
CHASE_DISTANCE_M: float = 3.5
"""Orbital follow distance behind/above the trail, keeping the pinhole frustum and recent trail framed."""
CHASE_RISE: float = 0.6
"""Eye elevation ratio (``dataforge.blueprints.CHASE_RISE``): looks down at ~31 degrees."""
FLOOR_M: float = -1.2


@dataclass(frozen=True, slots=True)
class Config:
    out: Path
    """Directory the unified portrait and landscape .rbl files are written to."""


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


def chase_eye_controls() -> rrb.EyeControls3D:
    """Orbital eye that follows ``SLAM_TRAIL`` over the Z-up ground grid (``dataforge.blueprints.chase_eye_controls``).

    Tracking the sliding trail (not the rig transform or pinhole) matches every ``dataforge`` rig/SLAM blueprint:
    an orbital eye tracks an entity via its bounding box, so tracking the last ``TRAIL_WINDOW_S`` of motion keeps
    the camera frustum, trail, and nearby map framed at any motion scale without snapping into first-person pinhole
    projection or zooming onto a zero-radius point.
    """
    return rrb.EyeControls3D(
        kind=rrb.Eye3DKind.Orbital,
        tracking_entity=SLAM_TRAIL,
        position=[0.0, -CHASE_DISTANCE_M, CHASE_DISTANCE_M * CHASE_RISE],
        look_target=[0.0, 0.0, 0.0],
        eye_up=[0.0, 0.0, 1.0],
    )


def world_view() -> rrb.Spatial3DView:
    # Overrides for rig_00 (ARKit) are inert when ARKit is off or in catalog/replay mode (same pattern as dataforge.blueprints).
    overrides: dict[str, object] = {}
    for run in ("slam_rs", "rig_00"):
        overrides[f"/world/runs/{run}/trail"] = [
            trail_window(),
            rr.LineStrips3D.from_fields(radii=rr.Radius.ui_points(TRAIL_RADIUS_UI_POINTS)),
        ]
        overrides[f"/world/runs/{run}/trajectory"] = [
            rr.LineStrips3D.from_fields(radii=rr.Radius.ui_points(TRAJECTORY_RADIUS_UI_POINTS)),
        ]
    return rrb.Spatial3DView(
        name="World (following camera)",
        origin="/world",
        contents=["$origin/**", f"- {IMU}/**"],
        line_grid=rrb.archetypes.LineGrid3D(visible=True, plane=rr.components.Plane3D.XY.with_distance(FLOOR_M)),
        eye_controls=chase_eye_controls(),
        overrides=overrides,  # type: ignore[arg-type]
    )


def camera_pane() -> rrb.Spatial2DView:
    return rrb.Spatial2DView(name="Camera (tracked keypoints)", origin=PINHOLE, contents=[f"{PINHOLE}/**"])


def bottom_row() -> rrb.Horizontal:
    return rrb.Horizontal(
        rrb.TimeSeriesView(name="Gyroscope", origin=IMU, contents=f"{IMU}/gyro", plot_legend=rrb.PlotLegend(visible=False)),
        rrb.TimeSeriesView(name="Accelerometer", origin=IMU, contents=f"{IMU}/accel", plot_legend=rrb.PlotLegend(visible=False)),
    )


def blueprint(*, portrait: bool) -> rrb.Blueprint:
    if portrait:
        body = rrb.Vertical(world_view(), camera_pane(), bottom_row(), row_shares=[5, 4, 2])
    else:
        body = rrb.Vertical(
            rrb.Horizontal(world_view(), camera_pane(), column_shares=[3, 2]),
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
    for stale in config.out.glob("slam_viewer_*.rbl"):
        stale.unlink()
    for orient, portrait in (("portrait", True), ("landscape", False)):
        path: Path = config.out / f"slam_viewer_{orient}.rbl"
        blueprint(portrait=portrait).save(APPLICATION_ID, str(path))
        print(path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    main(tyro.cli(Config))
