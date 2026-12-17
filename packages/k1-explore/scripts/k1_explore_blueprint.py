"""Idiomatic 4-pane Rerun 0.46.1 blueprint for K1 offline frontier exploration (`packages/k1-explore`).

Layout:
- Left (large 3D): `/world` — K1 22-DoF URDF, left H.265 camera frustum + 10-bit RGB-D depth cloud,
  SLAM trajectory & cursor-relative trail, 3D floor occupancy mesh, RANSAC ground plane,
  3D frontier centroids, next-goal arrow, and A* planned path.
- Right column:
  - Top: 2D Top-Down Navigation Costmap + Trail + Frontiers + A* Planned Path (`/world/runs/k1_explore/map_2d`).
  - Middle: K1 Left Camera 30 fps H.265 `VideoStream` + SLAM keypoints (`/world/rig_00/cam_00/pinhole`).
  - Bottom: Exploration & Ground-Plane Metrics (`known_free_m2`, `occupied_m2`, `frontier_count`, `planned_path_m`, `ground_plane_z`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import rerun as rr
import rerun.blueprint as rrb

VIDEO_TIME: str = "video_time"
RIG: str = "/world/rig_00"
CAM_RIGHT: str = "/world/rig_00/cam_01"
PINHOLE_LEFT: str = "/world/rig_00/cam_00/pinhole"
DEPTH: str = "/world/rig_00/cam_00/pinhole/depth"
KPTS_LEFT: str = "/world/rig_00/cam_00/pinhole/slam_keypoints"
KPTS_RIGHT: str = "/world/rig_00/cam_01/pinhole/slam_keypoints"
TRAJECTORY: str = "/world/runs/slam_rs/trajectory"
TRAIL: str = "/world/runs/slam_rs/trail"
EXPLORE_ROOT: str = "/world/runs/k1_explore"
MAP_2D: str = "/world/runs/k1_explore/map_2d"
METRICS: str = "/world/runs/k1_explore/metrics"


def _cursor_window(start_s: float | None) -> rrb.VisibleTimeRanges:
    start: rrb.TimeRangeBoundary = (
        rrb.TimeRangeBoundary.infinite()
        if start_s is None
        else rrb.TimeRangeBoundary.cursor_relative(seconds=-start_s)
    )
    return rrb.VisibleTimeRanges(
        [rrb.VisibleTimeRange(VIDEO_TIME, start=start, end=rrb.TimeRangeBoundary.cursor_relative())]
    )


def build_blueprint(*, follow_rig: bool = False) -> rrb.Blueprint:
    """Build the 4-pane K1 exploration blueprint."""
    eye: rrb.EyeControls3D = (
        rrb.EyeControls3D(
            position=(-2.8, -2.6, 3.8),
            look_target=(0.5, 1.2, -0.3),
            eye_up=(0.0, 0.0, 1.0),
            tracking_entity=RIG,
        )
        if follow_rig
        else rrb.EyeControls3D(
            position=(-4.2, 2.2, 5.2),
            look_target=(0.45, 1.65, -0.35),
            eye_up=(0.0, 0.0, 1.0),
        )
    )

    view_3d = rrb.Spatial3DView(
        origin="/world",
        name="K1 3D Scene · Occupancy Mesh, Ground Plane, Frontiers & A* Plan",
        contents=[
            "+ /world/**",
            f"- {KPTS_LEFT}",
            f"- {KPTS_RIGHT}",
            f"- {CAM_RIGHT}/**",
            f"- {MAP_2D}/**",
            f"- {METRICS}/**",
        ],
        background=rrb.Background(kind=rrb.BackgroundKind.GradientDark),
        overrides={
            TRAJECTORY: [
                _cursor_window(None),
                rr.LineStrips3D.from_fields(colors=(110, 130, 160), radii=rr.Radius.ui_points(1.2)),
            ],
            TRAIL: [
                _cursor_window(12.0),
                rr.LineStrips3D.from_fields(colors=(255, 215, 90), radii=rr.Radius.ui_points(2.8)),
            ],
        },
        eye_controls=eye,
    )

    view_map = rrb.Spatial2DView(
        origin=MAP_2D,
        name="2D Costmap · Trail, Frontiers & A* Path",
        contents=[f"+ {MAP_2D}/**"],
    )

    view_cam = rrb.Spatial2DView(
        origin=PINHOLE_LEFT,
        name="K1 Left Camera (H.265 VideoStream) + Keypoints",
        contents=[f"+ {PINHOLE_LEFT}/**", f"- {DEPTH}"],
    )

    view_metrics = rrb.TimeSeriesView(
        origin=METRICS,
        name="Exploration & Ground-Plane Metrics",
        contents=[
            f"+ {METRICS}/known_free_m2",
            f"+ {METRICS}/frontier_count",
            f"+ {METRICS}/planned_path_m",
            f"+ {METRICS}/ground_plane_z",
        ],
    )

    right_col = rrb.Vertical(view_map, view_cam, view_metrics, row_shares=[1.4, 1.0, 0.85])
    return rrb.Blueprint(
        rrb.Horizontal(view_3d, right_col, column_shares=[1.55, 1.0]),
        rrb.TimePanel(timeline=VIDEO_TIME, state="collapsed"),
        auto_views=False,
        collapse_panels=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-id", default="booster_k1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--follow-rig", action="store_true", help="Track the rig instead of fixed high overview eye.")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    bp = build_blueprint(follow_rig=args.follow_rig)
    bp.save(args.app_id, str(args.out))
    print(f"Saved blueprint -> {args.out} (app_id={args.app_id}, follow_rig={args.follow_rig})")


if __name__ == "__main__":
    main()
