"""Tests for the unified camera-following SLAM blueprints in :mod:`slam_rs.blueprint`."""

from __future__ import annotations

import pytest
import rerun as rr
import rerun.blueprint as rrb

from slam_rs.blueprint import (
    CAMERA,
    CHASE_DISTANCE_M,
    CHASE_RISE,
    DIM_TRAJECTORY_COLOR,
    IMU,
    KEYPOINTS,
    PINHOLE,
    RIG,
    SLAM_TRAIL,
    SLAM_TRAJECTORY,
    TIMELINE,
    TRACKS,
    TRAIL_RADIUS_UI_POINTS,
    TRAJECTORY_RADIUS_UI_POINTS,
    chase_eye_controls,
    slam_viewer_blueprint,
    slam_world_view,
)


def _views_of(node: rrb.Container | rrb.View) -> list[rrb.View]:
    if isinstance(node, rrb.api.Container):
        return [view for child in node.contents for view in _views_of(child)]
    return [node]


def _tracking_entity(view: rrb.Spatial3DView) -> str:
    eye: object = view.properties.get("EyeControls3D")
    assert isinstance(eye, rrb.EyeControls3D)
    assert eye.tracking_entity is not None
    values: list[str] = eye.tracking_entity.as_arrow_array().to_pylist()
    assert len(values) == 1
    return values[0]


def test_blueprint_matches_dataforge_schema_and_chase_constants() -> None:
    """Keep slam_rs.blueprint locked to dataforge.blueprints and exoego:v2 paths."""
    dataforge_blueprints = pytest.importorskip("dataforge.blueprints", reason="dataforge is linux-only")
    dataforge_schema = pytest.importorskip("dataforge.schema", reason="dataforge is linux-only")

    assert TIMELINE == dataforge_schema.TIMELINE
    assert dataforge_schema.rig_path(0) == RIG
    assert dataforge_schema.cam_path(0, 0) == CAMERA
    assert dataforge_schema.pinhole_path(0, 0) == PINHOLE
    assert dataforge_schema.imu_path(0, 0) == IMU
    assert dataforge_schema.trail_path(dataforge_schema.SLAM_RS_SOURCE) == SLAM_TRAIL
    assert dataforge_schema.trajectory_path(dataforge_schema.SLAM_RS_SOURCE) == SLAM_TRAJECTORY
    assert CHASE_RISE == dataforge_blueprints.CHASE_RISE
    assert DIM_TRAJECTORY_COLOR == dataforge_blueprints.DIM_TRAJECTORY_COLOR
    assert TRAIL_RADIUS_UI_POINTS == dataforge_blueprints.TRAIL_RADIUS_UI_POINTS
    assert TRAJECTORY_RADIUS_UI_POINTS == dataforge_blueprints.DIM_TRAJECTORY_RADIUS_UI_POINTS

    expected_eye: rrb.EyeControls3D = dataforge_blueprints.chase_eye_controls(
        dataforge_blueprints.ChaseEye(world_up="z", distance_m=CHASE_DISTANCE_M),
        dataforge_schema.SLAM_RS_SOURCE,
    )
    actual_eye: rrb.EyeControls3D = chase_eye_controls()
    assert actual_eye.tracking_entity is not None and expected_eye.tracking_entity is not None
    assert actual_eye.tracking_entity.as_arrow_array() == expected_eye.tracking_entity.as_arrow_array()
    assert actual_eye.position is not None and expected_eye.position is not None
    assert actual_eye.position.as_arrow_array() == expected_eye.position.as_arrow_array()
    assert actual_eye.eye_up is not None and expected_eye.eye_up is not None
    assert actual_eye.eye_up.as_arrow_array() == expected_eye.eye_up.as_arrow_array()


@pytest.mark.parametrize("portrait", [True, False])
def test_slam_viewer_blueprint_tracks_slam_trail_and_keeps_arkit_inert(portrait: bool) -> None:
    """Unified SlamViewer blueprint covers World (following camera), Camera, Gyroscope, Accelerometer."""
    bp: rrb.Blueprint = slam_viewer_blueprint(portrait=portrait)
    views: list[rrb.View] = _views_of(bp.root_container)
    assert [str(v.origin) for v in views] == ["/world", PINHOLE, IMU, IMU]
    world: rrb.View = views[0]
    assert isinstance(world, rrb.Spatial3DView)
    assert _tracking_entity(world) == SLAM_TRAIL
    assert isinstance(world.contents, list)
    assert f"- {TRACKS}/**" in world.contents
    assert f"- {KEYPOINTS}/**" in world.contents
    assert sorted(str(path) for path in world.visualizer_overrides) == [
        "/world/runs/rig_00/trail",
        "/world/runs/rig_00/trajectory",
        SLAM_TRAIL,
        SLAM_TRAJECTORY,
    ]


def test_vio_blueprint_shares_chase_eye_controls() -> None:
    """Python slam-rs replay (vio_blueprint) tracks the same SLAM trail as SlamViewer."""
    vio_log = pytest.importorskip("slam_rs.vio_log", reason="vio_log requires catalog dependencies")
    bp: rrb.Blueprint = vio_log.vio_blueprint((0, 1))
    world: rrb.View = _views_of(bp.root_container)[0]
    assert isinstance(world, rrb.Spatial3DView)
    assert _tracking_entity(world) == SLAM_TRAIL


def test_slam_world_view_accepts_extra_overrides_for_external_viewers() -> None:
    """External viewers (e.g. K1) can layer extra overrides/contents on top of slam_world_view."""
    view: rrb.Spatial3DView = slam_world_view(
        name="K1 Live SLAM",
        contents=("+ /world/**", "- /world/rig_00/cam_00/pinhole/luma"),
        extra_overrides={"/world/runs/slam_rs/landmarks": rr.Points3D.from_fields(radii=0.02)},
    )
    assert _tracking_entity(view) == SLAM_TRAIL
    assert "/world/runs/slam_rs/landmarks" in {str(path) for path in view.visualizer_overrides}
