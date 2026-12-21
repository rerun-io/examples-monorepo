import pytest

import exoego_schema as schema
from exoego_schema import (
    EXOEGO_SCHEMA_VERSION,
    ROBOT_TIMELINE,
    TIMELINE,
    accel_path,
    cam_path,
    capture_property,
    control_points_path,
    cp_uv_path,
    field_path,
    gyro_path,
    heading_path,
    imu_path,
    luma_path,
    mag_path,
    pinhole_path,
    rig_path,
    run_path,
    trail_path,
    trajectory_path,
    video_path,
)


def test_timeline_and_schema_version_match_exoego_v2() -> None:
    assert TIMELINE == "video_time"
    assert ROBOT_TIMELINE == "robot_time"
    assert EXOEGO_SCHEMA_VERSION == "exoego:v2"


def test_entity_paths_are_zero_padded_exoego_v2() -> None:
    assert rig_path(0) == "/world/rig_00"
    assert cam_path(0, 3) == "/world/rig_00/cam_03"
    assert pinhole_path(1, 0) == "/world/rig_01/cam_00/pinhole"
    assert video_path(1, 0) == "/world/rig_01/cam_00/pinhole/video"
    assert luma_path(1, 0) == "/world/rig_01/cam_00/pinhole/luma"
    assert imu_path(0, 0) == "/world/rig_00/imu_00"
    assert gyro_path(0, 0) == "/world/rig_00/imu_00/gyro"
    assert accel_path(0, 0) == "/world/rig_00/imu_00/accel"
    assert mag_path(0, 1) == "/world/rig_00/mag_01"
    assert field_path(0, 1) == "/world/rig_00/mag_01/field"
    assert heading_path(0, 1) == "/world/rig_00/mag_01/heading"


def test_indices_must_be_nonnegative() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        rig_path(-1)


def test_capture_property_keys() -> None:
    assert capture_property("num_frames") == "property:capture:num_frames"
    assert capture_property("schema") == "property:capture:schema"


def test_run_paths_are_nested_below_the_source() -> None:
    assert run_path("basalt") == "/world/runs/basalt"
    assert trajectory_path("basalt") == "/world/runs/basalt/trajectory"
    assert trail_path("basalt") == "/world/runs/basalt/trail"


def test_surveyed_control_points_live_under_the_world_gt_node() -> None:
    """exoego:v2 §5 keeps ground truth at ``/world/gt/...``, independent of the rig layout."""
    assert control_points_path() == "/world/gt/control_points"


def test_control_point_detections_hang_off_the_camera_that_saw_them() -> None:
    """A 2D detection is a per-camera derived quantity, so it sits under that camera's pinhole."""
    assert cp_uv_path(0, 1) == "/world/rig_00/cam_01/pinhole/cp_uv"
    assert cp_uv_path(0, 1).startswith(pinhole_path(0, 1))
    with pytest.raises(ValueError, match="non-negative"):
        cp_uv_path(0, -1)


def test_magnetometer_is_a_peer_sensor_of_the_imu() -> None:
    """exoego:v2 hangs every sensor off the rig, never off another sensor."""
    assert mag_path(2, 0).rsplit("/", 1)[0] == rig_path(2)
    with pytest.raises(ValueError, match="non-negative"):
        mag_path(0, -1)


def test_ground_truth_body_hand_and_quality_paths_sit_under_world_gt_or_their_rig() -> None:
    """Shipped fits and flags are ground truth (``/world/gt``); a rig's own tracking quality stays on that rig."""
    assert schema.hand_mano_path("left") == "/world/gt/hands/left/mano"
    assert schema.body_path("smpl") == "/world/gt/body/smpl"
    assert schema.body_path("mesh") == "/world/gt/body/mesh"
    assert schema.rig_quality_path(0) == "/world/rig_00/quality"
    assert schema.quality_flag_path(0, 2, "occluded") == "/world/gt/quality/rig_00/cam_02/occluded"
    with pytest.raises(ValueError, match="non-negative"):
        schema.quality_flag_path(0, -1, "occluded")


def test_a_person_carries_its_body_contact_and_markers_while_each_camera_carries_what_it_sees_of_them() -> None:
    """The people tree of the spec's People section: per-person ground truth under ``/world/gt/people``, per-camera views
    (masks, projections, vertex visibility) under that camera's pinhole, keyed by the same ``person_NN``."""
    assert schema.person_path(3) == "/world/gt/people/person_03"
    assert schema.person_body_path(3, "smplx") == "/world/gt/people/person_03/body/smplx"
    assert schema.person_floor_contact_path(3) == "/world/gt/people/person_03/contact/floor"
    assert schema.person_contact_path(3, 1) == "/world/gt/people/person_03/contact/person_01"
    assert schema.person_mask_path(2, 0, 3) == "/world/rig_02/cam_00/pinhole/masks/person_03"
    assert schema.person_visibility_path(2, 0, 3) == "/world/rig_02/cam_00/pinhole/visibility/person_03"
    with pytest.raises(ValueError, match="non-negative"):
        schema.person_contact_path(0, -1)


def test_coco133_prediction_paths_preserve_shipped_defaults() -> None:
    assert schema.coco133_xyz_path() == "/world/gt/coco133_xyz"
    assert schema.coco133_xyz_path(pred="rtmw_triangulated") == "/world/pred/rtmw_triangulated/coco133_xyz"
    assert schema.coco133_uv_path(2, 0) == "/world/rig_02/cam_00/pinhole/coco133_uv"
    assert schema.coco133_uv_path(2, 0, pred="sapiens2") == "/world/rig_02/cam_00/pinhole/pred/sapiens2/coco133_uv"


def test_shipped_scene_geometry_sits_under_world_gt_and_a_methods_boxes_under_its_pred_root() -> None:
    """§5 env mesh and §17 3D boxes: one entity each for the whole scene; a model's boxes mirror gt under /world/pred/<name>."""
    assert schema.env_mesh_path() == "/world/gt/env_mesh"
    assert schema.boxes3d_path() == "/world/gt/boxes"
