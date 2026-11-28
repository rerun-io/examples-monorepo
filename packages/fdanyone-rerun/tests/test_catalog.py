"""Unit tests for the run's catalog layout (no GPU, no catalog server)."""

import math

import numpy as np
import pytest
import rerun as rr
import rerun.chunk as rrc


def _look_from(yaw_deg: float, pitch_deg: float, distance: float = 2.5) -> np.ndarray:
    """world_T_cam of an OpenCV camera on a ring around the origin, looking at it (world Y up)."""
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    forward = np.array([math.sin(yaw) * math.cos(pitch), -math.sin(pitch), -math.cos(yaw) * math.cos(pitch)])
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, down, forward], axis=1)
    pose[:3, 3] = -forward * distance
    return pose


def test_segment_id_names_clip_views_seed_and_run() -> None:
    from fdanyone_rerun.catalog import clip_name, segment_id

    assert segment_id("pexels-2785536", 6, 42, "3fa2c1") == "pexels-2785536__v06-seed42-3fa2c1"
    assert segment_id("pexels-2785536", 18, 7, "000000") == "pexels-2785536__v18-seed7-000000"
    with pytest.raises(ValueError, match="clip name"):
        segment_id("Pexels 2785536", 6, 42, "3fa2c1")
    with pytest.raises(ValueError, match="run id"):
        segment_id("pexels-2785536", 6, 42, "3FA2C1")
    assert clip_name("2785536-uhd_2160_3840_25fps") == "2785536-uhd-2160-3840-25fps"
    with pytest.raises(ValueError):
        clip_name("___")


def test_the_live_entities_are_what_the_rig_reader_parses() -> None:
    from simplecv.catalog_rig_layout import CatalogComponent, parse_rig_layout

    from fdanyone_rerun.catalog import camera_entity, pinhole_entity

    components: list[CatalogComponent] = []
    for view in range(18):
        components += [
            CatalogComponent.parse(camera_entity(view), "Transform3D:mat3x3", True),
            CatalogComponent.parse(pinhole_entity(view), "Pinhole:image_from_camera", True),
            CatalogComponent.parse(f"{pinhole_entity(view)}/video", "VideoStream:sample", False),
        ]
    layout = parse_rig_layout(components)
    assert [camera.name for camera in layout.cameras] == [f"rig_{view:02d}/cam_00" for view in range(18)]
    assert all(camera.has_calibration and not camera.rig_is_moving for camera in layout.cameras)


@pytest.mark.parametrize(("yaw", "pitch"), [(0.0, 15.0), (60.0, 15.0), (300.0, -10.0), (180.0, 45.0)])
def test_view_pose_recovers_ring_yaw_and_pitch(yaw: float, pitch: float) -> None:
    from fdanyone_rerun.catalog import view_pose

    pose = view_pose(_look_from(yaw, pitch))
    assert pose.yaw_deg == pytest.approx(yaw, abs=1e-3)
    assert pose.pitch_deg == pytest.approx(pitch, abs=1e-3)


def test_cam_T_world_inverts_the_pose() -> None:
    from fdanyone_rerun.catalog import cam_T_world

    pose = _look_from(37.0, 20.0)
    np.testing.assert_allclose(cam_T_world(pose) @ pose, np.eye(4), atol=1e-12)
    # The origin (the subject) sits in front of the camera, on its optical axis.
    np.testing.assert_allclose(cam_T_world(pose) @ [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 2.5, 1.0], atol=1e-12)


def test_camera_chunks_store_cam_T_world_as_the_calibration_reader_expects() -> None:
    from simplecv.catalog_calibration import camera_models_from_static_table

    from fdanyone_rerun.catalog import camera_chunks

    pose = _look_from(120.0, 15.0)
    intrinsics = np.array([[1664.0, 0.0, 352.0], [0.0, 1664.0, 640.0], [0.0, 0.0, 1.0]])
    pinhole = rrc.Chunk.from_columns(
        "/world/rig_04/cam_00/pinhole", indexes=[], columns=rr.Pinhole.columns(image_from_camera=[intrinsics], resolution=[[704.0, 1280.0]])
    )
    table = rrc.ChunkStore.from_chunks([*camera_chunks(4, pose), pinhole]).reader(index=None).to_arrow_table()
    parsed = camera_models_from_static_table(table, ["/world/rig_04/cam_00"], "test")["/world/rig_04/cam_00"].pinhole
    assert parsed.extrinsics.cam_R_world is not None and parsed.extrinsics.cam_t_world is not None
    assert parsed.intrinsics.k_matrix is not None
    np.testing.assert_allclose(parsed.extrinsics.cam_R_world, pose[:3, :3].T, atol=1e-6)
    np.testing.assert_allclose(parsed.extrinsics.cam_t_world, -pose[:3, :3].T @ pose[:3, 3], atol=1e-6)
    np.testing.assert_allclose(parsed.intrinsics.k_matrix, intrinsics)
    assert table.column("/world/rig_04/cam_00:yaw_deg").to_pylist()[0] == [pytest.approx(120.0, abs=1e-3)]
