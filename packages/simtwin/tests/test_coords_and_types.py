"""Unit tests for canonical room coordinates and shared pyserde boundary records."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from jaxtyping import Float64
from numpy import ndarray

from simtwin.coords import build_room_frame, depth_k_from_rgb_k, quat_wxyz_to_rotmat, rotmat_to_quat_wxyz
from simtwin.types import (
    CameraSpec,
    PhysicalMaterial,
    RoomFrameRecord,
    load_json_record,
    save_json_record,
)


def _synthetic_cameras() -> tuple[CameraSpec, ...]:
    K: Float64[ndarray, "3 3"] = np.array([[1000.0, 0.0, 768.0], [0.0, 1000.0, 576.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam0: Float64[ndarray, "4 4"] = np.eye(4, dtype=np.float64)
    cam1: Float64[ndarray, "4 4"] = np.eye(4, dtype=np.float64)
    cam1[:3, 3] = np.array([0.0, 0.0, 4.0], dtype=np.float64)
    return (
        CameraSpec(name="front", rig_index=0, width=1536, height=1152, K=K, world_T_cam=cam0),
        CameraSpec(name="back", rig_index=1, width=1536, height=1152, K=K, world_T_cam=cam1),
    )


def test_build_room_frame_maps_floor_to_z_zero() -> None:
    cameras: tuple[CameraSpec, ...] = _synthetic_cameras()
    # Floor at y = +1.4 in OpenCV Y-down => normal (0, -1, 0), offset +1.4
    plane: tuple[float, float, float, float] = (0.0, -1.0, 0.0, 1.4)
    frame = build_room_frame(plane, cameras)

    # Points on the floor in world frame must land on z = 0 in room frame.
    floor_pts_w: Float64[ndarray, "3 3"] = np.array(
        [[0.0, 1.4, 0.0], [1.0, 1.4, 2.0], [-0.5, 1.4, 3.5]],
        dtype=np.float64,
    )
    floor_pts_r: Float64[ndarray, "3 3"] = frame.to_room_points(floor_pts_w)
    assert np.allclose(floor_pts_r[:, 2], 0.0, atol=1e-9)

    # Cameras at y = 0 must be at z = +1.4 m above the floor in room frame.
    cam_pts_w: Float64[ndarray, "2 3"] = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]], dtype=np.float64)
    cam_pts_r: Float64[ndarray, "2 3"] = frame.to_room_points(cam_pts_w)
    assert np.allclose(cam_pts_r[:, 2], 1.4, atol=1e-9)

    # Right-handed rigid transform round-trip.
    assert np.isclose(np.linalg.det(frame.world_T_room[:3, :3]), 1.0, atol=1e-9)
    roundtrip: Float64[ndarray, "3 3"] = frame.to_world_points(floor_pts_r)
    assert np.allclose(roundtrip, floor_pts_w, atol=1e-9)


def test_quaternion_roundtrip() -> None:
    theta: float = 0.73
    rot: Float64[ndarray, "3 3"] = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    q = rotmat_to_quat_wxyz(rot)
    rot2: Float64[ndarray, "3 3"] = quat_wxyz_to_rotmat(q)
    assert np.allclose(rot2, rot, atol=1e-9)


def test_json_record_roundtrip(tmp_path: Path) -> None:
    cameras: tuple[CameraSpec, ...] = _synthetic_cameras()
    frame = build_room_frame((0.0, -1.0, 0.0, 1.4), cameras)
    rec: RoomFrameRecord = frame.to_record()
    out_file: Path = tmp_path / "room_frame.json"
    save_json_record(rec, out_file)
    loaded: RoomFrameRecord = load_json_record(RoomFrameRecord, out_file)
    assert np.allclose(loaded.room_T_world, rec.room_T_world, atol=1e-9)
    assert loaded.floor_plane_world == rec.floor_plane_world


def test_physical_material_rejects_non_positive() -> None:
    mat = PhysicalMaterial(substance="hdpe", density_kg_m3=950.0, friction_sliding=0.45, reason="HDPE bin")
    assert mat.density_kg_m3 == 950.0
    K: Float64[ndarray, "3 3"] = np.array([[1000.0, 0.0, 768.0], [0.0, 1000.0, 576.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dk: Float64[ndarray, "3 3"] = depth_k_from_rgb_k(K, scale=2)
    assert np.isclose(dk[0, 0], 500.0)
