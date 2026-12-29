"""Canonical coordinate frame transforms between dataset world and Z-up room frame.

FORM-HOI stores world coordinates in camera 0's OpenCV RDF frame (+X right,
+Y down, +Z forward). Blender and MuJoCo both operate natively in Z-up with
floor at z = 0 and gravity along (0, 0, -9.81).

`build_room_frame` derives a single deterministic rigid transform
`room_T_world` (and its inverse `world_T_room`) directly from the floor plane
and camera extrinsics so every stage (A, B, C, D, E) agrees to machine
precision from the very first run.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Float32, Float64
from numpy import ndarray

from simtwin.types import CameraSpec, RoomFrameRecord


@dataclass(frozen=True, slots=True)
class RoomFrame:
    """Rigid transform pair between dataset world frame and Z-up room frame."""

    world_T_room: Float64[ndarray, "4 4"]
    """4x4 homogeneous matrix: p_world = world_T_room @ p_room."""
    room_T_world: Float64[ndarray, "4 4"]
    """4x4 homogeneous matrix: p_room = room_T_world @ p_world."""
    floor_plane_world: tuple[float, float, float, float]
    """Normalized floor plane (a, b, c, d) in world frame with +normal pointing UP."""
    origin_world: tuple[float, float, float]
    """Origin of the room frame in dataset world coordinates (lies on floor plane)."""

    def to_room_points(self, pts_world: Float64[ndarray, "n 3"] | Float32[ndarray, "n 3"]) -> Float64[ndarray, "n 3"]:
        """Transform Nx3 points from dataset world frame into Z-up room frame."""
        rot: Float64[ndarray, "3 3"] = self.room_T_world[:3, :3]
        trans: Float64[ndarray, "3"] = self.room_T_world[:3, 3]
        return np.asarray(pts_world, dtype=np.float64) @ rot.T + trans

    def to_world_points(self, pts_room: Float64[ndarray, "n 3"] | Float32[ndarray, "n 3"]) -> Float64[ndarray, "n 3"]:
        """Transform Nx3 points from Z-up room frame into dataset world frame."""
        rot: Float64[ndarray, "3 3"] = self.world_T_room[:3, :3]
        trans: Float64[ndarray, "3"] = self.world_T_room[:3, 3]
        return np.asarray(pts_room, dtype=np.float64) @ rot.T + trans

    def to_room_pose(self, world_T_obj: Float64[ndarray, "4 4"]) -> Float64[ndarray, "4 4"]:
        """Convert a 4x4 object pose from world frame to room frame."""
        return self.room_T_world @ world_T_obj

    def to_world_pose(self, room_T_obj: Float64[ndarray, "4 4"]) -> Float64[ndarray, "4 4"]:
        """Convert a 4x4 object pose from room frame to world frame."""
        return self.world_T_room @ room_T_obj

    def to_record(self) -> RoomFrameRecord:
        """Convert to a pyserde-serializable record."""
        return RoomFrameRecord(
            world_T_room=self.world_T_room.copy(),
            room_T_world=self.room_T_world.copy(),
            floor_plane_world=self.floor_plane_world,
            origin_world=self.origin_world,
        )

    @classmethod
    def from_record(cls, record: RoomFrameRecord) -> RoomFrame:
        """Construct from a pyserde record."""
        return cls(
            world_T_room=np.asarray(record.world_T_room, dtype=np.float64),
            room_T_world=np.asarray(record.room_T_world, dtype=np.float64),
            floor_plane_world=record.floor_plane_world,
            origin_world=record.origin_world,
        )


def build_room_frame(
    floor_plane_world: tuple[float, float, float, float],
    cameras: tuple[CameraSpec, ...],
) -> RoomFrame:
    """Build the canonical Z-up room frame from floor plane and calibrated cameras.

    Conventions:
    - +Z_room is the unit floor normal pointing upward (opposite OpenCV +Y_down).
    - Origin is the orthogonal projection of the mean camera center onto the floor
      plane, placing (0, 0, 0) in the middle of the capture area on the carpet.
    - +Y_room is camera 0's forward (+Z_cam) axis projected onto the floor plane.
    - +X_room = Y_room x Z_room (right-handed; points right from camera 0's view).
    """
    if not cameras:
        raise ValueError("build_room_frame requires at least one camera")

    plane_vec: Float64[ndarray, "4"] = np.asarray(floor_plane_world, dtype=np.float64)
    normal_norm: float = float(np.linalg.norm(plane_vec[:3]))
    if normal_norm <= 1e-8:
        raise ValueError(f"Degenerate floor plane normal: {floor_plane_world}")
    plane_unit: Float64[ndarray, "4"] = plane_vec / normal_norm

    # Ensure normal points upward toward the camera centers (cameras are above the floor).
    cam_centers: Float64[ndarray, "k 3"] = np.stack([c.world_T_cam[:3, 3] for c in cameras], axis=0)
    mean_cam: Float64[ndarray, "3"] = cam_centers.mean(axis=0)
    signed_cam_height: float = float(np.dot(plane_unit[:3], mean_cam) + plane_unit[3])
    if signed_cam_height < 0.0:
        plane_unit = -plane_unit
        signed_cam_height = -signed_cam_height

    z_axis_w: Float64[ndarray, "3"] = plane_unit[:3]
    origin_w: Float64[ndarray, "3"] = mean_cam - signed_cam_height * z_axis_w

    # Project camera 0's forward (+Z_cam) onto the floor plane to form +Y_room.
    cam0_forward_w: Float64[ndarray, "3"] = cameras[0].world_T_cam[:3, 2]
    y_proj: Float64[ndarray, "3"] = cam0_forward_w - float(np.dot(cam0_forward_w, z_axis_w)) * z_axis_w
    y_norm: float = float(np.linalg.norm(y_proj))
    if y_norm <= 1e-6:
        # Fallback if camera 0 looks straight down/up: use camera 0's +X_cam.
        cam0_right_w: Float64[ndarray, "3"] = cameras[0].world_T_cam[:3, 0]
        x_proj: Float64[ndarray, "3"] = cam0_right_w - float(np.dot(cam0_right_w, z_axis_w)) * z_axis_w
        x_axis_w: Float64[ndarray, "3"] = x_proj / float(np.linalg.norm(x_proj))
        y_axis_w: Float64[ndarray, "3"] = np.cross(z_axis_w, x_axis_w)
    else:
        y_axis_w = y_proj / y_norm
        x_axis_w = np.cross(y_axis_w, z_axis_w)
        x_axis_w = x_axis_w / float(np.linalg.norm(x_axis_w))

    world_R_room: Float64[ndarray, "3 3"] = np.column_stack([x_axis_w, y_axis_w, z_axis_w])
    world_T_room: Float64[ndarray, "4 4"] = np.eye(4, dtype=np.float64)
    world_T_room[:3, :3] = world_R_room
    world_T_room[:3, 3] = origin_w

    room_T_world: Float64[ndarray, "4 4"] = np.eye(4, dtype=np.float64)
    room_T_world[:3, :3] = world_R_room.T
    room_T_world[:3, 3] = -(world_R_room.T @ origin_w)

    norm_plane: tuple[float, float, float, float] = (
        float(plane_unit[0]),
        float(plane_unit[1]),
        float(plane_unit[2]),
        float(plane_unit[3]),
    )
    origin_tuple: tuple[float, float, float] = (float(origin_w[0]), float(origin_w[1]), float(origin_w[2]))
    return RoomFrame(
        world_T_room=world_T_room,
        room_T_world=room_T_world,
        floor_plane_world=norm_plane,
        origin_world=origin_tuple,
    )


def rotmat_to_quat_wxyz(rot: Float64[ndarray, "3 3"]) -> tuple[float, float, float, float]:
    """Convert a 3x3 proper rotation matrix to unit quaternion (w, x, y, z)."""
    trace: float = float(np.trace(rot))
    if trace > 0.0:
        s: float = 2.0 * np.sqrt(trace + 1.0)
        w: float = 0.25 * s
        x: float = float(rot[2, 1] - rot[1, 2]) / s
        y: float = float(rot[0, 2] - rot[2, 0]) / s
        z: float = float(rot[1, 0] - rot[0, 1]) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = 2.0 * np.sqrt(1.0 + float(rot[0, 0] - rot[1, 1] - rot[2, 2]))
        w = float(rot[2, 1] - rot[1, 2]) / s
        x = 0.25 * s
        y = float(rot[0, 1] + rot[1, 0]) / s
        z = float(rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = 2.0 * np.sqrt(1.0 + float(rot[1, 1] - rot[0, 0] - rot[2, 2]))
        w = float(rot[0, 2] - rot[2, 0]) / s
        x = float(rot[0, 1] + rot[1, 0]) / s
        y = 0.25 * s
        z = float(rot[1, 2] + rot[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + float(rot[2, 2] - rot[0, 0] - rot[1, 1]))
        w = float(rot[1, 0] - rot[0, 1]) / s
        x = float(rot[0, 2] + rot[2, 0]) / s
        y = float(rot[1, 2] + rot[2, 1]) / s
        z = 0.25 * s
    q: Float64[ndarray, "4"] = np.array([w, x, y, z], dtype=np.float64)
    q = q / float(np.linalg.norm(q))
    if q[0] < 0.0:
        q = -q
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def quat_wxyz_to_rotmat(quat_wxyz: tuple[float, float, float, float]) -> Float64[ndarray, "3 3"]:
    """Convert a unit quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    w, x, y, z = quat_wxyz
    norm: float = float(np.sqrt(w * w + x * x + y * y + z * z))
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def depth_k_from_rgb_k(K: Float64[ndarray, "3 3"], scale: int = 2) -> Float64[ndarray, "3 3"]:
    """Compute half-resolution (or 1/scale) OpenCV depth intrinsics from RGB K."""
    scaled: Float64[ndarray, "3 3"] = K.copy()
    scaled[:2, :2] /= float(scale)
    scaled[:2, 2] = (scaled[:2, 2] + 0.5) / float(scale) - 0.5
    return scaled
