"""The raw conversion's TSDF adapter (tsdf-rs): units, pose direction, intrinsics, colour and depth limits.

One fixed scene: a wall 2 m in front of the world origin, red left of x = 0 and blue right of it, seen by three posed
cameras with an off-centre principal point. Depth is rendered exactly (ray-plane intersection) into uint16 millimetres,
the production convention. A wrong depth unit, an inverted pose or wrong intrinsics moves the fused wall or its colour
edge by far more than a voxel. The TSDF algorithm itself is tested in packages/tsdf-rs.
"""

import numpy as np
import pytest
from jaxtyping import Float64, UInt8, UInt16
from numpy import ndarray
from scipy.spatial.transform import Rotation

pytest.importorskip("tsdf_rs", reason="the raw conversion's TSDF (packages/tsdf-rs) lives in the prompt-da-stream envs")

from rerun_prompt_da.tsdf_fusion import TsdfRsFuser  # noqa: E402

VOXEL_M: float = 0.02
WALL_Z_M: float = 2.0
HEIGHT, WIDTH = 96, 128
K_33: Float64[ndarray, "3 3"] = np.array([[110.0, 0.0, 70.0], [0.0, 100.0, 44.0], [0.0, 0.0, 1.0]])
RED: tuple[int, int, int] = (220, 30, 30)
BLUE: tuple[int, int, int] = (30, 30, 220)


def _world_T_cams() -> list[Float64[ndarray, "4 4"]]:
    """Three non-identity camera-to-world poses looking roughly along +z at the wall."""
    poses: list[Float64[ndarray, "4 4"]] = []
    for yaw_deg, pitch_deg, translation in ((8.0, -4.0, (0.15, -0.05, 0.2)), (-6.0, 3.0, (-0.1, 0.08, 0.1)), (2.0, 5.0, (0.0, 0.0, 0.35))):
        world_T_cam: Float64[ndarray, "4 4"] = np.eye(4)
        world_T_cam[:3, :3] = Rotation.from_euler("yx", [yaw_deg, pitch_deg], degrees=True).as_matrix()
        world_T_cam[:3, 3] = translation
        poses.append(world_T_cam)
    return poses


def _render(world_T_cam: Float64[ndarray, "4 4"]) -> tuple[UInt16[ndarray, "h w"], UInt8[ndarray, "h w 3"]]:
    """Exact camera-Z depth (mm) and colour of the wall for one pose."""
    v, u = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    rays_cam: Float64[ndarray, "h w 3"] = np.stack([(u - K_33[0, 2]) / K_33[0, 0], (v - K_33[1, 2]) / K_33[1, 1], np.ones_like(u)], axis=-1)
    rays_world: Float64[ndarray, "h w 3"] = rays_cam @ world_T_cam[:3, :3].T
    travel: Float64[ndarray, "h w"] = (WALL_Z_M - world_T_cam[2, 3]) / rays_world[..., 2]  # camera Z, since rays_cam z = 1
    hit_x: Float64[ndarray, "h w"] = world_T_cam[0, 3] + travel * rays_world[..., 0]
    rgb_hw3: UInt8[ndarray, "h w 3"] = np.where((hit_x < 0.0)[..., None], np.array(RED, dtype=np.uint8), np.array(BLUE, dtype=np.uint8))
    return np.rint(travel * 1000.0).astype(np.uint16), rgb_hw3


def _fuse(fuser: TsdfRsFuser) -> None:
    for world_T_cam in _world_T_cams():
        depth_hw, rgb_hw3 = _render(world_T_cam)
        fuser.fuse_frames(depth_hw=depth_hw, K_33=K_33, cam_T_world_44=np.linalg.inv(world_T_cam), rgb_hw3=rgb_hw3)


def test_the_wall_is_fused_where_the_posed_millimetre_depth_puts_it_in_its_colours() -> None:
    fuser = TsdfRsFuser(voxel_size_m=VOXEL_M, max_depth_m=4.0)
    _fuse(fuser)
    vertices, _, colors, _ = fuser.get_mesh()

    assert len(vertices) > 1000
    assert np.abs(vertices[:, 2] - WALL_Z_M).max() <= VOXEL_M
    assert colors is not None
    left: ndarray = vertices[:, 0] < -2 * VOXEL_M
    right: ndarray = vertices[:, 0] > 2 * VOXEL_M
    assert left.sum() > 100 and right.sum() > 100
    assert (colors[left] == RED).all() and (colors[right] == BLUE).all()


def test_depth_beyond_the_limit_and_missing_depth_are_not_fused() -> None:
    """The wall is ~1.7-1.9 m from the cameras: a 1.5 m limit drops it, and all-zero depth (no prediction) adds nothing."""
    clipped = TsdfRsFuser(voxel_size_m=VOXEL_M, max_depth_m=1.5)
    _fuse(clipped)
    assert len(clipped.get_mesh()[0]) == 0

    empty = TsdfRsFuser(voxel_size_m=VOXEL_M, max_depth_m=4.0)
    for world_T_cam in _world_T_cams():
        _, rgb_hw3 = _render(world_T_cam)
        empty.fuse_frames(depth_hw=np.zeros((HEIGHT, WIDTH), dtype=np.uint16), K_33=K_33, cam_T_world_44=np.linalg.inv(world_T_cam), rgb_hw3=rgb_hw3)
    assert len(empty.get_mesh()[0]) == 0


def test_the_mesh_matches_the_open3d_fuser_it_replaced() -> None:
    """Same frames through simplecv's Open3D legacy fuser (production before tsdf-rs): every vertex of each mesh has a
    vertex of the other within one voxel, and the vertex counts agree within 3 %."""
    pytest.importorskip("open3d", reason="Open3D is the test-only reference")
    from scipy.spatial import KDTree
    from simplecv.ops.tsdf_depth_fuser import Open3DFuser

    reference = Open3DFuser(fusion_resolution=VOXEL_M, max_fusion_depth=4.0)
    for world_T_cam in _world_T_cams():
        depth_hw, rgb_hw3 = _render(world_T_cam)
        reference.fuse_frames(depth_hw=depth_hw, K_33=K_33, cam_T_world_44=np.linalg.inv(world_T_cam), rgb_hw3=rgb_hw3)
    reference_vertices: Float64[ndarray, "m 3"] = np.asarray(reference.get_mesh().vertices)
    fuser = TsdfRsFuser(voxel_size_m=VOXEL_M, max_depth_m=4.0)
    _fuse(fuser)
    vertices: Float64[ndarray, "n 3"] = fuser.get_mesh()[0].astype(np.float64)

    assert abs(len(vertices) - len(reference_vertices)) <= 0.03 * len(reference_vertices)
    assert KDTree(reference_vertices).query(vertices)[0].max() <= VOXEL_M
    assert KDTree(vertices).query(reference_vertices)[0].max() <= VOXEL_M
