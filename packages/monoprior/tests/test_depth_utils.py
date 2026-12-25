"""Unprojection of depth maps, against one matrix product per pixel."""

import numpy as np

from monopriors.depth_utils import depth_to_points, multidepth_to_points


def test_points_match_one_matrix_product_per_pixel() -> None:
    rng = np.random.default_rng(0)
    depth = rng.uniform(0.5, 9.0, size=(2, 5, 7, 1)).astype(np.float32)
    intrinsics = np.array([[[210.3, 0.4, 3.1], [0.0, 199.7, 2.2], [0.0, 0.0, 1.0]]] * 2, np.float32)
    world_T_cam = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
    world_T_cam[:, :3, :3] = np.linalg.qr(rng.normal(size=(2, 3, 3)))[0]
    world_T_cam[:, :3, 3] = rng.normal(size=(2, 3))

    points = multidepth_to_points(depth, world_T_cam, intrinsics)

    assert points.dtype == np.float32 and points.shape == (2, 5, 7, 3)
    for view, row, column in np.ndindex(2, 5, 7):
        ray = np.linalg.inv(intrinsics[view]) * depth[view, row, column] @ np.array([column, row, 1], np.float32)
        expected = world_T_cam[view, :3, :3] @ ray + world_T_cam[view, :3, 3]
        np.testing.assert_allclose(points[view, row, column], expected, rtol=1e-5, atol=1e-5)


def test_points_stay_in_the_camera_frame_without_a_pose() -> None:
    points = depth_to_points(np.full((1, 3, 5), 2.0, np.float32), np.array([[4.0, 0.0, 2.0], [0.0, 4.0, 1.0], [0.0, 0.0, 1.0]], np.float32))

    np.testing.assert_allclose(points[1, 2], [0.0, 0.0, 2.0])
    np.testing.assert_allclose(points[0, 4], [1.0, -0.5, 2.0])
