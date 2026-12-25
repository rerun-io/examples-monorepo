import numpy as np
from einops import rearrange
from jaxtyping import Bool, Float32
from numpy import ndarray


def estimate_intrinsics(H: int, W: int, fov: float = 55.0) -> Float32[ndarray, "3 3"]:
    """
    Intrinsics for a pinhole camera model from image dimensions.
    Assume fov of 55 degrees and central principal point.
    """
    f = 0.5 * W / np.tan(0.5 * fov * np.pi / 180.0)
    cx: float = 0.5 * W
    cy: float = 0.5 * H
    K_33: Float32[ndarray, "3 3"] = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float32)
    return K_33


def disparity_to_depth(
    disparity: Float32[ndarray, "h w"],
    focal_length: int,
    baseline: float = 1.0,
    gamma: float = 2.2,
) -> Float32[ndarray, "h w"]:
    range: float = float(np.minimum(disparity.max() / (disparity.min() + 1e-6), 100.0))
    disparity_max: float = float(disparity.max())
    min_disparity_range: float = disparity_max / range

    depth: Float32[ndarray, "h w"] = (focal_length * baseline) / np.maximum(disparity, min_disparity_range)
    # gamma correction for better visualizationg
    depth: Float32[ndarray, "h w"] = np.power(depth, 1.0 / gamma)
    return depth


def depth_to_disparity(
    depth: Float32[ndarray, "h w"], focal_length: int, baseline: float = 1.0
) -> Float32[ndarray, "h w"]:
    disparity = (focal_length * baseline) / (depth + 0.01)
    return disparity


def depth_edges_mask(depth: Float32[ndarray, "h w"], threshold: float = 0.1) -> Bool[ndarray, "h w"]:
    """Returns a mask of edges in the depth map.
    Args:
    depth: 2D numpy array of shape (H, W) with dtype float32.
    Returns:
    mask: 2D numpy array of shape (H, W) with dtype bool.
    """
    # Compute the x and y gradients of the depth map.
    depth_dx, depth_dy = np.gradient(depth)
    # Compute the gradient magnitude.
    depth_grad = np.sqrt(depth_dx**2 + depth_dy**2)
    # Compute the edge mask.
    mask: Bool[ndarray, "h w"] = depth_grad > threshold
    return mask


def depth_to_points(
    depth_1hw: Float32[ndarray, "1 h w"],
    K_33: Float32[ndarray, "3 3"],
    world_R_cam: Float32[ndarray, "3 3"] | None = None,
    world_t_cam: Float32[ndarray, "3"] | None = None,
) -> Float32[ndarray, "h w 3"]:
    K_33_inv: Float32[ndarray, "3 3"] = np.linalg.inv(K_33)
    world_R_cam_arr: Float32[ndarray, "3 3"] = (
        np.eye(3, dtype=np.float32) if world_R_cam is None else world_R_cam
    )
    world_t_cam_arr: Float32[ndarray, "3"] = np.zeros(3, dtype=np.float32) if world_t_cam is None else world_t_cam

    _, height, width = depth_1hw.shape

    x: Float32[ndarray, "w"] = np.arange(width, dtype=np.float32)
    y: Float32[ndarray, "h 1"] = np.arange(height, dtype=np.float32)[:, None]
    depth: Float32[ndarray, "h w"] = depth_1hw[0]
    # The two matrix products of each pixel, written out: 15 times as fast as `@` on small matrices.
    cam_xyz: list[Float32[ndarray, "h w"]] = [depth * a * x + depth * b * y + depth * c for a, b, c in K_33_inv]
    world_xyz: list[Float32[ndarray, "h w"]] = [
        a * cam_xyz[0] + b * cam_xyz[1] + c * cam_xyz[2] + t for (a, b, c), t in zip(world_R_cam_arr, world_t_cam_arr, strict=True)
    ]
    return np.stack(world_xyz, axis=-1)


def multidepth_to_points(
    depth_maps: Float32[ndarray, "b h w 1"],
    world_T_cam_batch: Float32[ndarray, "b 4 4"],
    K_b33: Float32[ndarray, "b 3 3"],
) -> Float32[ndarray, "b h w 3"]:
    world_points_list: list[ndarray] = []
    depth_map: Float32[ndarray, "h w 1"]
    for idx, depth_map in enumerate(depth_maps):
        world_T_cam: Float32[ndarray, "4 4"] = world_T_cam_batch[idx]
        partial_points: Float32[ndarray, "h w 3"] = depth_to_points(
            depth_1hw=rearrange(depth_map, "h w 1 -> 1 h w"),
            K_33=K_b33[idx],
            world_R_cam=world_T_cam[:3, :3],
            world_t_cam=world_T_cam[:3, 3],
        )
        world_points_list.append(partial_points)

    world_points: Float32[ndarray, "b h w 3"] = np.stack(world_points_list, axis=0)
    return world_points


def clip_disparity(disparity):
    # Get the 95th percentile of the disparity values
    p95 = np.percentile(disparity, 99)
    # Clip the disparity values at 105% of the 95th percentile
    clipped_disparity = np.clip(disparity, a_min=None, a_max=1.01 * p95)
    # normalize the disparity to 0-1
    clipped_disparity = (clipped_disparity - clipped_disparity.min()) / (
        clipped_disparity.max() - clipped_disparity.min()
    )
    clipped_disparity = (clipped_disparity * 255).astype(np.uint8)
    return clipped_disparity


def inverse_depth_edges_mask(depth: Float32[ndarray, "h w"], threshold: float = 0.04) -> Bool[ndarray, "h w"]:
    """Mark pixels at depth steps, where a network smears points between two surfaces.

    Inverse depth is linear in the image on every plane, so its second difference is zero there, also at a grazing
    angle and at any distance; ``depth_edges_mask`` instead cuts far floors away.

    Args:
        depth: Depth map; pixels without depth (``inf``) count as infinitely far.
        threshold: Second difference, relative to the inverse depth itself, above which a pixel is an edge.
    """
    inverse: Float32[ndarray, "h w"] = 1.0 / depth
    padded: Float32[ndarray, "h2 w2"] = np.pad(inverse, 1, mode="edge")
    bend_x: Float32[ndarray, "h w"] = np.abs(padded[1:-1, 2:] + padded[1:-1, :-2] - 2.0 * inverse)
    bend_y: Float32[ndarray, "h w"] = np.abs(padded[2:, 1:-1] + padded[:-2, 1:-1] - 2.0 * inverse)
    return np.maximum(bend_x, bend_y) > threshold * inverse
