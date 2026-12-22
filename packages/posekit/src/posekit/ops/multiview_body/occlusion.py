"""Occlusion and boundary visibility weights for multiview human pose fitting.

Combines three per-view, per-keypoint signals into the FORM-HOI weight ``w_ctk``:
1. SAM person-mask test (external occlusion, e.g. behind a table or object).
2. Monocular mesh z-buffer self-occlusion test (keypoint behind another body part).
3. Crop/image-edge linear falloff (AssemblyHands-X Eq. 1).
"""

from __future__ import annotations

import numpy as np
from jaxtyping import Bool, Float32, Int64
from numpy import ndarray
from scipy.ndimage import minimum_filter


def crop_edge_falloff(
    uv: Float32[ndarray, "n_kpts 2"],
    image_wh: tuple[int, int],
    margin_px: float = 32.0,
) -> Float32[ndarray, "n_kpts"]:
    """Linearly ramp keypoint weight down within ``margin_px`` of the image borders (AssemblyHands-X Eq. 1).

    Args:
        uv: 2D pixel coordinates ``[n_kpts, 2]``.
        image_wh: Image ``(width, height)`` in pixels.
        margin_px: Border ramp width in pixels.

    Returns:
        Edge-falloff weights in ``[0, 1]`` with shape ``[n_kpts]``.
    """
    width: float = float(image_wh[0])
    height: float = float(image_wh[1])
    margin: float = max(float(margin_px), 1e-6)
    u: Float32[ndarray, "n_kpts"] = uv[:, 0]
    v: Float32[ndarray, "n_kpts"] = uv[:, 1]
    ramp: Float32[ndarray, "n_kpts"] = np.minimum.reduce(
        (u / margin, (width - u) / margin, v / margin, (height - v) / margin, np.ones_like(u))
    )
    finite: Bool[ndarray, "n_kpts"] = np.isfinite(uv).all(axis=-1)
    return np.where(finite, np.clip(ramp, 0.0, 1.0), 0.0).astype(np.float32)


def mask_visibility_weights(
    uv: Float32[ndarray, "n_kpts 2"],
    mask: Bool[ndarray, "h w"],
    *,
    outside_weight: float = 0.05,
) -> Float32[ndarray, "n_kpts"]:
    """Downweight keypoints falling outside the view's binary person segmentation mask.

    Keypoints outside the image bounds or non-finite receive weight 0.0.

    Args:
        uv: 2D pixel coordinates ``[n_kpts, 2]``.
        mask: Binary person mask ``[h, w]``.
        outside_weight: Weight assigned to in-frame keypoints outside ``mask``.

    Returns:
        Visibility weights ``[n_kpts]``.
    """
    h: int = int(mask.shape[0])
    w: int = int(mask.shape[1])
    finite: Bool[ndarray, "n_kpts"] = np.isfinite(uv).all(axis=-1)
    px: Int64[ndarray, "n_kpts"] = np.round(np.nan_to_num(uv[:, 0], nan=-1.0)).astype(np.int64)
    py: Int64[ndarray, "n_kpts"] = np.round(np.nan_to_num(uv[:, 1], nan=-1.0)).astype(np.int64)
    in_bounds: Bool[ndarray, "n_kpts"] = finite & (px >= 0) & (px < w) & (py >= 0) & (py < h)
    weights: Float32[ndarray, "n_kpts"] = np.zeros(uv.shape[0], dtype=np.float32)
    if in_bounds.any():
        inside: Bool[ndarray, "m"] = mask[py[in_bounds], px[in_bounds]]
        weights[in_bounds] = np.where(inside, 1.0, float(outside_weight)).astype(np.float32)
    return weights


def mesh_self_occlusion_weights(
    keypoints_cam: Float32[ndarray, "n_kpts 3"],
    vertices_cam: Float32[ndarray, "n_verts 3"],
    intrinsics: Float32[ndarray, "3 3"],
    image_wh: tuple[int, int],
    *,
    depth_margin_m: float = 0.08,
    grid_downsample: int = 4,
    occluded_weight: float = 0.15,
) -> Float32[ndarray, "n_kpts"]:
    """Downweight keypoints placed behind another part of the same view's monocular mesh.

    Splats camera-space mesh vertices onto a coarse z-buffer (min-filtered over a 3x3 neighborhood so gaps between
    adjacent vertices close) and compares each keypoint's depth against the front-most surface depth at its pixel.

    Args:
        keypoints_cam: Camera-space keypoints ``[n_kpts, 3]`` in metres (Z forward).
        vertices_cam: Camera-space mesh vertices ``[n_verts, 3]`` in metres.
        intrinsics: Camera intrinsic matrix ``[3, 3]``.
        image_wh: Image ``(width, height)`` in pixels.
        depth_margin_m: Depth clearance beyond the surface before a keypoint counts as occluded.
        grid_downsample: Integer downsample factor for the coarse z-buffer.
        occluded_weight: Weight assigned to self-occluded keypoints.

    Returns:
        Self-occlusion weights in ``{occluded_weight, 1.0}`` with shape ``[n_kpts]``.
    """
    n_kpts: int = int(keypoints_cam.shape[0])
    weights: Float32[ndarray, "n_kpts"] = np.ones(n_kpts, dtype=np.float32)
    if vertices_cam.shape[0] == 0:
        return weights

    step: int = max(1, int(grid_downsample))
    grid_w: int = max(1, int(np.ceil(image_wh[0] / step)))
    grid_h: int = max(1, int(np.ceil(image_wh[1] / step)))
    z_buf: Float32[ndarray, "gh gw"] = np.full((grid_h, grid_w), np.inf, dtype=np.float32)

    vz: Float32[ndarray, "n_verts"] = vertices_cam[:, 2]
    v_valid: Bool[ndarray, "n_verts"] = np.isfinite(vertices_cam).all(axis=-1) & (vz > 1e-3)
    if v_valid.any():
        v_pts: Float32[ndarray, "m 3"] = vertices_cam[v_valid]
        v_proj: Float32[ndarray, "m 3"] = v_pts @ intrinsics.T
        vu: Int64[ndarray, "m"] = np.floor((v_proj[:, 0] / v_proj[:, 2]) / step).astype(np.int64)
        vv: Int64[ndarray, "m"] = np.floor((v_proj[:, 1] / v_proj[:, 2]) / step).astype(np.int64)
        v_in: Bool[ndarray, "m"] = (vu >= 0) & (vu < grid_w) & (vv >= 0) & (vv < grid_h)
        if v_in.any():
            np.minimum.at(z_buf, (vv[v_in], vu[v_in]), v_pts[v_in, 2])
            z_buf = minimum_filter(z_buf, size=3, mode="nearest")

    kz: Float32[ndarray, "n_kpts"] = keypoints_cam[:, 2]
    k_valid: Bool[ndarray, "n_kpts"] = np.isfinite(keypoints_cam).all(axis=-1) & (kz > 1e-3)
    if k_valid.any():
        k_pts: Float32[ndarray, "p 3"] = keypoints_cam[k_valid]
        k_proj: Float32[ndarray, "p 3"] = k_pts @ intrinsics.T
        ku: Int64[ndarray, "p"] = np.floor((k_proj[:, 0] / k_proj[:, 2]) / step).astype(np.int64)
        kv: Int64[ndarray, "p"] = np.floor((k_proj[:, 1] / k_proj[:, 2]) / step).astype(np.int64)
        k_in: Bool[ndarray, "p"] = (ku >= 0) & (ku < grid_w) & (kv >= 0) & (kv < grid_h)
        valid_indices: Int64[ndarray, "p"] = np.flatnonzero(k_valid)
        if k_in.any():
            surf_z: Float32[ndarray, "q"] = z_buf[kv[k_in], ku[k_in]]
            occluded: Bool[ndarray, "q"] = np.isfinite(surf_z) & (k_pts[k_in, 2] > surf_z + float(depth_margin_m))
            weights[valid_indices[k_in]] = np.where(occluded, float(occluded_weight), 1.0).astype(np.float32)
    return weights


def compute_observation_weights(
    uv_per_view: Float32[ndarray, "n_views n_frames n_kpts 2"],
    keypoints_3d_cam: Float32[ndarray, "n_views n_frames n_kpts 3"],
    valid: Bool[ndarray, "n_views n_frames"],
    image_wh: tuple[int, int],
    intrinsics: Float32[ndarray, "n_views 3 3"],
    *,
    masks: Bool[ndarray, "n_views n_frames h w"] | None = None,
    vertices_cam: Float32[ndarray, "n_views n_frames n_verts 3"] | None = None,
    edge_margin_px: float = 32.0,
    outside_mask_weight: float = 0.05,
    self_occluded_weight: float = 0.15,
    depth_margin_m: float = 0.08,
) -> Float32[ndarray, "n_views n_frames n_kpts"]:
    """Combine mask visibility, mesh self-occlusion, and border falloff into ``w_ctk``.

    Args:
        uv_per_view: 2D keypoints ``[n_views, n_frames, n_kpts, 2]``.
        keypoints_3d_cam: Camera-space 3D keypoints ``[n_views, n_frames, n_kpts, 3]``.
        valid: Per-view detection validity mask ``[n_views, n_frames]``.
        image_wh: Image ``(width, height)`` in pixels.
        intrinsics: Per-camera intrinsic matrices ``[n_views, 3, 3]``.
        masks: Optional binary person masks ``[n_views, n_frames, h, w]``.
        vertices_cam: Optional camera-space monocular vertices ``[n_views, n_frames, n_verts, 3]``.
        edge_margin_px: Border ramp width in pixels.
        outside_mask_weight: Weight for in-frame keypoints outside the SAM person mask.
        self_occluded_weight: Weight for keypoints occluded behind the monocular mesh.
        depth_margin_m: Self-occlusion depth clearance in metres.

    Returns:
        Combined observation weights ``[n_views, n_frames, n_kpts]``.
    """
    n_views: int = int(uv_per_view.shape[0])
    n_frames: int = int(uv_per_view.shape[1])
    n_kpts: int = int(uv_per_view.shape[2])
    out: Float32[ndarray, "n_views n_frames n_kpts"] = np.zeros((n_views, n_frames, n_kpts), dtype=np.float32)
    for v in range(n_views):
        K_view: Float32[ndarray, "3 3"] = intrinsics[v]
        for t in range(n_frames):
            if not valid[v, t]:
                continue
            uv_vt: Float32[ndarray, "n_kpts 2"] = uv_per_view[v, t]
            w: Float32[ndarray, "n_kpts"] = crop_edge_falloff(uv_vt, image_wh, margin_px=edge_margin_px)
            if masks is not None:
                w = w * mask_visibility_weights(uv_vt, masks[v, t], outside_weight=outside_mask_weight)
            if vertices_cam is not None:
                w = w * mesh_self_occlusion_weights(
                    keypoints_3d_cam[v, t],
                    vertices_cam[v, t],
                    K_view,
                    image_wh,
                    depth_margin_m=depth_margin_m,
                    occluded_weight=self_occluded_weight,
                )
            out[v, t] = w
    return out


__all__ = [
    "crop_edge_falloff",
    "mask_visibility_weights",
    "mesh_self_occlusion_weights",
    "compute_observation_weights",
]
