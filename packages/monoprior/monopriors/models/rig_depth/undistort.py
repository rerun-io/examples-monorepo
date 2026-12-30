"""Undistortion and depth back-mapping for fixed camera rigs with lens distortion.

Fixed-rig multi-view datasets such as Assembly101 (5-coefficient Brown-Conrady) and
EPFL Smart Kitchen (8-coefficient rational Brown-Conrady) carry lens distortion beyond
what pinhole models or DMap's perspective caster project directly. This module undistorts
calibrated views onto a clean pinhole grid for inference and maps predicted z-depth and
confidence back onto the original distorted pixel grid.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

import cv2
import numpy as np
from jaxtyping import Bool, Float32, Float64, Int64, UInt8
from numpy import ndarray

DistortionModelName: TypeAlias = Literal["pinhole", "brown_conrady", "kannala_brandt"]

INVERSE_CRITERIA: tuple[int, int, float] = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-6)
"""When OpenCV stops inverting the lens formula. Its default of 5 steps leaves errors of up to 2 px under strong distortion."""
MAX_ROUND_TRIP_PX: float = 0.1
"""A source pixel whose pinhole position does not lead back to it within this distance has no depth."""


@dataclass(frozen=True, slots=True)
class DistortedCamera:
    """Intrinsic calibration of one camera, optionally with lens distortion."""

    k_matrix: Float64[ndarray, "3 3"]
    """Source pinhole camera matrix ``K`` in pixels."""
    width: int
    """Image width in pixels."""
    height: int
    """Image height in pixels."""
    distortion_model: DistortionModelName = "pinhole"
    """Distortion parameterization: ``pinhole``, ``brown_conrady`` (OpenCV 4/5/8 coeffs), or ``kannala_brandt`` (KB4)."""
    distortion_coeffs: Float64[ndarray, "k"] | None = None
    """Distortion coefficients in OpenCV order; ``None`` or all zeros for a pinhole camera."""

    def __post_init__(self) -> None:
        if self.width < 2 or self.height < 2:
            raise ValueError(f"camera resolution must be at least 2x2, got {self.width}x{self.height}")
        if self.distortion_model == "kannala_brandt" and (self.distortion_coeffs is None or self.distortion_coeffs.shape[0] < 4):
            raise ValueError("kannala_brandt camera requires at least 4 distortion coefficients (k1..k4)")


@dataclass(frozen=True, slots=True)
class UndistortedRigViews:
    """Undistorted pinhole rig views plus bidirectional remap tables to the original distorted pixels."""

    images: UInt8[ndarray, "s h w 3"]
    """Undistorted RGB views on the pinhole grid."""
    k_pinhole: Float64[ndarray, "s 3 3"]
    """Pinhole intrinsics ``K`` for each undistorted view (pixel centre at ``(0.5, 0.5)``)."""
    rays: Float32[ndarray, "s h w 3"]
    """OpenCV camera-frame unit rays matching ``k_pinhole``."""
    cam_types: Int64[ndarray, "s"]
    """Camera type ids (all ``1`` = pinhole) for :class:`BaseRigDepthPredictor`."""
    map_x: Float32[ndarray, "s h w"]
    """Forward remap x-coordinates (undistorted pixel -> source distorted x)."""
    map_y: Float32[ndarray, "s h w"]
    """Forward remap y-coordinates (undistorted pixel -> source distorted y)."""
    inv_map_x: Float32[ndarray, "s h w"]
    """Inverse remap x-coordinates (source distorted pixel -> undistorted pinhole x)."""
    inv_map_y: Float32[ndarray, "s h w"]
    """Inverse remap y-coordinates (source distorted pixel -> undistorted pinhole y)."""


def _pinhole_rays(k_matrix: Float64[ndarray, "3 3"], width: int, height: int) -> Float32[ndarray, "h w 3"]:
    """Compute OpenCV camera-frame unit rays at pixel centres ``(col + 0.5, row + 0.5)``."""
    u_hw: Float64[ndarray, "h w"]
    v_hw: Float64[ndarray, "h w"]
    u_hw, v_hw = np.meshgrid(
        np.arange(width, dtype=np.float64) + 0.5,
        np.arange(height, dtype=np.float64) + 0.5,
        indexing="xy",
    )
    x_hw: Float64[ndarray, "h w"] = (u_hw - float(k_matrix[0, 2])) / float(k_matrix[0, 0])
    y_hw: Float64[ndarray, "h w"] = (v_hw - float(k_matrix[1, 2])) / float(k_matrix[1, 1])
    dirs: Float64[ndarray, "h w 3"] = np.stack((x_hw, y_hw, np.ones_like(x_hw)), axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    return dirs.astype(np.float32)


def _needs_rectification(camera: DistortedCamera) -> bool:
    """Return True whenever the camera projection is not an exact pinhole.

    Note that Kannala-Brandt fisheye uses equidistant projection (``r = f * theta``) even
    when all four polynomial coefficients are zero, whereas pinhole uses ``r = f * tan(theta)``,
    so KB4 cameras must always be rectified.
    """
    if camera.distortion_model == "pinhole":
        return False
    if camera.distortion_model == "kannala_brandt":
        return True
    if camera.distortion_coeffs is None or camera.distortion_coeffs.size == 0:
        return False
    return bool(np.any(np.abs(camera.distortion_coeffs) > 0.0))


def _build_camera_maps(
    camera: DistortedCamera,
    *,
    alpha: float,
) -> tuple[
    Float64[ndarray, "3 3"],
    Float32[ndarray, "h w"],
    Float32[ndarray, "h w"],
    Float32[ndarray, "h w"],
    Float32[ndarray, "h w"],
]:
    """Compute pinhole ``K_new``, forward undistortion maps, and inverse back-mapping maps."""
    width: int = camera.width
    height: int = camera.height
    k_src: Float64[ndarray, "3 3"] = np.asarray(camera.k_matrix, dtype=np.float64)
    grid_x: Float32[ndarray, "h w"]
    grid_y: Float32[ndarray, "h w"]
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32), indexing="xy")

    if not _needs_rectification(camera):
        return k_src.copy(), grid_x, grid_y, grid_x.copy(), grid_y.copy()

    coeffs: Float64[ndarray, "k"] = (
        np.zeros(4, dtype=np.float64)
        if camera.distortion_coeffs is None or camera.distortion_coeffs.size == 0
        else np.asarray(camera.distortion_coeffs, dtype=np.float64).ravel()
    )
    eye_3: Float64[ndarray, "3 3"] = np.eye(3, dtype=np.float64)

    # OpenCV remap/undistortPoints operate with pixel indices where pixel (c, r) sits at (c, r);
    # shifting the principal point by -0.5 aligns OpenCV's integer-centre convention with our
    # (col + 0.5, row + 0.5) pixel-centre convention used in unit_rays and DMap.
    k_cv: Float64[ndarray, "3 3"] = k_src.copy()
    k_cv[0, 2] -= 0.5
    k_cv[1, 2] -= 0.5

    pts_n12: Float64[ndarray, "n 1 2"] = np.stack((grid_x, grid_y), axis=-1).reshape(-1, 1, 2).astype(np.float64)
    if camera.distortion_model == "brown_conrady":
        k_new_cv_raw, _ = cv2.getOptimalNewCameraMatrix(k_cv, coeffs, (width, height), alpha, (width, height))
        k_new_cv: Float64[ndarray, "3 3"] = np.asarray(k_new_cv_raw, dtype=np.float64)
        map_x_raw, map_y_raw = cv2.initUndistortRectifyMap(k_cv, coeffs, eye_3, k_new_cv, (width, height), cv2.CV_32FC1)
        inv_pts_n12: Float64[ndarray, "n 1 2"] = np.asarray(
            cv2.undistortPoints(pts_n12, k_cv, coeffs, R=eye_3, P=k_new_cv, criteria=INVERSE_CRITERIA), dtype=np.float64
        )
    elif camera.distortion_model == "kannala_brandt":
        kb4: Float64[ndarray, "4"] = coeffs[:4]
        k_new_cv_raw = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            k_cv, kb4, (width, height), eye_3, balance=alpha
        )
        k_new_cv = np.asarray(k_new_cv_raw, dtype=np.float64)
        map_x_raw, map_y_raw = cv2.fisheye.initUndistortRectifyMap(k_cv, kb4, eye_3, k_new_cv, (width, height), cv2.CV_32FC1)
        inv_pts_n12 = np.asarray(cv2.fisheye.undistortPoints(pts_n12, k_cv, kb4, R=eye_3, P=k_new_cv), dtype=np.float64)
    else:
        raise ValueError(f"unsupported distortion_model {camera.distortion_model!r}")

    k_new: Float64[ndarray, "3 3"] = k_new_cv.copy()
    k_new[0, 2] += 0.5
    k_new[1, 2] += 0.5

    inv_hw2: Float64[ndarray, "h w 2"] = inv_pts_n12.reshape(height, width, 2)
    inv_ok: Bool[ndarray, "h w"] = (
        np.isfinite(inv_hw2).all(axis=-1)
        & (inv_hw2[..., 0] >= 0.0)
        & (inv_hw2[..., 0] <= float(width - 1))
        & (inv_hw2[..., 1] >= 0.0)
        & (inv_hw2[..., 1] <= float(height - 1))
    )
    map_x: Float32[ndarray, "h w"] = np.asarray(map_x_raw, dtype=np.float32)
    map_y: Float32[ndarray, "h w"] = np.asarray(map_y_raw, dtype=np.float32)
    # OpenCV does not say where the inversion failed: go back through the forward maps and compare.
    there: Float32[ndarray, "h w 2"] = np.where(inv_ok[..., None], inv_hw2, -1.0).astype(np.float32)
    back_x: Float32[ndarray, "h w"] = cv2.remap(map_x, there[..., 0], there[..., 1], cv2.INTER_LINEAR)
    back_y: Float32[ndarray, "h w"] = cv2.remap(map_y, there[..., 0], there[..., 1], cv2.INTER_LINEAR)
    inv_ok &= np.hypot(back_x - grid_x, back_y - grid_y) <= MAX_ROUND_TRIP_PX
    inv_map_x: Float32[ndarray, "h w"] = np.where(inv_ok, there[..., 0], np.float32(-1.0))
    inv_map_y: Float32[ndarray, "h w"] = np.where(inv_ok, there[..., 1], np.float32(-1.0))
    return k_new, map_x, map_y, inv_map_x, inv_map_y


def undistort_rig_views(
    images: UInt8[ndarray, "s h w 3"],
    cameras: Sequence[DistortedCamera],
    *,
    alpha: float = 0.0,
) -> UndistortedRigViews:
    """Undistort synchronized multi-camera frames onto clean pinhole grids.

    Args:
        images: Synchronized source RGB views, ``UInt8[ndarray, "s h w 3"]``.
        cameras: One :class:`DistortedCamera` per view, matching ``images`` dimensions.
        alpha: Free scaling parameter in ``[0, 1]`` (``0.0`` crops out black borders,
            ``1.0`` retains all source pixels).

    Returns:
        :class:`UndistortedRigViews` containing undistorted RGB frames, pinhole ``K``,
        unit rays, camera types, and bidirectional remap tables.

    Raises:
        ValueError: If view counts or image sizes disagree, or ``alpha`` is outside ``[0, 1]``.
    """
    num_views: int = images.shape[0]
    height: int = images.shape[1]
    width: int = images.shape[2]
    if len(cameras) != num_views:
        raise ValueError(f"got {len(cameras)} cameras for {num_views} images")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    out_images: UInt8[ndarray, "s h w 3"] = np.empty_like(images)
    out_k: Float64[ndarray, "s 3 3"] = np.empty((num_views, 3, 3), dtype=np.float64)
    out_rays: Float32[ndarray, "s h w 3"] = np.empty((num_views, height, width, 3), dtype=np.float32)
    out_mx: Float32[ndarray, "s h w"] = np.empty((num_views, height, width), dtype=np.float32)
    out_my: Float32[ndarray, "s h w"] = np.empty((num_views, height, width), dtype=np.float32)
    out_imx: Float32[ndarray, "s h w"] = np.empty((num_views, height, width), dtype=np.float32)
    out_imy: Float32[ndarray, "s h w"] = np.empty((num_views, height, width), dtype=np.float32)

    for index, cam in enumerate(cameras):
        if cam.width != width or cam.height != height:
            raise ValueError(
                f"camera {index} resolution {cam.width}x{cam.height} does not match images {width}x{height}"
            )
        built = _build_camera_maps(cam, alpha=alpha)
        k_new: Float64[ndarray, "3 3"] = built[0]
        mx: Float32[ndarray, "h w"] = built[1]
        my: Float32[ndarray, "h w"] = built[2]
        imx: Float32[ndarray, "h w"] = built[3]
        imy: Float32[ndarray, "h w"] = built[4]

        if _needs_rectification(cam):
            out_images[index] = cv2.remap(images[index], mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        else:
            out_images[index] = images[index].copy()
        out_k[index] = k_new
        out_rays[index] = _pinhole_rays(k_new, width, height)
        out_mx[index] = mx
        out_my[index] = my
        out_imx[index] = imx
        out_imy[index] = imy

    return UndistortedRigViews(
        images=out_images,
        k_pinhole=out_k,
        rays=out_rays,
        cam_types=np.ones(num_views, dtype=np.int64),
        map_x=out_mx,
        map_y=out_my,
        inv_map_x=out_imx,
        inv_map_y=out_imy,
    )


def remap_depth_to_original(
    depth_pinhole: Float32[ndarray, "s h w"],
    undistorted: UndistortedRigViews,
    *,
    confidence_pinhole: Float32[ndarray, "s h w"] | None = None,
) -> tuple[Float32[ndarray, "s h w"], Float32[ndarray, "s h w"] | None]:
    """Map pinhole-grid z-depth (and optional confidence) back onto the original distorted pixels.

    Because undistortion with identity rectification rotation leaves the 3D camera frame
    unchanged, camera-frame z-depth along each ray is invariant and requires only 2D
    nearest-neighbour resampling (avoiding flying depth edges across discontinuities).

    Args:
        depth_pinhole: Metric z-depth predicted on the undistorted pinhole grid, ``Float32[ndarray, "s h w"]``.
        undistorted: The :class:`UndistortedRigViews` produced by :func:`undistort_rig_views`.
        confidence_pinhole: Optional per-pixel confidence on the pinhole grid, ``Float32[ndarray, "s h w"]``.

    Returns:
        ``(depth_original, confidence_original)`` in the source cameras' distorted pixel grids.
        Pixels that map outside the undistorted pinhole crop receive depth ``0.0`` (and confidence ``0.0``).
    """
    if depth_pinhole.shape != undistorted.inv_map_x.shape:
        raise ValueError(
            f"depth_pinhole shape {depth_pinhole.shape} does not match undistorted grid {undistorted.inv_map_x.shape}"
        )
    if confidence_pinhole is not None and confidence_pinhole.shape != depth_pinhole.shape:
        raise ValueError(
            f"confidence_pinhole shape {confidence_pinhole.shape} does not match depth_pinhole {depth_pinhole.shape}"
        )

    num_views: int = depth_pinhole.shape[0]
    depth_orig: Float32[ndarray, "s h w"] = np.zeros_like(depth_pinhole, dtype=np.float32)
    conf_orig: Float32[ndarray, "s h w"] | None = (
        None if confidence_pinhole is None else np.zeros_like(confidence_pinhole, dtype=np.float32)
    )
    for view in range(num_views):
        mx: Float32[ndarray, "h w"] = undistorted.inv_map_x[view]
        my: Float32[ndarray, "h w"] = undistorted.inv_map_y[view]
        depth_orig[view] = cv2.remap(
            depth_pinhole[view], mx, my, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        if confidence_pinhole is not None and conf_orig is not None:
            conf_orig[view] = cv2.remap(
                confidence_pinhole[view], mx, my, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
            )
    return depth_orig, conf_orig
