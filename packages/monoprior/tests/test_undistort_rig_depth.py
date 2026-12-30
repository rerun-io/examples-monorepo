"""Synthetic distorted-camera tests for undistort_rig_views and remap_depth_to_original."""

import cv2
import numpy as np
import pytest
from jaxtyping import Bool, Float32, Float64, UInt8
from numpy import ndarray

from monopriors.models.rig_depth.dmap_rig import pinhole_intrinsics_from_rays
from monopriors.models.rig_depth.undistort import (
    DistortedCamera,
    UndistortedRigViews,
    remap_depth_to_original,
    undistort_rig_views,
)


@pytest.mark.parametrize(
    ("name", "coeffs"),
    [
        ("assembly101_bc5", np.array([-0.13, 0.12, 5e-5, -2e-4, -0.015], dtype=np.float64)),
        (
            "epfl_rational8",
            np.array([0.53, -3.10, 6e-5, -2e-4, 1.85, 0.40, -2.88, 1.75], dtype=np.float64),
        ),
    ],
)
def test_distorted_camera_undistort_and_depth_back_mapping_preserves_3d_plane(
    name: str, coeffs: Float64[ndarray, "k"]
) -> None:
    """Undistorting a synthetic distorted camera and mapping pinhole depth back recovers exact 3D depth."""
    width, height = 160, 120
    k_src: Float64[ndarray, "3 3"] = np.array(
        [[95.0, 0.0, 80.5], [0.0, 95.0, 60.5], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    cam = DistortedCamera(
        k_matrix=k_src,
        width=width,
        height=height,
        distortion_model="brown_conrady",
        distortion_coeffs=coeffs,
    )

    # Known sloped 3D plane in camera frame: Z = 2.0 + 0.35 * X - 0.25 * Y
    # => Z * (1 - 0.35 * rx + 0.25 * ry) = 2.0, where (rx, ry, 1) is the undistorted camera ray.
    u_grid, v_grid = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64), indexing="xy")
    k_cv: Float64[ndarray, "3 3"] = k_src.copy()
    k_cv[0, 2] -= 0.5
    k_cv[1, 2] -= 0.5
    pts_n12: Float64[ndarray, "n 1 2"] = np.stack((u_grid, v_grid), axis=-1).reshape(-1, 1, 2)
    norm_orig: Float64[ndarray, "h w 2"] = np.asarray(
        cv2.undistortPoints(pts_n12, k_cv, coeffs), dtype=np.float64
    ).reshape(height, width, 2)
    gt_depth_distorted: Float32[ndarray, "h w"] = (
        2.0 / (1.0 - 0.35 * norm_orig[..., 0] + 0.25 * norm_orig[..., 1])
    ).astype(np.float32)

    # Paint a smooth synthetic colour pattern from the 3D ray coordinates.
    rgb_distorted: UInt8[ndarray, "1 h w 3"] = np.clip(
        np.stack(
            [
                128.0 + 80.0 * norm_orig[..., 0],
                128.0 + 80.0 * norm_orig[..., 1],
                128.0 + 40.0 * (gt_depth_distorted - 2.0),
            ],
            axis=-1,
        ),
        0,
        255,
    ).astype(np.uint8)[None]

    undistorted: UndistortedRigViews = undistort_rig_views(rgb_distorted, [cam], alpha=0.0)

    # Pinhole rays recovered from undistort_rig_views must match undistorted.k_pinhole exactly.
    recovered_k: Float64[ndarray, "1 3 3"] = pinhole_intrinsics_from_rays(undistorted.rays)
    np.testing.assert_allclose(recovered_k, undistorted.k_pinhole, atol=1e-3, rtol=1e-4)

    # Ground-truth depth on the undistorted pinhole grid from the exact same 3D plane.
    rx_p: Float64[ndarray, "h w"] = undistorted.rays[0, :, :, 0].astype(np.float64) / undistorted.rays[0, :, :, 2].astype(np.float64)
    ry_p: Float64[ndarray, "h w"] = undistorted.rays[0, :, :, 1].astype(np.float64) / undistorted.rays[0, :, :, 2].astype(np.float64)
    gt_depth_pinhole: Float32[ndarray, "1 h w"] = (2.0 / (1.0 - 0.35 * rx_p + 0.25 * ry_p)).astype(np.float32)[None]
    conf_pinhole: Float32[ndarray, "1 h w"] = np.full((1, height, width), 12.5, dtype=np.float32)

    mapped_depth, mapped_conf = remap_depth_to_original(
        gt_depth_pinhole, undistorted, confidence_pinhole=conf_pinhole
    )
    assert mapped_conf is not None

    valid: Bool[ndarray, "h w"] = mapped_depth[0] > 0.0
    assert float(valid.mean()) > 0.55, f"{name}: too few valid back-mapped pixels ({valid.mean():.2f})"
    err_m: Float32[ndarray, "n"] = np.abs(mapped_depth[0][valid] - gt_depth_distorted[valid])
    assert float(np.median(err_m)) < 0.005, f"{name}: median back-map depth error {float(np.median(err_m)) * 1000:.2f} mm"
    assert float(np.percentile(err_m, 95)) < 0.015
    np.testing.assert_allclose(mapped_conf[0][valid], 12.5)
    assert float(mapped_conf[0][~valid].max(initial=0.0)) == 0.0


@pytest.mark.parametrize("k1", [-0.3, 0.4])
def test_the_way_back_to_the_source_pixels_is_exact_under_strong_distortion(k1: float) -> None:
    """Each source pixel that has a pinhole position must return to itself through the lens formula."""
    width, height, focal = 160, 120, 95.0
    k_src: Float64[ndarray, "3 3"] = np.array([[focal, 0.0, 80.0], [0.0, focal, 60.0], [0.0, 0.0, 1.0]])
    cam = DistortedCamera(k_src, width, height, "brown_conrady", np.array([k1, 0.0, 0.0, 0.0]))

    views: UndistortedRigViews = undistort_rig_views(np.zeros((1, height, width, 3), dtype=np.uint8), [cam], alpha=1.0)

    found: Bool[ndarray, "h w"] = views.inv_map_x[0] >= 0.0
    assert float(found.mean()) > 0.65  # at k1 = -0.3 the formula folds back, and no ray reaches the corners
    x: Float64[ndarray, "n"] = (views.inv_map_x[0][found] + 0.5 - views.k_pinhole[0, 0, 2]) / views.k_pinhole[0, 0, 0]
    y: Float64[ndarray, "n"] = (views.inv_map_y[0][found] + 0.5 - views.k_pinhole[0, 1, 2]) / views.k_pinhole[0, 1, 1]
    lens: Float64[ndarray, "n"] = 1.0 + k1 * (x**2 + y**2)
    rows, cols = np.nonzero(found)
    error_px: Float64[ndarray, "n"] = np.hypot(focal * x * lens + 80.0 - (cols + 0.5), focal * y * lens + 60.0 - (rows + 0.5))
    assert float(error_px.max()) < 0.05


def test_pinhole_camera_is_exact_identity_in_undistort_and_remap() -> None:
    width, height = 64, 48
    k_src: Float64[ndarray, "3 3"] = np.array([[50.0, 0.0, 32.5], [0.0, 50.0, 24.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam = DistortedCamera(k_matrix=k_src, width=width, height=height, distortion_model="pinhole")
    rgb: UInt8[ndarray, "1 h w 3"] = np.random.default_rng(0).integers(0, 256, size=(1, height, width, 3), dtype=np.uint8)
    depth: Float32[ndarray, "1 h w"] = np.random.default_rng(1).uniform(0.5, 4.0, size=(1, height, width)).astype(np.float32)

    undistorted: UndistortedRigViews = undistort_rig_views(rgb, [cam])
    mapped_depth, _ = remap_depth_to_original(depth, undistorted)

    np.testing.assert_array_equal(undistorted.images, rgb)
    np.testing.assert_allclose(undistorted.k_pinhole[0], k_src)
    np.testing.assert_array_equal(mapped_depth, depth)


def test_predict_distorted_undistorts_and_maps_depth_and_confidence_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """DMapRigDepthPredictor.predict_distorted undistorts inputs, calls __call__, and remaps depth+conf back."""
    import torch

    from monopriors.models.rig_depth.base_rig_depth import RigDepthPrediction
    from monopriors.models.rig_depth.dmap_rig import DistortedRigDepthPrediction, DMapRigDepthPredictor

    width, height = 80, 60
    k_src: Float64[ndarray, "3 3"] = np.array([[60.0, 0.0, 40.0], [0.0, 60.0, 30.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam = DistortedCamera(
        k_matrix=k_src,
        width=width,
        height=height,
        distortion_model="brown_conrady",
        distortion_coeffs=np.array([-0.13, 0.12, 0.0, 0.0, 0.0], dtype=np.float64),
    )
    images: UInt8[ndarray, "2 h w 3"] = np.zeros((2, height, width, 3), dtype=np.uint8)
    poses: Float64[ndarray, "2 4 4"] = np.tile(np.eye(4, dtype=np.float64), (2, 1, 1))
    poses[1, 0, 3] = 0.5

    predictor = object.__new__(DMapRigDepthPredictor)

    def _fake_call(
        self: DMapRigDepthPredictor,
        imgs: UInt8[ndarray, "s h w 3"],
        rays: Float32[ndarray, "s h w 3"],
        cam_types: ndarray,
        cam_T_ref: Float64[ndarray, "s 4 4"] | None,
    ) -> RigDepthPrediction:
        assert (cam_types == 1).all()
        assert cam_T_ref is not None
        s, h, w = imgs.shape[:3]
        return RigDepthPrediction(
            depth_m=torch.full((s, h, w), 2.5, dtype=torch.float32),
            confidence=torch.full((s, h, w), 10.0, dtype=torch.float32),
            mask=torch.ones((s, h, w), dtype=torch.float32),
            scale=1.0,
        )

    monkeypatch.setattr(DMapRigDepthPredictor, "__call__", _fake_call)
    out: DistortedRigDepthPrediction = predictor.predict_distorted(images, [cam, cam], poses, map_to_original=True)
    assert out.depth_original_m is not None
    assert out.confidence_original is not None
    valid = out.depth_original_m > 0.0
    assert float(valid.mean()) > 0.5
    np.testing.assert_allclose(out.depth_original_m[valid], 2.5)
    np.testing.assert_allclose(out.confidence_original[valid], 10.0)


def test_zero_coeff_kb4_still_rectifies_equidistant_projection() -> None:
    """Zero-coefficient KB4 uses equidistant r=f*theta (not pinhole r=f*tan(theta)) and must be rectified."""
    width, height = 160, 120
    k_src: Float64[ndarray, "3 3"] = np.array([[80.0, 0.0, 80.5], [0.0, 80.0, 60.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam = DistortedCamera(
        k_matrix=k_src,
        width=width,
        height=height,
        distortion_model="kannala_brandt",
        distortion_coeffs=np.zeros(4, dtype=np.float64),
    )
    rgb: UInt8[ndarray, "1 h w 3"] = np.zeros((1, height, width, 3), dtype=np.uint8)
    undistorted: UndistortedRigViews = undistort_rig_views(rgb, [cam], alpha=0.0)
    # Off-axis corner pixel must NOT map identically (equidistant != perspective).
    dx: float = abs(float(undistorted.map_x[0, 5, 5]) - 5.0)
    assert dx > 1.0, f"zero-coeff KB4 was wrongly treated as pinhole identity (dx={dx:.3f} px)"
