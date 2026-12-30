"""Pixels of calibrated cameras to rays: the only place of this package that knows lens models."""

from typing import TypeAlias

import cv2
import numpy as np
from jaxtyping import Float64
from numpy import ndarray
from simplecv.camera_parameters import BrownConradyDistortion, Extrinsics, Fisheye62Parameters, KannalaBrandtDistortion, PinholeParameters
from simplecv.catalog_calibration import CatalogCameraCalibration

RigCamera: TypeAlias = PinholeParameters | Fisheye62Parameters
"""A calibrated camera: intrinsics at the size of its frames, pose, and Brown-Conrady or Kannala-Brandt distortion."""


def unproject_pixels(camera: RigCamera, pixels_uv: Float64[ndarray, "n 2"]) -> Float64[ndarray, "n 3"]:
    """Camera-frame rays (x right, y down, z forward; any length) of pixels."""
    k_matrix: Float64[ndarray, "3 3"] = np.asarray(camera.intrinsics.k_matrix, dtype=np.float64)
    if isinstance(camera, Fisheye62Parameters):
        return _unproject_kannala_brandt(camera.distortion or KannalaBrandtDistortion(), k_matrix, pixels_uv)
    lens: BrownConradyDistortion | None = camera.distortion
    if lens is None:
        plane: Float64[ndarray, "n 2"] = (pixels_uv - k_matrix[:2, 2]) / k_matrix[[0, 1], [0, 1]]
    else:
        coefficients: Float64[ndarray, "14"] = np.array(
            [lens.k1, lens.k2, lens.p1, lens.p2, lens.k3, lens.k4, lens.k5, lens.k6, lens.s1, lens.s2, lens.s3, lens.s4, lens.tau_x, lens.tau_y]
        )
        plane = cv2.undistortPoints(pixels_uv.reshape(-1, 1, 2), k_matrix, coefficients).reshape(-1, 2).astype(np.float64)
    return np.column_stack([plane, np.ones(len(plane))])


def _unproject_kannala_brandt(
    lens: KannalaBrandtDistortion, k_matrix: Float64[ndarray, "3 3"], pixels_uv: Float64[ndarray, "n 2"]
) -> Float64[ndarray, "n 3"]:
    """Newton on the angle polynomial. The tangential terms are left out: on the rigs here they move a ray by less than
    0.1 degrees, far less than the width of a person."""
    plane: Float64[ndarray, "n 2"] = (pixels_uv - k_matrix[:2, 2]) / k_matrix[[0, 1], [0, 1]]
    bent: Float64[ndarray, "n"] = np.hypot(plane[:, 0], plane[:, 1])
    radial: list[float] = [1.0, lens.k1, lens.k2, lens.k3, lens.k4, lens.k5, lens.k6]
    theta: Float64[ndarray, "n"] = np.minimum(bent, 1.5)
    for _ in range(20):
        value: Float64[ndarray, "n"] = sum((k * theta ** (2 * i + 1) for i, k in enumerate(radial)), np.zeros_like(theta))
        slope: Float64[ndarray, "n"] = sum(((2 * i + 1) * k * theta ** (2 * i) for i, k in enumerate(radial)), np.zeros_like(theta))
        theta = np.clip(theta - (value - bent) / np.where(np.abs(slope) > 1e-6, slope, 1e-6), 0.0, 1.55)
    across: Float64[ndarray, "n"] = np.where(bent > 1e-12, np.sin(theta) / np.maximum(bent, 1e-12), 1.0)
    return np.column_stack([plane * across[:, None], np.cos(theta)])


def camera_from_catalog(calibration: CatalogCameraCalibration, world_T_cam: Float64[ndarray, "4 4"] | None = None) -> RigCamera:
    """A catalog camera as a :data:`RigCamera`, at its own pose or at ``world_T_cam`` (a camera on a moving rig).

    Raises:
        ValueError: For a lens model without a ray function here.
    """
    pinhole: PinholeParameters = calibration.pinhole
    extrinsics: Extrinsics = pinhole.extrinsics if world_T_cam is None else Extrinsics(world_R_cam=world_T_cam[:3, :3], world_t_cam=world_T_cam[:3, 3])
    if calibration.distortion is None:
        return PinholeParameters(name=pinhole.name, extrinsics=extrinsics, intrinsics=pinhole.intrinsics)
    values: list[float] = [float(v) for v in calibration.distortion.coefficients]
    match calibration.distortion.model:
        case "brown_conrady":
            return PinholeParameters(name=pinhole.name, extrinsics=extrinsics, intrinsics=pinhole.intrinsics, distortion=BrownConradyDistortion(*values))
        case "kannala_brandt" | "fisheye624":
            # Logged as k1..k6, p1, p2 and, for FISHEYE624, four thin-prism terms.
            return Fisheye62Parameters(
                name=pinhole.name, extrinsics=extrinsics, intrinsics=pinhole.intrinsics, distortion=KannalaBrandtDistortion(*values[:8])
            )
        case model:
            raise ValueError(f"{pinhole.name}: no ray function for the lens model {model!r}")
