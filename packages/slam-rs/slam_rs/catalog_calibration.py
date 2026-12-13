"""Convert catalog camera and IMU geometry into estimator calibration."""

from collections.abc import Sequence
from dataclasses import dataclass

from jaxtyping import Float64
from numpy import ndarray
from simplecv.imu_calibration import ImuCalibration

from slam_rs import _core
from slam_rs.rig import CameraCalib as CameraCalib
from slam_rs.rig import CameraModelName as CameraModelName
from slam_rs.rig import ImuCalib as ImuCalib

CHILD_FROM_PARENT: int = 2
"""``rr.TransformRelation.ChildFromParent``."""


@dataclass(slots=True, frozen=True)
class CameraStatics:
    """One camera node's static components as stored in the catalog (column-major matrices)."""

    distortion_model: str
    """``simplecv.components.DistortionModel``."""
    distortion_coefficients: Float64[ndarray, " n_slots"]
    """Fixed-width coefficient list; unused tail must be zero."""
    image_from_camera: Float64[ndarray, " 9"]
    """``Pinhole:image_from_camera``, flat column-major."""
    resolution_wh: Float64[ndarray, " 2"]
    """``Pinhole:resolution``, ``(width, height)`` in pixels."""
    transform_mat3x3: Float64[ndarray, " 9"]
    """Camera ``Transform3D:mat3x3``, flat column-major."""
    transform_translation: Float64[ndarray, " 3"]
    """Camera ``Transform3D:translation``."""
    transform_relation: int
    """``Transform3D:relation``; must be :data:`CHILD_FROM_PARENT`."""
    distortion_valid_radius: float | None
    """Optional valid radius ``rpmax``."""
    rolling_shutter_readout_s: float | None
    """Optional ``rolling_shutter_readout_s``."""


def scale_principal_point(value: float, downscale: int) -> float:
    """Scale a principal-point coordinate by pixel centers: ``(c + 0.5) / d - 0.5``."""
    return (value + 0.5) / downscale - 0.5


def camera_calib(index: int, statics: CameraStatics, downscale: int = 1, imu_T_rig: Sequence[float] | None = None) -> CameraCalib:
    """Convert raw camera statics into estimator calibration via Rust's catalog rules."""
    return _core.catalog_camera_calib(index, statics, downscale, imu_T_rig)


def imu_calib(calibration: ImuCalibration, imu_T_body: Float64[ndarray, "4 4"], applied_time_shift_ns: int, gravity_ms2: float | None) -> ImuCalib:
    """Convert catalog IMU calibration into estimator units without re-aligning samples."""
    return _core.catalog_imu_calib(calibration, imu_T_body, applied_time_shift_ns, gravity_ms2)
