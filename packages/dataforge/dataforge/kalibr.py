"""Kalibr's camchain camera block and IMU noise model as strict pyserde records (TUM-VI, Hilti 2026)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from jaxtyping import Float64
from numpy import ndarray
from serde import coerce, field, serde

from dataforge.basalt import CalibratedCamera, Kb4Intrinsics, rig_pose


def row_major_4x4(rows: list[list[float]]) -> Float64[ndarray, "4 4"]:
    """A Kalibr 4x4 (a list of four rows) as an array; anything but 4x4 is refused."""
    matrix: Float64[ndarray, "r c"] = np.array(rows, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"expected a 4x4 transform, got shape {matrix.shape}")
    return matrix


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class KalibrCamera:
    """One ``cam<N>`` block of a Kalibr camchain with an equidistant (KB4) lens; keys not read here are ignored.

    ``dataforge.robocap_kalibr.KalibrCamWithExtrinsic`` reads the same block, but takes any model
    string and plain lists. This class is the strict door: it refuses another projection or distortion model and a
    wrong-length vector when the file is read, not later in ``kb4_camera``.
    """

    cam_T_imu: Float64[ndarray, "4 4"] = field(rename="T_cam_imu", deserializer=row_major_4x4)
    """Kalibr's ``T_cam_imu``: maps a point in the IMU frame into this camera's frame."""
    camera_model: Literal["pinhole"]
    """Projection; ``pinhole`` with an equidistant distortion is Kannala-Brandt (KB4)."""
    distortion_model: Literal["equidistant"]
    """Distortion family; ``equidistant`` is KB4's four radial terms."""
    distortion_coeffs: tuple[float, float, float, float]
    """k1 k2 k3 k4."""
    intrinsics: tuple[float, float, float, float]
    """fx fy cx cy, pixels."""
    resolution: tuple[int, int]
    """Width, height in pixels."""


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class ImuNoise:
    """Kalibr's continuous-time IMU noise model and the sample rate (TUM-VI's ``dso/imu_config.yaml``, Hilti 2026's ``imu0`` block).

    ``dataforge.datasets.robocap._KalibrImu`` reads the same five keys, but it is private to that converter and makes
    every key optional (RoboCap's vendor files may omit some), so it would accept an imu_config without a noise term.
    Here every key is required; sharing one strict class would change RoboCap's door, which these converters do not own.
    """

    accelerometer_noise_density: float
    """m/s^2/sqrt(Hz)."""
    accelerometer_random_walk: float
    """m/s^3/sqrt(Hz)."""
    gyroscope_noise_density: float
    """rad/s/sqrt(Hz)."""
    gyroscope_random_walk: float
    """rad/s^2/sqrt(Hz)."""
    update_rate: float
    """Nominal sample rate, Hz."""


def kb4_camera(index: int, camera: KalibrCamera) -> CalibratedCamera:
    """One Kalibr camera as dataforge's validated record: KB4 intrinsics, its pose in the rig (IMU) frame."""
    fx, fy, cx, cy = camera.intrinsics
    k1, k2, k3, k4 = camera.distortion_coeffs
    return CalibratedCamera(
        index=index,
        rig_pose=rig_pose(np.linalg.inv(camera.cam_T_imu)),
        resolution=camera.resolution,
        model=Kb4Intrinsics(fx=fx, fy=fy, cx=cx, cy=cy, k1=k1, k2=k2, k3=k3, k4=k4),
    )
