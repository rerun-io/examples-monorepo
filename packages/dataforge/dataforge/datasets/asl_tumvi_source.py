"""TUM-VI's raw ASL sequence layout, read through pyserde and ``dataforge.euroc``: the door TUM-VI comes in by.

Every ``dataset-<name>_512_16`` directory of the TUM Visual-Inertial benchmark holds::

    mav0/cam0/data.csv, mav0/cam0/data/<ns>.png    512x512 16-bit grayscale, 20 Hz
    mav0/cam1/...                                  the right camera, hardware-synchronized with cam0
    mav0/imu0/data.csv                             200 Hz gyro (rad/s) + accel (m/s^2)
    mav0/mocap0/data.csv                           world_T_imu0 from the motion-capture room, ~120 Hz
    dso/camchain.yaml                              Kalibr: equidistant (KB4) intrinsics and T_cam_imu per camera
    dso/imu_config.yaml                            Kalibr IMU noise model (the inflated values, as the file states)

The csvs are EuRoC-style, so ``dataforge.euroc`` decodes them and ``dataforge.datasets.asl`` pairs and converts them. The two
yaml files are records read whole, so each is a pyserde record; unknown keys are allowed (their schema is not ours to
police). Kalibr states ``T_cam_imu``; the rig frame is the IMU frame, so a camera's rig pose is its inverse (basalt's
``T_imu_cam``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from jaxtyping import Float64
from numpy import ndarray
from serde import SerdeError, coerce, field, serde
from serde.yaml import from_yaml
from yaml import YAMLError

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
    """One ``cam<N>`` block of camchain.yaml.

    ``dataforge.robocap_kalibr.KalibrCamWithExtrinsic`` reads the same block, but takes any model
    string and plain lists. This class is the strict door: it refuses another projection or distortion model and a
    wrong-length vector when the file is read, not later in ``kb4_camera``.
    """

    cam_T_imu: Float64[ndarray, "4 4"] = field(rename="T_cam_imu", deserializer=row_major_4x4)
    """Kalibr's ``T_cam_imu``: maps a point in the IMU frame into this camera's frame."""
    camera_model: Literal["pinhole"]
    """Projection; TUM-VI ships ``pinhole`` with an equidistant distortion, which is Kannala-Brandt (KB4)."""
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
class Camchain:
    """A whole ``dso/camchain.yaml``: the stereo pair."""

    cam0: KalibrCamera
    """The left camera."""
    cam1: KalibrCamera
    """The right camera."""


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class ImuNoise:
    """A whole ``dso/imu_config.yaml``: Kalibr's continuous-time IMU noise model and the sample rate.

    ``dataforge.datasets.robocap._KalibrImu`` reads the same five keys, but it is private to that converter and makes
    every key optional (RoboCap's vendor files may omit some), so it would accept an imu_config without a noise term.
    Here every key is required; sharing one strict class would change RoboCap's door, which this converter does not own.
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


def read_camchain(path: Path) -> tuple[CalibratedCamera, ...]:
    """``dso/camchain.yaml`` as the two cameras, in ``cam0``, ``cam1`` order.

    Raises:
        ValueError: The file is not a two-camera equidistant Kalibr camchain.
    """
    try:
        chain: Camchain = from_yaml(Camchain, path.read_text())
    except (SerdeError, YAMLError) as error:
        raise ValueError(f"{path}: not a TUM-VI camchain: {error}") from error
    return (kb4_camera(0, chain.cam0), kb4_camera(1, chain.cam1))


def read_imu_noise(path: Path) -> ImuNoise:
    """``dso/imu_config.yaml`` as the IMU noise model.

    Raises:
        ValueError: A noise term or the rate is missing or not a number.
    """
    try:
        return from_yaml(ImuNoise, path.read_text())
    except (SerdeError, YAMLError) as error:
        raise ValueError(f"{path}: not a TUM-VI imu_config: {error}") from error
