"""EuRoC MAV (ETH ASL's micro aerial vehicle benchmark): an ASL-format dataset (``datasets.asl``) from its raw tree.

Each local sequence directory (``MH_01_easy`` ... ``V2_03_difficult``, the ASL zip extracted) becomes ``euroc__<name>``,
with the layers ``datasets.asl`` describes. A sequence holds::

    mav0/cam0/data.csv, mav0/cam0/data/<ns>.png    752x480 8-bit grayscale, 20 Hz (VI-Sensor, MT9M034)
    mav0/cam1/...                                  the right camera, hardware-synchronized with cam0
    mav0/cam<N>/sensor.yaml                        pinhole + radial-tangential intrinsics, T_BS (body_T_cam)
    mav0/imu0/data.csv, mav0/imu0/sensor.yaml      200 Hz ADIS16448, its noise model; T_BS identity: the body is the IMU
    mav0/state_groundtruth_estimate0/data.csv      world_T_imu0 at 200 Hz: ASL's batch fit of the Vicon or Leica poses
                                                   and the IMU, time offset estimated

What EuRoC adds to the shared path:

* the cameras come from each ``cam<N>/sensor.yaml``: radtan4 (k1 k2 p1 p2) as basalt's ``pinhole-radtan8`` with a zero
  rational tail and no validity radius (``rpmax`` 0, the bound off, as Basalt's EuRoC calibration states it).
  ``T_BS`` is the camera's pose in the body frame, and the body is the IMU, so it is the rig pose as it stands;
* the ground truth is ``state_groundtruth_estimate0`` (world_T_imu0, the body pose; not VSLAM-LAB's cam0 positions).
  It starts 0.9-2.4 s after the first frame and ends about 1 s before the last, one span on every sequence;
* the noise model is ``imu0/sensor.yaml``'s own (EuRoC's datasheet values), not Basalt's tuned sigmas; the slam-rs
  docs (``docs/reproduce.md``, EuRoC) say how the two compare;
* not converted: ``leica0`` (the Machine Hall's laser-tracker prism positions), ``vicon0`` (the Vicon Room's raw marker
  body poses) and ``pointcloud0`` (the Vicon Room's laser scan). The first two are inputs of the ground truth, not
  another one; the scan is a static map a later layer can add.

The raw tree is fetched by hand (ETH's research collection), one ``<sequence>.zip`` extracted per sequence directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np
from jaxtyping import Float64
from numpy import ndarray
from serde import SerdeError, coerce, field, from_dict, serde
from serde.yaml import from_yaml
from simplecv.imu_calibration import ImuCalibration
from yaml import YAMLError

from dataforge import paths
from dataforge.basalt import CalibratedCamera, FollowFrame, Radtan8Intrinsics, rig_pose
from dataforge.datasets.asl import NUM_CAMERAS, AslConfig, AslLayout

GT_CSV: str = "mav0/state_groundtruth_estimate0/data.csv"
"""EuRoC's ground truth, relative to a sequence."""
FOLLOW: FollowFrame = FollowFrame(forward=(0.011, 0.025, 1.0), up=(1.0, -0.017, -0.011))
"""Where the rig looks, in the IMU frame: ``basalt.follow_frame`` of the cameras (identical in all 11 sequences). The
cameras look along IMU +z with image-up along IMU +x, so no camera needs a quarter turn."""


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class AslMatrix:
    """A sensor.yaml matrix block: ``rows``, ``cols`` and the values row by row."""

    rows: int
    """Row count."""
    cols: int
    """Column count."""
    data: tuple[float, ...]
    """The values, row-major."""


def body_T_sensor(block: dict[str, object]) -> Float64[ndarray, "4 4"]:
    """A sensor.yaml ``T_BS`` block as a 4x4; anything but a 4x4 of 16 values is refused."""
    matrix: AslMatrix = from_dict(AslMatrix, block)
    if (matrix.rows, matrix.cols, len(matrix.data)) != (4, 4, 16):
        raise ValueError(f"T_BS must be 4x4 with 16 values, got {matrix.rows}x{matrix.cols} with {len(matrix.data)}")
    return np.array(matrix.data, dtype=np.float64).reshape(4, 4)


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class CameraSensor:
    """One ``mav0/cam<N>/sensor.yaml``: a pinhole with radial-tangential distortion, posed in the body frame."""

    body_T_cam: Float64[ndarray, "4 4"] = field(rename="T_BS", deserializer=body_T_sensor)
    """``T_BS``: maps a point in this camera's frame into the body (IMU) frame."""
    camera_model: Literal["pinhole"]
    """Projection."""
    distortion_model: Literal["radial-tangential"]
    """Distortion family: radtan4, k1 k2 p1 p2."""
    distortion_coefficients: tuple[float, float, float, float]
    """k1 k2 p1 p2."""
    intrinsics: tuple[float, float, float, float]
    """fu fv cu cv, pixels."""
    resolution: tuple[int, int]
    """Width, height in pixels."""


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class ImuSensor:
    """``mav0/imu0/sensor.yaml``: the IMU's pose in the body frame and its continuous-time noise model."""

    body_T_imu: Float64[ndarray, "4 4"] = field(rename="T_BS", deserializer=body_T_sensor)
    """``T_BS``: identity on every sequence, the body frame is the IMU's."""
    rate_hz: float
    """Nominal sample rate, Hz."""
    gyroscope_noise_density: float
    """rad/s/sqrt(Hz)."""
    gyroscope_random_walk: float
    """rad/s^2/sqrt(Hz)."""
    accelerometer_noise_density: float
    """m/s^2/sqrt(Hz)."""
    accelerometer_random_walk: float
    """m/s^3/sqrt(Hz)."""


def read_sensor_cameras(mav0: Path) -> tuple[CalibratedCamera, ...]:
    """``cam0/sensor.yaml`` and ``cam1/sensor.yaml`` as the two cameras, posed in the IMU (body) frame.

    Raises:
        ValueError: A file is not a pinhole radial-tangential EuRoC camera; the message names it.
    """
    cameras: list[CalibratedCamera] = []
    for index in range(NUM_CAMERAS):
        path: Path = mav0 / f"cam{index}/sensor.yaml"
        try:
            sensor: CameraSensor = from_yaml(CameraSensor, path.read_text())
        except (SerdeError, YAMLError, ValueError) as error:
            raise ValueError(f"{path}: not an EuRoC camera: {error}") from error
        fx, fy, cx, cy = sensor.intrinsics
        k1, k2, p1, p2 = sensor.distortion_coefficients
        cameras.append(
            CalibratedCamera(
                index=index,
                rig_pose=rig_pose(sensor.body_T_cam),
                resolution=sensor.resolution,
                model=Radtan8Intrinsics(fx=fx, fy=fy, cx=cx, cy=cy, k1=k1, k2=k2, p1=p1, p2=p2, k3=0.0, k4=0.0, k5=0.0, k6=0.0, rpmax=0.0),
            )
        )
    return tuple(cameras)


def read_imu_sensor(path: Path) -> ImuCalibration:
    """``imu0/sensor.yaml``'s noise model, as the sensor_metadata layer carries it.

    Raises:
        ValueError: The file is not an EuRoC IMU, or its ``T_BS`` is not identity (the rig frame is the IMU frame and
            the cameras are posed against the body, so the two must be one frame); the message names the file.
    """
    try:
        sensor: ImuSensor = from_yaml(ImuSensor, path.read_text())
    except (SerdeError, YAMLError, ValueError) as error:
        raise ValueError(f"{path}: not an EuRoC IMU: {error}") from error
    if not np.allclose(sensor.body_T_imu, np.eye(4)):
        raise ValueError(f"{path}: the IMU is not the body frame (T_BS is not identity), so the cameras' T_BS are not rig poses")
    return ImuCalibration(
        gyro_noise_density=sensor.gyroscope_noise_density,
        accel_noise_density=sensor.accelerometer_noise_density,
        gyro_bias_random_walk=sensor.gyroscope_random_walk,
        accel_bias_random_walk=sensor.accelerometer_random_walk,
        rate_hz=sensor.rate_hz,
        source="EuRoC mav0/imu0/sensor.yaml (ADIS16448 noise model as the dataset ships it)",
    )


EUROC: AslLayout = AslLayout(
    label="euroc",
    sequence_glob="*",
    sequence_name=lambda directory: directory.name,
    required_files=(
        "mav0/cam0/data.csv",
        "mav0/cam1/data.csv",
        "mav0/imu0/data.csv",
        "mav0/cam0/sensor.yaml",
        "mav0/cam1/sensor.yaml",
        "mav0/imu0/sensor.yaml",
        GT_CSV,
    ),
    read_cameras=lambda sequence: read_sensor_cameras(sequence / "mav0"),
    read_imu_calibration=lambda sequence: read_imu_sensor(sequence / "mav0/imu0/sensor.yaml"),
    gt_csv=GT_CSV,
    gt_source="state_groundtruth_estimate0 (Vicon / Leica MS50 fused with the IMU, world_T_imu0)",
    # Measured on all 11: the accelerometer read through the gt rotation averages +z at 0.998-1.0 of its norm.
    world_up="+z",
    follow=FOLLOW,
    # The stereo baseline is 11 cm.
    image_plane_distance=0.1,
)
"""EuRoC's place in the ASL format."""


@dataclass
class EurocConfig(AslConfig):
    """EuRoC MAV: hardware-synchronized radtan stereo, a 200 Hz IMU and Vicon / Leica ground truth (raw ASL tree)."""

    command: ClassVar[str] = "euroc"
    """Registry key, CLI subcommand and catalog dataset."""
    layout: ClassVar[AslLayout] = EUROC
    """EuRoC's calibration, ground truth and world."""
    root: Path = field(default_factory=lambda: paths.raw_root() / "euroc")
    """The raw tree holding one directory per sequence (``MH_01_easy`` ...); only read."""
