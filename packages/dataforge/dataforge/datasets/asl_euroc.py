"""EuRoC MAV (ETH ASL's micro aerial vehicle benchmark) from its raw tree, through ``dataforge.datasets.asl``.

One directory per sequence (``MH_01_easy`` ... ``V2_03_difficult``) becomes ``euroc__<name>``. What EuRoC states beyond
the shared tree: each camera's ``cam<N>/sensor.yaml`` (pinhole, radial-tangential, ``T_BS`` = body_T_cam), the IMU's
``imu0/sensor.yaml`` (``T_BS`` identity, so the body frame is the rig frame; the layer carries ``BASALT_IMU``) and the ground truth
``state_groundtruth_estimate0`` (world_T_imu0, 200 Hz). README, "EuRoC MAV (euroc)", has the measured facts and what is
not converted.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal
from zipfile import ZipFile

import numpy as np
from jaxtyping import Float64
from numpy import ndarray
from serde import SerdeError, coerce, field, from_dict, serde
from serde.yaml import from_yaml
from simplecv.imu_calibration import ImuCalibration
from yaml import YAMLError

from dataforge import paths, transports
from dataforge.basalt import CalibratedCamera, Radtan8Intrinsics, rig_pose
from dataforge.datasets.asl import NUM_CAMERAS, AslConfig, AslDataset, AslLayout
from dataforge.datasets.base import RemoteSequence

GT_CSV: str = "mav0/state_groundtruth_estimate0/data.csv"
"""EuRoC's ground truth, relative to a sequence."""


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


def read_imu_sensor(path: Path) -> ImuSensor:
    """``imu0/sensor.yaml``, checked: the IMU must be the body frame.

    Its noise values are not what the sensor_metadata layer carries (``BASALT_IMU``, docs/euroc.md says why); they stay
    readable here for the A/B that would revisit that.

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
    return sensor


BASALT_IMU: ImuCalibration = ImuCalibration(
    gyro_noise_density=0.000282,
    accel_noise_density=0.016,
    gyro_bias_random_walk=0.0001,
    accel_bias_random_walk=0.001,
    rate_hz=200.0,
    source=(
        "Basalt's EuRoC calibration euroc_ds_calib.json (sha256=ad8c5a18c48c55dacf61d18ebbc18cd7d4f3acccd5840bd5a5cd8646adb6271c; "
        "the estimator settings RootSLAM ran EuRoC with); EuRoC's own imu0/sensor.yaml values deliberately not used: "
        "packages/dataforge/docs/euroc.md"
    ),
)
"""The noise model every EuRoC sensor_metadata layer carries: Basalt's tuned sigmas (isotropic; its static biases are not
carried), chosen over imu0/sensor.yaml's by an 11-sequence slam-rs A/B. docs/euroc.md has both value sets and the A/B."""


def imu_calibration(sequence: Path) -> ImuCalibration:
    """``BASALT_IMU``, once ``imu0/sensor.yaml`` confirms the IMU is the body frame the cameras are posed in."""
    read_imu_sensor(sequence / "mav0/imu0/sensor.yaml")
    return BASALT_IMU


BITSTREAMS: str = "https://www.research-collection.ethz.ch/server/api/core/bitstreams"
"""The ETH research collection's file endpoint: ``<BITSTREAMS>/<uuid>/content``."""

ROOMS: dict[str, tuple[str, transports.FileIntegrity]] = {
    "machine_hall": ("7b2419c1-62b5-4714-b7f8-485e5fe3e5fe", transports.FileIntegrity(12_683_729_426, "md5", "363f5c2502b469cdd97ef85997714806")),
    "vicon_room1": ("02ecda9a-298f-498b-970c-b7c44334d880", transports.FileIntegrity(6_042_263_426, "md5", "5ce06b405827e453a82523d3ca9c2fd0")),
    "vicon_room2": ("ea12bc01-3677-4b4c-853d-87c7870b8c44", transports.FileIntegrity(6_013_384_949, "md5", "c6347f4e0476aaa9a43a919c163c49c5")),
}
"""EuRoC's smallest download units: one zip per room, holding a ROS bag and an ASL zip (``<room>/<seq>/<seq>.zip``) per
sequence; bitstream uuid, size and the MD5 the collection's API lists (``<BITSTREAMS>/<uuid>``, 2026-11-30)."""

EUROC_SEQUENCES: dict[str, str] = {
    **{name: "machine_hall" for name in ("MH_01_easy", "MH_02_easy", "MH_03_medium", "MH_04_difficult", "MH_05_difficult")},
    **{name: "vicon_room1" for name in ("V1_01_easy", "V1_02_medium", "V1_03_difficult")},
    **{name: "vicon_room2" for name in ("V2_01_easy", "V2_02_medium", "V2_03_difficult")},
}
"""Every sequence and the room archive that holds it."""

CONVERTED_DIRS: tuple[str, ...] = ("mav0/cam0/", "mav0/cam1/", "mav0/imu0/", "mav0/state_groundtruth_estimate0/")
"""What convert reads of a sequence's ASL zip; ``leica0``/``vicon0``, ``pointcloud0`` and ``body.yaml`` are not extracted."""


def fetch_sequences(root: Path, sequences: tuple[str, ...] | None) -> None:
    """Fetch the room archives holding ``sequences`` (all 11 for None) and extract each one's ``CONVERTED_DIRS`` to ``root/<seq>``."""
    names: list[str] = list(EUROC_SEQUENCES) if sequences is None else list(sequences)
    unknown: list[str] = [name for name in names if name not in EUROC_SEQUENCES]
    if unknown:
        raise ValueError(f"euroc ships no sequence {', '.join(unknown)}; it has {', '.join(EUROC_SEQUENCES)}")
    rooms: list[str] = sorted({EUROC_SEQUENCES[name] for name in names})
    report: transports.FetchReport = transports.FetchReport()
    jobs: list[transports.FetchJob] = [
        transports.FetchJob(f"{BITSTREAMS}/{ROOMS[room][0]}/content", root / f"{room}.zip", ROOMS[room][1]) for room in rooms
    ]
    transports.fetch_verified_many(jobs, workers=len(jobs), report=report)
    extracted: transports.FetchReport = transports.FetchReport()
    for name in names:
        room: str = EUROC_SEQUENCES[name]
        with ZipFile(root / f"{room}.zip") as outer, ZipFile(outer.open(f"{room}/{name}/{name}.zip")) as asl:
            members = [info for info in asl.infolist() if info.filename.startswith(CONVERTED_DIRS) and not info.is_dir()]
            transports.extract_zip_members(asl, members, root / name, extracted)
    print(f"euroc download: {len(rooms)} room archive(s), {report.summary()}; extracted {extracted.fetched} file(s) of {len(names)} sequence(s)")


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
    read_imu_calibration=imu_calibration,
    gt_csv=GT_CSV,
    gt_source="state_groundtruth_estimate0 (Vicon / Leica MS50 fused with the IMU, world_T_imu0)",
    # Measured on all 11: the accelerometer read through the gt rotation averages +z at 0.998-1.0 of its norm.
    world_up="+z",
    chase_distance_m=4.0,
    # The stereo baseline is 11 cm.
    image_plane_distance=0.1,
    fetch=fetch_sequences,
    archive=lambda name: f"{EUROC_SEQUENCES[name]}.zip",
)
"""EuRoC's place in the ASL format."""


@dataclass
class EurocConfig(AslConfig):
    """EuRoC MAV: hardware-synchronized radtan stereo, a 200 Hz IMU and Vicon / Leica ground truth (raw ASL tree)."""

    command: ClassVar[str] = "euroc"
    """Registry key and CLI subcommand."""
    layout: ClassVar[AslLayout] = EUROC
    """EuRoC's calibration, ground truth and world."""
    _target: type = field(default_factory=lambda: EurocDataset)
    """Dataset class instantiated by ``setup()``."""
    root: Path = field(default_factory=lambda: paths.raw_root() / "euroc")
    """The raw tree holding one directory per sequence (``MH_01_easy`` ...); only read."""

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        """All three sequences of ``vicon_room1``: ETH serves one archive per room, so they cost one 6.04 GB download."""
        return (
            "V1_01_easy",  # slow motion, the cleanest case
            "V1_02_medium",  # the smallest ASL zip (668 MB)
            "V1_03_difficult",  # fast motion and motion blur, the hardest of the room
        )


class EurocDataset(AslDataset):
    """EuRoC: the shared ASL converter, plus the listing of ETH's room archives."""

    final_per_raw: ClassVar[float] = 0.0147
    """Measured 2026-12-07 on all 11 sequences (NAS ``dataforge-rrd/euroc``, timing/convert.jsonl of 2026-11-30): 0.364 GB of
    layers from the 24.7 GB of the three room archives."""

    def remote_sequences(self) -> list[RemoteSequence]:
        """Every sequence, grouped by room (machine hall, vicon room 1, vicon room 2: the scene and its ground-truth system).

        ETH serves one archive per room, so each sequence counts an equal share of its room's archive and lists no files of its own.
        """
        rooms: list[str] = list(EUROC_SEQUENCES.values())
        return [
            RemoteSequence(key=name, size_bytes=ROOMS[room][1].size_bytes // rooms.count(room), files=(), group=room)
            for name, room in EUROC_SEQUENCES.items()
        ]
