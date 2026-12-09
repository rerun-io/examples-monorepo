"""EuRoC MAV (ETH ASL's micro aerial vehicle benchmark) from its raw tree, through ``dataforge.datasets.asl``.

One directory per sequence (``MH_01_easy`` ... ``V2_03_difficult``) becomes ``euroc__<name>``. What EuRoC states beyond
the shared tree: each camera's ``cam<N>/sensor.yaml`` (pinhole, radial-tangential, ``T_BS`` = body_T_cam), the IMU's
``imu0/sensor.yaml`` (``T_BS`` identity, so the body frame is the rig frame; the layer carries ``BASALT_IMU``) and the ground truth
``state_groundtruth_estimate0`` (world_T_imu0, 200 Hz). README, "EuRoC MAV (euroc)", has the measured facts and what is
not converted.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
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
from dataforge.euroc_archives import EUROC_FINAL_PER_RAW, EUROC_SEQUENCES, EUROC_SMOKE_SEGMENTS, ROOMS, room_url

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


CONVERTED_DIRS: tuple[str, ...] = ("mav0/cam0/", "mav0/cam1/", "mav0/imu0/", "mav0/state_groundtruth_estimate0/")
"""What convert reads of a sequence's ASL zip; ``leica0``/``vicon0``, ``pointcloud0`` and ``body.yaml`` are not extracted."""


RESEARCH_COLLECTION: transports.RangeFetchConfig = replace(transports.HEDGED, range_bytes=256 * 1024 * 1024, hedge_delay_s=0.0, retry_backoff_s=(5.0, 15.0, 30.0))
"""The research collection caps each connection near 12 MB/s (8 ranged streams moved 60 MB/s) but answers 429 to every request
from a host that sent too many (16 streams of 32 MiB ranges did, 2026-12-08): 4 streams, 256 MiB ranges, no hedged requests,
and retries that wait out its window."""


def fetch_sequences(root: Path, sequences: tuple[str, ...] | None) -> None:
    """Fetch the room archives holding ``sequences`` (all 11 for None) and extract each one's ``CONVERTED_DIRS`` to ``root/<seq>``."""
    names: list[str] = list(EUROC_SEQUENCES) if sequences is None else list(sequences)
    unknown: list[str] = [name for name in names if name not in EUROC_SEQUENCES]
    if unknown:
        raise ValueError(f"euroc ships no sequence {', '.join(unknown)}; it has {', '.join(EUROC_SEQUENCES)}")
    rooms: list[str] = sorted({EUROC_SEQUENCES[name] for name in names})
    report: transports.FetchReport = transports.FetchReport()
    jobs: list[transports.FetchJob] = [
        transports.FetchJob(room_url(room), root / f"{room}.zip", ROOMS[room][1]) for room in rooms
    ]
    list(transports.iter_verified_many(jobs, workers=4, report=report, config=RESEARCH_COLLECTION))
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
        """All three sequences of ``vicon_room1``: ETH serves one archive per room, so they cost one download."""
        return EUROC_SMOKE_SEGMENTS


class EurocDataset(AslDataset):
    """EuRoC: the shared ASL converter, plus the listing of ETH's room archives."""

    final_per_raw: ClassVar[float] = EUROC_FINAL_PER_RAW

    def remote_sequences(self) -> list[RemoteSequence]:
        """Every sequence, grouped by room (machine hall, vicon room 1, vicon room 2: the scene and its ground-truth system).

        ETH serves one archive per room, so each sequence counts an equal share of its room's archive and lists no files of its own.
        """
        rooms: list[str] = list(EUROC_SEQUENCES.values())
        return [
            RemoteSequence(key=name, size_bytes=ROOMS[room][1].size_bytes // rooms.count(room), files=(), group=room)
            for name, room in EUROC_SEQUENCES.items()
        ]
