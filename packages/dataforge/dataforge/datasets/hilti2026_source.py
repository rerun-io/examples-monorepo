"""Hilti × Trimble SLAM Challenge 2026 raw readers: ROS 2 ``.db3`` (sqlite3 + CDR), Kalibr YAML, TUM GT, masks, and ``SEQUENCES.md``.

Zero ROS 2 dependencies: ``sqlite3`` reads the ``topics`` and ``messages`` tables directly and ``struct`` decodes the
little-endian CDR ``sensor_msgs/msg/CompressedImage`` and ``sensor_msgs/msg/Imu`` payloads. YAML files are validated
through pyserde after stripping OpenCV's leading ``%YAML:1.0`` directive (which PyYAML rejects).
"""

from __future__ import annotations

import re
import sqlite3
import struct
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from jaxtyping import Float64, Int64, UInt8
from numpy import ndarray
from PIL import Image
from scipy.spatial.transform import Rotation
from serde import SerdeError, coerce, field, serde
from serde.yaml import from_yaml
from simplecv.imu_calibration import ImuCalibration
from yaml import YAMLError

from dataforge.basalt import CalibratedCamera, Kb4Intrinsics, rig_pose, rotate_camera_cw
from dataforge.datasets.asl_tumvi_source import ImuNoise, row_major_4x4
from dataforge.euroc import sanitized
from dataforge.logging_toolkit import GtTrajectory, ImuChannel

CDR_LE_ENCAPSULATION: bytes = b"\x00\x01"
"""ROS 2 CDR little-endian encapsulation marker (first two bytes of the 4-byte encapsulation header)."""
IMU_FLOAT64_COUNT: int = 37
"""``sensor_msgs/msg/Imu`` payload floats after header: orientation(4) + cov(9) + gyro(3) + cov(9) + accel(3) + cov(9)."""
CAM0_TOPIC: str = "/cam0/image_raw/compressed"
"""Front fisheye camera ROS 2 topic."""
CAM1_TOPIC: str = "/cam1/image_raw/compressed"
"""Rear fisheye camera ROS 2 topic."""
IMU_TOPIC: str = "/imu/data_raw"
"""Integrated 1 kHz IMU ROS 2 topic."""
EUCM_BLOCK_RE: re.Pattern[str] = re.compile(r"#\s*cam(?P<cam>[01]):[\s\S]*?#\s*camera_model:\s*eucm[\s\S]*?#\s*intrinsics:\s*\[(?P<vals>[^\]]+)\]")
"""Matches the commented EUCM calibration blocks in ``kalibr_imucam_chain.yaml`` so upstream parameters survive in properties."""


def strip_opencv_yaml_header(text: str) -> str:
    """Drop a leading OpenCV ``%YAML:1.0`` directive line that PyYAML's strict YAML 1.1 scanner rejects."""
    lines: list[str] = text.splitlines()
    if lines and lines[0].lstrip().startswith("%YAML:"):
        return "\n".join(lines[1:])
    return text


def _parse_cdr_header(data: bytes | memoryview) -> tuple[int, str, int]:
    """Decode ROS 2 CDR encapsulation + ``std_msgs/Header`` → ``(timestamp_ns, frame_id, next_offset)``."""
    view: memoryview = memoryview(data)
    if len(view) < 16:
        raise ValueError(f"CDR message truncated: {len(view)} bytes")
    if bytes(view[:2]) != CDR_LE_ENCAPSULATION:
        raise ValueError(f"unsupported CDR encapsulation {bytes(view[:4])!r}; expected little-endian CDR")
    sec, nsec, str_len = struct.unpack_from("<iII", view, 4)
    end: int = 16 + str_len
    if end > len(view):
        raise ValueError(f"CDR header frame_id length {str_len} exceeds payload length {len(view)}")
    frame_id: str = bytes(view[16 : end - 1]).decode("utf-8") if str_len > 0 else ""
    return int(sec) * 1_000_000_000 + int(nsec), frame_id, end


def _align4(offset: int) -> int:
    return (offset + 3) & ~3


def _align8_payload(offset: int) -> int:
    # CDR aligns 8-byte scalars relative to the start of the payload (byte 4), not byte 0.
    return 4 + (((offset - 4) + 7) & ~7)


@dataclass(frozen=True, slots=True)
class CompressedImageMessage:
    """One decoded ``sensor_msgs/msg/CompressedImage``."""

    timestamp_ns: int
    """``header.stamp`` in nanoseconds."""
    frame_id: str
    """``header.frame_id``."""
    format: str
    """Codec tag reported by the message, e.g. ``jpeg``."""
    data: bytes
    """Encoded image payload bytes."""


@dataclass(frozen=True, slots=True)
class ImuMessage:
    """One decoded ``sensor_msgs/msg/Imu``."""

    timestamp_ns: int
    """``header.stamp`` in nanoseconds."""
    frame_id: str
    """``header.frame_id``."""
    gyro: tuple[float, float, float]
    """Angular velocity ``(x, y, z)`` in rad/s."""
    accel: tuple[float, float, float]
    """Linear acceleration ``(x, y, z)`` in m/s²."""


def parse_cdr_compressed_image(data: bytes | memoryview) -> CompressedImageMessage:
    """Decode one ROS 2 CDR ``sensor_msgs/msg/CompressedImage`` payload."""
    view: memoryview = memoryview(data)
    timestamp_ns, frame_id, offset = _parse_cdr_header(view)
    offset = _align4(offset)
    if offset + 4 > len(view):
        raise ValueError(f"CompressedImage truncated before format length at byte {offset}")
    fmt_len: int = int(struct.unpack_from("<I", view, offset)[0])
    offset += 4
    if offset + fmt_len > len(view):
        raise ValueError(f"CompressedImage format length {fmt_len} exceeds payload length {len(view)}")
    fmt: str = bytes(view[offset : offset + fmt_len - 1]).decode("utf-8") if fmt_len > 0 else ""
    offset = _align4(offset + fmt_len)
    if offset + 4 > len(view):
        raise ValueError(f"CompressedImage truncated before data length at byte {offset}")
    blob_len: int = int(struct.unpack_from("<I", view, offset)[0])
    offset += 4
    if offset + blob_len != len(view):
        raise ValueError(f"CompressedImage payload length mismatch: expected {offset + blob_len}, got {len(view)}")
    return CompressedImageMessage(timestamp_ns=timestamp_ns, frame_id=frame_id, format=fmt, data=bytes(view[offset : offset + blob_len]))


def parse_cdr_imu(data: bytes | memoryview) -> ImuMessage:
    """Decode one ROS 2 CDR ``sensor_msgs/msg/Imu`` payload."""
    view: memoryview = memoryview(data)
    timestamp_ns, frame_id, offset = _parse_cdr_header(view)
    offset = _align8_payload(offset)
    expected_end: int = offset + IMU_FLOAT64_COUNT * 8
    if len(view) != expected_end:
        raise ValueError(f"Imu payload length mismatch: expected {expected_end}, got {len(view)}")
    values: tuple[float, ...] = struct.unpack_from(f"<{IMU_FLOAT64_COUNT}d", view, offset)
    return ImuMessage(
        timestamp_ns=timestamp_ns,
        frame_id=frame_id,
        gyro=(values[13], values[14], values[15]),
        accel=(values[25], values[26], values[27]),
    )


def _topic_ids(connection: sqlite3.Connection, bag_path: Path) -> dict[str, int]:
    """Read ``topic_name -> topic_id`` from a ROS 2 sqlite3 bag, refusing non-CDR serialization."""
    rows: list[tuple[int, str, str]] = connection.execute("SELECT id, name, serialization_format FROM topics").fetchall()
    ids: dict[str, int] = {}
    for topic_id, name, serialization in rows:
        if name in (CAM0_TOPIC, CAM1_TOPIC, IMU_TOPIC) and serialization != "cdr":
            raise ValueError(f"{bag_path}: topic {name} uses serialization {serialization!r}, expected 'cdr'")
        ids[name] = topic_id
    return ids


@dataclass(frozen=True, slots=True)
class BagFrames:
    """Exact-stamp stereo pairs indexed by SQLite ``messages.id``, keeping image bytes out of RAM."""

    times_ns: Int64[ndarray, "n_pairs"]
    """Paired camera timestamps on the bag's raw camera clock, ascending."""
    row_ids: tuple[Int64[ndarray, "n_pairs"], Int64[ndarray, "n_pairs"]]
    """SQLite ``messages.id`` for ``cam0`` and ``cam1``, aligned with ``times_ns``."""
    unpaired: tuple[int, int]
    """Count of dropped frames present in only ``cam0`` or only ``cam1``."""


def pair_bag_frames(bag_path: Path) -> BagFrames:
    """Index ``cam0`` and ``cam1`` frames from ``bag_path`` and join them on exact ``header.stamp``.

    Raises:
        ValueError: Missing camera topics, non-JPEG frame, non-increasing timestamps, or no shared stamp.
    """
    with closing(sqlite3.connect(f"file:{bag_path}?mode=ro", uri=True)) as connection:
        topics: dict[str, int] = _topic_ids(connection, bag_path)
        by_camera: list[dict[int, int]] = []
        for cam_index, topic in enumerate((CAM0_TOPIC, CAM1_TOPIC)):
            if topic not in topics:
                raise ValueError(f"{bag_path}: missing topic {topic}")
            cursor: sqlite3.Cursor = connection.execute(
                "SELECT id, data FROM messages WHERE topic_id = ? ORDER BY id", (topics[topic],)
            )
            stamps: list[int] = []
            mapping: dict[int, int] = {}
            for row_id, blob in cursor:
                msg: CompressedImageMessage = parse_cdr_compressed_image(blob)
                if msg.format.lower() not in ("jpeg", "jpg", "rgb8; jpeg compressed bgr8", "bgr8; jpeg compressed bgr8"):
                    raise ValueError(f"{bag_path}: {topic} row {row_id} has unsupported format {msg.format!r}, expected jpeg")
                stamps.append(msg.timestamp_ns)
                mapping[msg.timestamp_ns] = int(row_id)
            stamp_arr: Int64[ndarray, "n_rows"] = np.array(stamps, dtype=np.int64)
            if stamp_arr.size > 1 and not bool(np.all(np.diff(stamp_arr) > 0)):
                raise ValueError(f"{bag_path}: cam{cam_index} timestamps are not strictly increasing")
            by_camera.append(mapping)
    shared: list[int] = sorted(by_camera[0].keys() & by_camera[1].keys())
    if not shared:
        raise ValueError(f"{bag_path}: cam0 and cam1 share no timestamp")
    return BagFrames(
        times_ns=np.array(shared, dtype=np.int64),
        row_ids=(
            np.array([by_camera[0][stamp] for stamp in shared], dtype=np.int64),
            np.array([by_camera[1][stamp] for stamp in shared], dtype=np.int64),
        ),
        unpaired=(len(by_camera[0]) - len(shared), len(by_camera[1]) - len(shared)),
    )


def iter_bag_jpegs(bag_path: Path, row_ids: Int64[ndarray, "n_pairs"]) -> Iterator[bytes]:
    """Stream raw JPEG bytes for ``row_ids`` in order directly out of ``bag_path``."""
    with closing(sqlite3.connect(f"file:{bag_path}?mode=ro", uri=True)) as connection:
        for row_id in row_ids.tolist():
            row: tuple[bytes] | None = connection.execute("SELECT data FROM messages WHERE id = ?", (row_id,)).fetchone()
            if row is None:
                raise ValueError(f"{bag_path}: message id {row_id} disappeared while streaming frames")
            yield parse_cdr_compressed_image(row[0]).data


def read_bag_imu(bag_path: Path, *, offset_ns: int = 0) -> tuple[ImuChannel, ImuChannel]:
    """Read ``/imu/data_raw`` from ``bag_path`` and map timestamps onto the camera clock (``t_raw - offset_ns``).

    Args:
        bag_path: Path to ``rosbag.db3``.
        offset_ns: Mean Kalibr ``timeshift_cam_imu`` in nanoseconds (``t_imu = t_cam + offset``).

    Returns:
        ``(gyro, accel)`` channels on the shifted ``video_time`` clock.
    """
    with closing(sqlite3.connect(f"file:{bag_path}?mode=ro", uri=True)) as connection:
        topics: dict[str, int] = _topic_ids(connection, bag_path)
        if IMU_TOPIC not in topics:
            raise ValueError(f"{bag_path}: missing topic {IMU_TOPIC}")
        rows: list[tuple[bytes]] = connection.execute(
            "SELECT data FROM messages WHERE topic_id = ? ORDER BY id", (topics[IMU_TOPIC],)
        ).fetchall()
    if not rows:
        raise ValueError(f"{bag_path}: {IMU_TOPIC} has no samples")
    count: int = len(rows)
    times_ns: Int64[ndarray, "n_samples"] = np.empty(count, dtype=np.int64)
    gyro_xyz: Float64[ndarray, "n_samples 3"] = np.empty((count, 3), dtype=np.float64)
    accel_xyz: Float64[ndarray, "n_samples 3"] = np.empty((count, 3), dtype=np.float64)
    for idx, (blob,) in enumerate(rows):
        sample: ImuMessage = parse_cdr_imu(blob)
        times_ns[idx] = sample.timestamp_ns - offset_ns
        gyro_xyz[idx] = sample.gyro
        accel_xyz[idx] = sample.accel
    if count > 1 and not bool(np.all(np.diff(times_ns) > 0)):
        raise ValueError(f"{bag_path}: {IMU_TOPIC} timestamps are not strictly increasing")
    return ImuChannel(times_ns=times_ns, values_xyz=gyro_xyz), ImuChannel(times_ns=times_ns, values_xyz=accel_xyz)


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class KalibrHiltiCamera:
    """One camera block of Hilti 2026's ``kalibr_imucam_chain.yaml``."""

    cam_T_imu: Float64[ndarray, "4 4"] = field(rename="T_cam_imu", deserializer=row_major_4x4)
    """4x4 camera-from-IMU transform (``T_cam_imu``)."""
    camera_model: Literal["pinhole"]
    """Projection model; KB4 ships as ``pinhole`` + ``equidistant``."""
    distortion_model: Literal["equidistant"]
    """Kannala-Brandt equidistant radial distortion."""
    distortion_coeffs: tuple[float, float, float, float]
    """``(k1, k2, k3, k4)``."""
    intrinsics: tuple[float, float, float, float]
    """``(fx, fy, cx, cy)`` in pixels."""
    resolution: tuple[int, int]
    """``(width, height)`` in pixels."""
    timeshift_cam_imu: float
    """Seconds: ``t_imu = t_cam + timeshift_cam_imu``."""


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class _RawCamchain:
    """Top-level ``kalibr_imucam_chain.yaml`` record."""

    cam0: KalibrHiltiCamera
    """Front lens."""
    cam1: KalibrHiltiCamera
    """Rear lens."""


@dataclass(frozen=True, slots=True)
class HiltiCamchain:
    """Parsed dual-fisheye Kalibr camchain with timeshifts and preserved EUCM intrinsics."""

    cam0: KalibrHiltiCamera
    """Front lens (raw orientation as calibrated)."""
    cam1: KalibrHiltiCamera
    """Rear lens (raw orientation as calibrated)."""
    eucm_cam0: tuple[float, ...]
    """Commented upstream EUCM parameters ``[alpha, beta, fx, fy, cx, cy]`` for cam0, if present."""
    eucm_cam1: tuple[float, ...]
    """Commented upstream EUCM parameters ``[alpha, beta, fx, fy, cx, cy]`` for cam1, if present."""

    @property
    def timeshifts_ns(self) -> tuple[int, int]:
        """Per-camera ``timeshift_cam_imu`` in nanoseconds."""
        return round(self.cam0.timeshift_cam_imu * 1e9), round(self.cam1.timeshift_cam_imu * 1e9)

    @property
    def mean_timeshift_ns(self) -> int:
        """Mean ``timeshift_cam_imu`` in nanoseconds subtracted from raw IMU stamps."""
        return round(0.5 * (self.cam0.timeshift_cam_imu + self.cam1.timeshift_cam_imu) * 1e9)

    @property
    def timeshift_spread_ns(self) -> int:
        """Absolute spread between cam0 and cam1 time shifts, in nanoseconds."""
        shifts: tuple[int, int] = self.timeshifts_ns
        return abs(shifts[0] - shifts[1])

    def calibrated_cameras(self, *, rotate_cw_quarter_turns: int = 0) -> tuple[CalibratedCamera, CalibratedCamera]:
        """Both cameras as validated ``CalibratedCamera`` records, rotated clockwise by ``rotate_cw_quarter_turns``."""
        out: list[CalibratedCamera] = []
        for idx, cam in enumerate((self.cam0, self.cam1)):
            fx, fy, cx, cy = cam.intrinsics
            k1, k2, k3, k4 = cam.distortion_coeffs
            record: CalibratedCamera = CalibratedCamera(
                index=idx,
                rig_pose=rig_pose(np.linalg.inv(cam.cam_T_imu)),
                resolution=cam.resolution,
                model=Kb4Intrinsics(fx=fx, fy=fy, cx=cx, cy=cy, k1=k1, k2=k2, k3=k3, k4=k4),
            )
            if rotate_cw_quarter_turns:
                record = rotate_camera_cw(record, rotate_cw_quarter_turns)
            out.append(record)
        return out[0], out[1]


def read_camchain(path: Path) -> HiltiCamchain:
    """Read Hilti 2026's ``kalibr_imucam_chain.yaml`` (KB4 active block + commented EUCM params)."""
    text: str = path.read_text()
    try:
        raw: _RawCamchain = from_yaml(_RawCamchain, strip_opencv_yaml_header(text))
    except (SerdeError, YAMLError) as error:
        raise ValueError(f"{path}: invalid Hilti 2026 camchain: {error}") from error
    eucm: dict[int, tuple[float, ...]] = {}
    for match in EUCM_BLOCK_RE.finditer(text):
        eucm[int(match.group("cam"))] = tuple(float(tok.strip()) for tok in match.group("vals").split(",") if tok.strip())
    return HiltiCamchain(cam0=raw.cam0, cam1=raw.cam1, eucm_cam0=eucm.get(0, ()), eucm_cam1=eucm.get(1, ()))


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class _RawImuChain:
    """Top-level ``kalibr_imu_chain.yaml`` wrapper holding ``imu0``."""

    imu0: ImuNoise
    """Continuous-time Kalibr Allan-variance noise model and update rate."""


def read_imu_chain(path: Path, *, source: str = "Hilti 2026 camera_calibration/kalibr_imu_chain.yaml (3h Allan variance)") -> ImuCalibration:
    """Read Hilti 2026's ``kalibr_imu_chain.yaml`` into ``ImuCalibration``."""
    try:
        noise: ImuNoise = from_yaml(_RawImuChain, strip_opencv_yaml_header(path.read_text())).imu0
    except (SerdeError, YAMLError) as error:
        raise ValueError(f"{path}: invalid Hilti 2026 imu chain: {error}") from error
    return ImuCalibration(
        gyro_noise_density=noise.gyroscope_noise_density,
        accel_noise_density=noise.accelerometer_noise_density,
        gyro_bias_random_walk=noise.gyroscope_random_walk,
        accel_bias_random_walk=noise.accelerometer_random_walk,
        rate_hz=noise.update_rate,
        source=source,
    )


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class RollingShutterConfig:
    """Hilti 2026's ``rs_config.yaml`` rolling-shutter readout description."""

    readout_order: Literal["top_to_bottom", "bottom_to_top"]
    """Scanline readout direction in the native raw image."""
    frame_readout_time: float
    """Full-frame readout duration in milliseconds."""

    def readout_s_for_rotation(self, rotate_cw_quarter_turns: int) -> float:
        """Signed readout duration in seconds for images rotated clockwise by ``rotate_cw_quarter_turns`` (0 or 2).

        A 180-degree rotation flips sensor rows top-to-bottom, negating the row-time slope relative to image ``v``.
        """
        if rotate_cw_quarter_turns not in (0, 2):
            raise ValueError(f"rolling-shutter row readout requires 0 or 2 quarter turns, got {rotate_cw_quarter_turns}")
        base_s: float = self.frame_readout_time * 1e-3
        signed_s: float = base_s if self.readout_order == "top_to_bottom" else -base_s
        return -signed_s if rotate_cw_quarter_turns == 2 else signed_s


def read_rolling_shutter(path: Path) -> RollingShutterConfig:
    """Read ``rs_config.yaml``."""
    try:
        return from_yaml(RollingShutterConfig, strip_opencv_yaml_header(path.read_text()))
    except (SerdeError, YAMLError) as error:
        raise ValueError(f"{path}: invalid rolling shutter config: {error}") from error


def _parse_seconds_to_ns(token: str) -> int:
    """Parse a decimal timestamp in seconds (e.g. ``10003.370069000``) to exact integer nanoseconds."""
    if "." not in token:
        return int(token) * 1_000_000_000
    whole, frac = token.split(".", 1)
    padded: str = (frac + "000000000")[:9]
    sign: int = -1 if whole.startswith("-") else 1
    return sign * (abs(int(whole)) * 1_000_000_000 + int(padded))


def read_tum_gt(path: Path, *, cam0_T_imu: Float64[ndarray, "4 4"]) -> GtTrajectory:
    """Read a Hilti 2026 TUM ground-truth file (``cam0 -> map``) and rebase it to the IMU rig frame.

    ``world_T_rig = world_T_cam0 @ cam0_T_imu``, where ``cam0_T_imu`` is Kalibr's unrotated ``T_cam_imu`` for ``cam0``.
    """
    times: list[int] = []
    values: list[list[float]] = []
    for line_no, raw_line in enumerate(path.read_text().splitlines(), start=1):
        line: str = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts: list[str] = line.split()
        if len(parts) != 8:
            raise ValueError(f"{path}:{line_no}: expected 8 TUM columns, got {len(parts)}")
        times.append(_parse_seconds_to_ns(parts[0]))
        values.append([float(tok) for tok in parts[1:]])
    if not times:
        raise ValueError(f"{path}: ground-truth file has no pose rows")
    times_ns: Int64[ndarray, "n_poses"] = np.array(times, dtype=np.int64)
    if times_ns.size > 1 and not bool(np.all(np.diff(times_ns) > 0)):
        raise ValueError(f"{path}: ground-truth timestamps are not strictly increasing")
    table: Float64[ndarray, "n_poses 7"] = np.array(values, dtype=np.float64)
    checked: GtTrajectory = sanitized(times_ns, table[:, 0:3], table[:, 3:7])
    world_R_cam0: Float64[ndarray, "n_poses 3 3"] = Rotation.from_quat(checked.quaternions_xyzw).as_matrix()
    cam0_R_imu: Float64[ndarray, "3 3"] = cam0_T_imu[:3, :3]
    cam0_t_imu: Float64[ndarray, "3"] = cam0_T_imu[:3, 3]
    world_R_rig: Float64[ndarray, "n_poses 3 3"] = world_R_cam0 @ cam0_R_imu
    world_t_rig: Float64[ndarray, "n_poses 3"] = checked.translations_xyz + world_R_cam0 @ cam0_t_imu
    world_q_rig: Float64[ndarray, "n_poses 4"] = np.asarray(Rotation.from_matrix(world_R_rig).as_quat(), dtype=np.float64).reshape(-1, 4)
    return GtTrajectory(
        times_ns=times_ns,
        translations_xyz=np.ascontiguousarray(world_t_rig),
        quaternions_xyzw=np.ascontiguousarray(world_q_rig),
        num_sanitized=checked.num_sanitized,
    )


@dataclass(frozen=True, slots=True)
class SequenceConditions:
    """Per-sequence difficulty flags published in ``SEQUENCES.md``."""

    dynamic_init: bool
    """Recording begins while moving."""
    low_light: bool
    """Low-light or near-dark illumination."""
    clutter: bool
    """Cluttered scene with occlusions."""
    aggressive_motion: bool
    """Aggressive 6-DoF handheld motion."""
    poor_texture: bool
    """Low-texture concrete or blank surfaces."""


def read_sequence_conditions(path: Path) -> dict[str, SequenceConditions]:
    """Parse ``SEQUENCES.md`` into ``sequence_name -> SequenceConditions``."""
    conditions: dict[str, SequenceConditions] = {}
    for raw_line in path.read_text().splitlines():
        line: str = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells: list[str] = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 6 or cells[0].lower() == "sequence" or set(cells[0]) <= {"-", " "}:
            continue
        seq_name: str = cells[0].replace(r"\_", "_")
        flags: list[bool] = []
        for cell in cells[1:]:
            if cell == "✓":
                flags.append(True)
            elif cell == "✗":
                flags.append(False)
            else:
                raise ValueError(f"{path}: unexpected condition cell {cell!r} for {seq_name}")
        conditions[seq_name] = SequenceConditions(
            dynamic_init=flags[0],
            low_light=flags[1],
            clutter=flags[2],
            aggressive_motion=flags[3],
            poor_texture=flags[4],
        )
    if not conditions:
        raise ValueError(f"{path}: no sequence condition rows parsed")
    return conditions


def read_static_mask(path: Path, *, expected_wh: tuple[int, int], rotate_cw_quarter_turns: int = 0) -> UInt8[ndarray, "h w"]:
    """Read a binary OpenVINS lens mask (0=valid, 255=masked) into class IDs (0=valid, 1=masked), rotated upright."""
    with Image.open(path) as img:
        raw: UInt8[ndarray, "h w"] = np.asarray(img.convert("L"), dtype=np.uint8)
    expected_hw: tuple[int, int] = (expected_wh[1], expected_wh[0])
    if raw.shape != expected_hw:
        raise ValueError(f"{path}: expected mask shape {expected_hw}, got {raw.shape}")
    mask: UInt8[ndarray, "h w"] = (raw > 127).astype(np.uint8)
    if rotate_cw_quarter_turns:
        mask = np.ascontiguousarray(np.rot90(mask, k=-rotate_cw_quarter_turns))
    return mask
