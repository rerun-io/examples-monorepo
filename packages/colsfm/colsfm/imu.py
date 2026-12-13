"""Sample one catalog IMU on its gyro clock and integrate registered rig intervals."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise
from typing import Final

import numpy as np
import pyarrow as pa
import pycolmap
import pycolmap.inertial as inertial
from jaxtyping import Float64, Int64
from numpy import ndarray
from simplecv.imu_calibration import Gravity, ImuCalibration, ImuTimeShift
from simplecv.rrd_query_utils import first_valid_value

IMU: Final[str] = "/world/rig_00/imu_00"
"""Canonical exoego:v2 entity path for the primary rig IMU."""

INTEGRATION_NOISE_DENSITY: Final[float] = 0.001
"""Continuous-time integration noise density passed to COLMAP's RK4 IMU preintegrator (m/s^2 / sqrt(Hz))."""

MAX_CONDITION_NUMBER: Final[float] = 1e10
"""Maximum covariance condition number tolerated by COLMAP's IMU preintegrator before dropping an edge."""

MAX_IMU_GAP_S: Final[float] = 5.0
"""Longest keyframe-to-keyframe interval (seconds) bridged by a single preintegrated IMU edge."""


@dataclass(frozen=True, slots=True)
class ImuNoiseModel:
    """Isotropic continuous-time gyroscope and accelerometer noise parameters."""

    gyro_noise_density: float
    """Gyroscope white-noise density, rad/s/sqrt(Hz)."""
    accel_noise_density: float
    """Accelerometer white-noise density, m/s^2/sqrt(Hz)."""
    gyro_bias_random_walk: float
    """Gyroscope bias random walk, rad/s^2/sqrt(Hz)."""
    accel_bias_random_walk: float
    """Accelerometer bias random walk, m/s^3/sqrt(Hz)."""


DEFAULT_NOISE: Final[ImuNoiseModel] = ImuNoiseModel(
    gyro_noise_density=0.00073,
    accel_noise_density=0.01884,
    gyro_bias_random_walk=0.00039,
    accel_bias_random_walk=0.01259,
)
"""Fallback continuous-time noise model (measured consumer-MEMS defaults) used only under `--options.imu on` when `ImuCalibration` is absent."""


@dataclass(frozen=True, slots=True)
class ImuTrack:
    """Paired, finite body-frame gyroscope and accelerometer samples with calibration and mount."""

    t_ns: Int64[ndarray, " n"]
    """Strictly increasing sample timestamps on the recording timeline, nanoseconds."""
    gyro: Float64[ndarray, "n 3"]
    """Body-frame angular rate samples at `t_ns`, rad/s."""
    accel: Float64[ndarray, "n 3"]
    """Body-frame specific force samples interpolated to `t_ns`, m/s^2."""
    noise: ImuNoiseModel = DEFAULT_NOISE
    """Continuous-time sensor noise model for preintegration."""
    gravity: float = 9.81
    """World gravity magnitude, m/s^2."""
    rig_T_imu: pycolmap.Rigid3d = field(default_factory=pycolmap.Rigid3d)
    """Rigid transform from IMU frame to rig frame."""
    description: str = ""
    """Short human-readable provenance summary printed when IMU is enabled."""

    def __post_init__(self) -> None:
        if len(self.gyro) != len(self.t_ns) or len(self.accel) != len(self.t_ns) or np.any(np.diff(self.t_ns) <= 0):
            raise ValueError("IMU timestamps must increase and match both streams")
        if not np.isfinite(self.gyro).all() or not np.isfinite(self.accel).all():
            raise ValueError("Nonfinite IMU sample")


@dataclass(frozen=True, slots=True)
class ImuUnavailable:
    """Why a segment's IMU could not be enabled."""

    reason: str
    """Human-readable explanation logged under `auto` or raised under `on`."""


@dataclass(frozen=True, slots=True)
class StaticImuMetadata:
    """Validated static IMU calibration, mount, time-shift provenance, and gravity from a static table."""

    rig_T_imu: pycolmap.Rigid3d
    """Rigid transform from IMU frame to rig frame."""
    noise: ImuNoiseModel
    """Continuous-time sensor noise model."""
    noise_source: str
    """Where `noise` came from (`ImuCalibration` or `default noise model`)."""
    applied_ns: int | None
    """Already-applied conversion time shift in nanoseconds, or None when unstated under `--options.imu on`."""
    gravity: float
    """World gravity magnitude, m/s^2."""


def paired_samples(
    samples: pa.Table, timeline: str = "video_time"
) -> tuple[Int64[ndarray, " n"], Float64[ndarray, "n 3"], Float64[ndarray, "n 3"]] | None:
    """Extract finite gyro and accel streams from an Arrow sample table and interpolate accel onto the gyro clock."""
    streams: list[tuple[Int64[ndarray, " n"], Float64[ndarray, "n 3"]]] = []
    for name in ("gyro", "accel"):
        key: str = f"{IMU}/{name}:Scalars:scalars"
        if key not in samples.column_names or timeline not in samples.column_names:
            return None
        rows: pa.Table = samples.filter(samples[key].is_valid())
        rows = rows.filter(rows[timeline].is_valid())
        values: Float64[ndarray, "n 3"] = np.asarray(rows[key].combine_chunks().flatten(), dtype=np.float64).reshape(-1, 3)
        finite = np.isfinite(values).all(axis=1)
        times, order = np.unique(np.asarray(rows[timeline].combine_chunks().cast(pa.int64()))[finite], return_index=True)
        if len(times) < 2:
            return None
        streams.append((times, values[finite][order]))
    (ts, gyro), (ta, accel) = streams
    # Interpolation must not turn an accelerometer outage into valid gyro coverage.
    right = np.clip(ta.searchsorted(ts), 1, len(ta) - 1)
    covered = (ta[right] - ta[right - 1] <= 3 * np.median(np.diff(ta))) | (ts == ta[right])
    valid = (ts >= ta[0]) & (ts <= ta[-1]) & covered
    ts, gyro = ts[valid], gyro[valid]
    if len(ts) < 2:
        return None
    interpolated: Float64[ndarray, "n 3"] = np.column_stack([np.interp(ts, ta, axis) for axis in accel.T])
    return ts, gyro, interpolated


def rig_T_imu(statics: pa.Table) -> pycolmap.Rigid3d | None:
    """Read the static `Transform3D` on `IMU` as `rig_T_imu`, or None when absent."""
    rot: Float64[ndarray, "3 3"] = np.eye(3)
    trans: Float64[ndarray, "3"] = np.zeros(3)
    has_transform: bool = False
    for component in ("translation", "mat3x3", "quaternion"):
        column: str = f"{IMU}:Transform3D:{component}"
        if column not in statics.column_names:
            continue
        raw = first_valid_value(statics[column], allow_none=True, component_name=column)
        if raw is None or (isinstance(raw, list) and len(raw) == 0):
            continue
        has_transform = True
        value: Float64[ndarray, "..."] = np.asarray(raw, dtype=np.float64)
        if component == "translation":
            trans = value
        elif component == "mat3x3":
            rot = value.reshape(3, 3).T
        else:
            rot = pycolmap.Rotation3d(value).matrix()
    if not has_transform:
        return None
    return pycolmap.Rigid3d(np.column_stack((rot, trans)))


def noise_model(statics: pa.Table, *, require_full_metadata: bool = True) -> tuple[ImuNoiseModel, str] | ImuUnavailable:
    """Read `ImuCalibration` from `statics`, falling back to `DEFAULT_NOISE` only when full metadata is not required."""
    calib: ImuCalibration = ImuCalibration.from_catalog(statics, IMU)
    if (
        calib.gyro_noise_density is not None
        and calib.accel_noise_density is not None
        and calib.gyro_bias_random_walk is not None
        and calib.accel_bias_random_walk is not None
    ):
        return (
            ImuNoiseModel(
                gyro_noise_density=calib.gyro_noise_density,
                accel_noise_density=calib.accel_noise_density,
                gyro_bias_random_walk=calib.gyro_bias_random_walk,
                accel_bias_random_walk=calib.accel_bias_random_walk,
            ),
            "ImuCalibration",
        )
    if require_full_metadata:
        return ImuUnavailable("no noise model (ImuCalibration)")
    return DEFAULT_NOISE, "default noise model"


def applied_shift(statics: pa.Table) -> int | None:
    """Read the conversion-applied IMU time shift from `ImuTimeShift`, or the legacy untyped column on older bases."""
    typed_shift: str = f"{IMU}:{ImuTimeShift.ARCHETYPE}:{ImuTimeShift.PRIMARY}"
    legacy_shift: str = f"{IMU}:{ImuTimeShift.UNTYPED_COLUMNS[0]}"
    has_typed: bool = typed_shift in statics.column_names and first_valid_value(statics[typed_shift], allow_none=True) is not None
    if not has_typed and legacy_shift in statics.column_names:
        raw = first_valid_value(statics[legacy_shift], allow_none=True, component_name=legacy_shift)
        if isinstance(raw, list):
            return int(raw[0]) if raw else None
        return int(raw) if raw is not None else None
    return ImuTimeShift.from_catalog(statics, IMU).applied_ns


def static_imu_metadata(statics: pa.Table, *, require_full_metadata: bool = True) -> StaticImuMetadata | ImuUnavailable:
    """Validate static IMU mount, noise model, time shift, and gravity before fetching high-rate sample streams."""
    mount: pycolmap.Rigid3d | None = rig_T_imu(statics)
    if mount is None:
        return ImuUnavailable("no rig_T_imu")
    noise_result: tuple[ImuNoiseModel, str] | ImuUnavailable = noise_model(statics, require_full_metadata=require_full_metadata)
    if isinstance(noise_result, ImuUnavailable):
        return noise_result
    noise, noise_source = noise_result
    shift_ns: int | None = applied_shift(statics)
    if require_full_metadata and shift_ns is None:
        return ImuUnavailable("no time shift (ImuTimeShift)")
    gravity: float = Gravity.from_catalog(statics, "/world").magnitude_ms2 or 9.81
    return StaticImuMetadata(rig_T_imu=mount, noise=noise, noise_source=noise_source, applied_ns=shift_ns, gravity=gravity)


def imu_from_tables(
    samples: pa.Table,
    statics: pa.Table,
    timeline: str = "video_time",
    *,
    require_full_metadata: bool = True,
) -> ImuTrack | ImuUnavailable:
    """Assemble an `ImuTrack` purely from catalog sample and static Arrow tables."""
    meta: StaticImuMetadata | ImuUnavailable = static_imu_metadata(statics, require_full_metadata=require_full_metadata)
    if isinstance(meta, ImuUnavailable):
        return meta
    paired: tuple[Int64[ndarray, " n"], Float64[ndarray, "n 3"], Float64[ndarray, "n 3"]] | None = paired_samples(samples, timeline)
    if paired is None:
        return ImuUnavailable("no IMU samples")
    t_ns, gyro, accel = paired
    description: str = f"{len(t_ns)} samples, rig_T_imu, {meta.noise_source}, applied_ns={meta.applied_ns}"
    return ImuTrack(
        t_ns=t_ns,
        gyro=gyro,
        accel=accel,
        noise=meta.noise,
        gravity=meta.gravity,
        rig_T_imu=meta.rig_T_imu,
        description=description,
    )


@dataclass(frozen=True, slots=True)
class ImuEdge:
    """One preintegrated IMU factor connecting two consecutive registered rig frames."""

    start: int
    """Starting rig frame id."""
    end: int
    """Ending rig frame id."""
    integrator: inertial.ImuPreintegrator
    """Live COLMAP preintegrator retaining raw measurements for reintegration."""
    data: inertial.PreintegratedImuData
    """Extracted preintegrated delta, Jacobian, and covariance fed to Ceres."""


def preintegrate_rig_frames(track: ImuTrack, frame_ns: dict[int, int]) -> list[ImuEdge]:
    """Integrate in time order. Each edge owns both the measurements and the live factor data."""
    times: Int64[ndarray, " n"] = track.t_ns
    if len(times) < 2:
        return []
    period: float = float(np.median(np.diff(times)))
    intervals: list[tuple[int, int, int, int, int, int]] = []
    for (i, start), (j, end) in pairwise(sorted(frame_ns.items(), key=lambda item: item[1])):
        if start < times[0] or end > times[-1] or not 0 < end - start <= MAX_IMU_GAP_S * 1e9:
            continue
        left: int = int(times.searchsorted(start, side="right")) - 1
        right: int = int(times.searchsorted(end))
        if np.any(np.diff(times[left : right + 1]) > 3 * period):
            continue
        intervals.append((i, start, j, end, left, right))
    if not intervals:
        return []

    min_left: int = min(item[4] for item in intervals)
    max_right: int = max(item[5] for item in intervals)
    calib = pycolmap.ImuCalibration(
        gyro_noise_density=track.noise.gyro_noise_density,
        accel_noise_density=track.noise.accel_noise_density,
        bias_accel_random_walk_sigma=track.noise.accel_bias_random_walk,
        bias_gyro_random_walk_sigma=track.noise.gyro_bias_random_walk,
        gravity_magnitude=track.gravity,
        imu_rate=1e9 / period,
    )
    settings = inertial.ImuPreintegrationOptions(
        method=inertial.ImuIntegrationMethod.RK4,
        integration_noise_density=INTEGRATION_NOISE_DENSITY,
        max_condition_number=MAX_CONDITION_NUMBER,
    )
    measurements = pycolmap.ImuMeasurements()
    measurements.insert_sorted(
        [
            pycolmap.ImuMeasurement(int(t), g, a)
            for t, g, a in zip(
                times[min_left : max_right + 1],
                track.gyro[min_left : max_right + 1],
                track.accel[min_left : max_right + 1],
                strict=True,
            )
        ]
    )
    edges: list[ImuEdge] = []
    for i, start, j, end, _, _ in intervals:
        integrator = inertial.ImuPreintegrator(settings, calib, start, end)
        integrator.integrate(measurements.extract_measurements_in_range(start, end))
        edges.append(ImuEdge(i, j, integrator, integrator.extract()))
    return edges
