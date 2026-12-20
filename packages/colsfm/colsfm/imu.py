"""Read one catalog IMU, sample it on its gyro clock, and integrate registered rig intervals."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Final

import numpy as np
import pyarrow as pa
import pycolmap
import pycolmap.inertial as inertial
from jaxtyping import Float64, Int64
from numpy import ndarray
from rerun.catalog import DatasetEntry, DatasetSelection
from simplecv.imu_calibration import Gravity, ImuCalibration, ImuTimeShift
from simplecv.rrd_query_utils import first_valid_value

from colsfm.catalog import DEFAULT_TIMELINE, _static_values

IMU: Final[str] = "/world/rig_00/imu_00"
"""Canonical exoego:v2 entity path for the primary rig IMU."""

INTEGRATION_NOISE_DENSITY: Final[float] = 0.001
"""Continuous-time integration noise density passed to COLMAP's RK4 IMU preintegrator (m/s^2 / sqrt(Hz))."""

MAX_CONDITION_NUMBER: Final[float] = 1e12
"""Maximum covariance condition number tolerated by COLMAP's IMU preintegrator before dropping an edge."""

MAX_IMU_GAP_S: Final[float] = 5.0
"""Longest keyframe-to-keyframe interval (seconds) bridged by a single preintegrated IMU edge."""

DEFAULT_NOISE: Final[ImuCalibration] = ImuCalibration(
    gyro_noise_density=0.00073, accel_noise_density=0.01884, gyro_bias_random_walk=0.00039, accel_bias_random_walk=0.01259
)
"""Consumer-MEMS noise model, used only under `--options.imu on` when the segment has no `ImuCalibration`."""


@dataclass(frozen=True, slots=True)
class ImuTrack:
    """Paired, finite body-frame gyroscope and accelerometer samples with calibration and mount."""

    t_ns: Int64[ndarray, " n"]
    """Strictly increasing sample timestamps on the recording timeline, nanoseconds."""
    gyro: Float64[ndarray, "n 3"]
    """Body-frame angular rate samples at `t_ns`, rad/s."""
    accel: Float64[ndarray, "n 3"]
    """Body-frame specific force samples interpolated to `t_ns`, m/s^2."""
    noise: ImuCalibration = DEFAULT_NOISE
    """Continuous-time sensor noise model for preintegration (all four densities set)."""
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
    translation, matrix, quaternion = (_static_values(statics, f"{IMU}:Transform3D:{name}") for name in ("translation", "mat3x3", "quaternion"))
    if not (translation or matrix or quaternion):
        return None
    rotation: Float64[ndarray, "3 3"] = np.eye(3)
    if quaternion:
        rotation = pycolmap.Rotation3d(np.asarray(quaternion, dtype=np.float64)).matrix()
    elif matrix:
        rotation = np.asarray(matrix, dtype=np.float64).reshape(3, 3).T  # Rerun stores Mat3x3 column-major
    return pycolmap.Rigid3d(np.column_stack((rotation, np.asarray(translation or np.zeros(3), dtype=np.float64))))


def applied_shift(statics: pa.Table) -> int | None:
    """Read the conversion-applied IMU time shift from `ImuTimeShift`, or the legacy untyped column on older bases."""
    typed: str = f"{IMU}:{ImuTimeShift.ARCHETYPE}:{ImuTimeShift.PRIMARY}"
    legacy: str = f"{IMU}:{ImuTimeShift.UNTYPED_COLUMNS[0]}"
    has_typed: bool = typed in statics.column_names and first_valid_value(statics[typed], allow_none=True) is not None
    if legacy in statics.column_names and not has_typed:
        raw: object = first_valid_value(statics[legacy], allow_none=True, component_name=legacy)
        values: list[int] = [] if raw is None else np.asarray(raw, dtype=np.int64).reshape(-1).tolist()
        return values[0] if values else None
    return ImuTimeShift.from_catalog(statics, IMU).applied_ns


def imu_track(
    statics: pa.Table, read_samples: Callable[[], pa.Table], timeline: str = DEFAULT_TIMELINE, *, require_full_metadata: bool = True
) -> ImuTrack | str:
    """Validate the static IMU metadata, then read the samples; return the track or why the IMU is unusable.

    `require_full_metadata` (`--options.imu auto`) also needs `ImuCalibration` and `ImuTimeShift`; without it
    (`on`) `DEFAULT_NOISE` stands in. The high-rate streams are read only once the static table passes.
    """
    mount: pycolmap.Rigid3d | None = rig_T_imu(statics)
    if mount is None:
        return "no rig_T_imu"
    noise: ImuCalibration = ImuCalibration.from_catalog(statics, IMU)
    source: str = "ImuCalibration"
    if None in (noise.gyro_noise_density, noise.accel_noise_density, noise.gyro_bias_random_walk, noise.accel_bias_random_walk):
        if require_full_metadata:
            return "no noise model (ImuCalibration)"
        noise, source = DEFAULT_NOISE, "default noise model"
    shift_ns: int | None = applied_shift(statics)
    if require_full_metadata and shift_ns is None:
        return "no time shift (ImuTimeShift)"
    gravity: float = Gravity.from_catalog(statics, "/world").magnitude_ms2 or 9.81
    paired: tuple[Int64[ndarray, " n"], Float64[ndarray, "n 3"], Float64[ndarray, "n 3"]] | None = paired_samples(read_samples(), timeline)
    if paired is None:
        return "no IMU samples"
    t_ns, gyro, accel = paired
    description: str = f"{len(t_ns)} samples, rig_T_imu, {source}, applied_ns={shift_ns}"
    return ImuTrack(t_ns, gyro, accel, noise, gravity, mount, description)


def read_catalog_imu(
    dataset: DatasetEntry, segment: str, timeline: str = DEFAULT_TIMELINE, *, require_full_metadata: bool = True
) -> ImuTrack | str:
    """`imu_track` on one catalog segment."""
    view: DatasetSelection = dataset.filter_segments(segment)
    statics: pa.Table = view.filter_contents([IMU, "/world"]).reader(index=None).to_arrow_table()
    return imu_track(
        statics,
        lambda: view.filter_contents([f"{IMU}/gyro", f"{IMU}/accel"]).reader(index=timeline).to_arrow_table(),
        timeline,
        require_full_metadata=require_full_metadata,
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


def has_usable_sqrt_info(data: inertial.PreintegratedImuData) -> bool:
    """Whether `data.sqrt_info` is finite and above Eigen's `isZero()` dummy precision."""
    mat: Float64[ndarray, "15 15"] = np.asarray(data.sqrt_info, dtype=np.float64)
    return bool(np.all(np.isfinite(mat)) and float(np.max(np.abs(mat))) > 1e-6)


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
        data: inertial.PreintegratedImuData = integrator.extract()
        if not has_usable_sqrt_info(data):
            continue
        edges.append(ImuEdge(i, j, integrator, data))
    return edges
