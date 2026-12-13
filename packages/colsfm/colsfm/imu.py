"""Sample one catalog IMU on its gyro clock and integrate registered rig intervals."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
import pyarrow as pa
import pycolmap
import pycolmap.inertial as inertial
from jaxtyping import Float64, Int64
from numpy import ndarray
from rerun.catalog import DatasetEntry
from serde import serde
from simplecv.imu_calibration import Gravity, ImuCalibration, ImuTimeShift

from colsfm.run_config import ViBaOptions

IMU = "/world/rig_00/imu_00"


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class ImuNoiseModel:
    gyro_noise_density: float = 0.00073
    accel_noise_density: float = 0.01884
    gyro_bias_random_walk: float = 0.00039
    accel_bias_random_walk: float = 0.01259


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class ImuSamples:
    t_ns: Int64[ndarray, " n"]
    gyro: Float64[ndarray, "n 3"]
    accel: Float64[ndarray, "n 3"]

    def __post_init__(self) -> None:
        if len(self.gyro) != len(self.t_ns) or len(self.accel) != len(self.t_ns) or np.any(np.diff(self.t_ns) <= 0):
            raise ValueError("IMU timestamps must increase and match both streams")
        if not np.isfinite(self.gyro).all() or not np.isfinite(self.accel).all():
            raise ValueError("Nonfinite IMU sample")


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class ImuTrack:
    samples: ImuSamples
    noise: ImuNoiseModel = ImuNoiseModel()
    gravity: float = 9.81
    rig_T_imu: Float64[ndarray, "4 4"] = field(default_factory=lambda: np.eye(4))
    applied_ns: int | None = None


@dataclass(frozen=True, slots=True)
class ImuProbeResult:
    track: ImuTrack | None
    reason: str


def read_catalog_imu(dataset: DatasetEntry, segment: str, timeline: str = "video_time") -> ImuTrack | None:
    return probe_catalog_imu(dataset, segment, timeline, require_full_metadata=False).track


def probe_catalog_imu(dataset: DatasetEntry, segment: str, timeline: str = "video_time", *, require_full_metadata: bool = True) -> ImuProbeResult:
    """Read paired body-frame specific force and angular rate. Keep the conversion clock."""
    selection = dataset.filter_segments(segment)
    table: pa.Table = selection.filter_contents([f"{IMU}/gyro", f"{IMU}/accel"]).reader(index=timeline).to_arrow_table()
    streams: list[tuple[Int64[ndarray, " n"], Float64[ndarray, "n 3"]]] = []
    for name in ("gyro", "accel"):
        key = f"{IMU}/{name}:Scalars:scalars"
        if key not in table.column_names:
            return ImuProbeResult(None, "no IMU samples")
        rows = table.filter(table[key].is_valid())
        rows = rows.filter(rows[timeline].is_valid())
        values = np.asarray(rows[key].combine_chunks().flatten(), dtype=np.float64).reshape(-1, 3)
        finite = np.isfinite(values).all(axis=1)
        times, order = np.unique(np.asarray(rows[timeline].combine_chunks().cast(pa.int64()))[finite], return_index=True)
        if len(times) < 2:
            return ImuProbeResult(None, "no IMU samples")
        streams.append((times, values[finite][order]))
    (ts, gyro), (ta, accel) = streams
    # Interpolation must not turn an accelerometer outage into valid gyro coverage.
    right = np.clip(ta.searchsorted(ts), 1, len(ta) - 1)
    covered = (ta[right] - ta[right - 1] <= 3 * np.median(np.diff(ta))) | (ts == ta[right])
    valid = (ts >= ta[0]) & (ts <= ta[-1]) & covered
    ts, gyro = ts[valid], gyro[valid]
    if len(ts) < 2:
        return ImuProbeResult(None, "no IMU samples")
    accel = np.column_stack([np.interp(ts, ta, a) for a in accel.T])
    static: pa.Table = selection.filter_contents([IMU, "/world"]).reader(index=None).to_arrow_table()
    transform: Float64[ndarray, "4 4"] = np.eye(4)
    has_transform = False
    for component in ("translation", "mat3x3", "quaternion"):
        column = f"{IMU}:Transform3D:{component}"
        if column not in static.column_names or not len(cells := static[column].drop_null()):
            continue
        has_transform = True
        value = np.asarray(cells[0].as_py()[0], dtype=np.float64)
        if component == "translation":
            transform[:3, 3] = value
        elif component == "mat3x3":
            transform[:3, :3] = value.reshape(3, 3).T
        else:
            transform[:3, :3] = pycolmap.Rotation3d(value).matrix()
    if not has_transform:
        return ImuProbeResult(None, "no rig_T_imu")

    calib = ImuCalibration.from_catalog(static, IMU)
    if (calib.gyro_noise_density is None or calib.accel_noise_density is None
            or calib.gyro_bias_random_walk is None or calib.accel_bias_random_walk is None):
        if require_full_metadata:
            return ImuProbeResult(None, "no noise model (ImuCalibration)")
        noise = ImuNoiseModel()
        noise_source = "default noise model"
    else:
        noise = ImuNoiseModel(calib.gyro_noise_density, calib.accel_noise_density, calib.gyro_bias_random_walk, calib.accel_bias_random_walk)
        noise_source = "ImuCalibration"

    # Older Insta360 bases carry only the already-applied shift, without a typed layer.
    legacy_shift = f"{IMU}:applied_time_shift_ns"
    typed_shift = f"{IMU}:simplecv.ImuTimeShift:applied_ns"
    if (typed_shift not in static.column_names or not len(static[typed_shift].drop_null())) and legacy_shift in static.column_names:
        values = static[legacy_shift].drop_null()
        shift = ImuTimeShift(applied_ns=int(values[0].as_py()[0]) if len(values) else None)
    else:
        shift = ImuTimeShift.from_catalog(static, IMU)
    if require_full_metadata and shift.applied_ns is None:
        return ImuProbeResult(None, "no time shift (ImuTimeShift)")
    gravity = Gravity.from_catalog(static, "/world")
    # ImuTimeShift describes the conversion already applied to the logged clock.
    track = ImuTrack(ImuSamples(ts, gyro, accel), noise, gravity.magnitude_ms2 or 9.81, transform, shift.applied_ns)
    return ImuProbeResult(track, f"{len(ts)} samples, rig_T_imu, {noise_source}, applied_ns={shift.applied_ns}")


@dataclass(frozen=True, slots=True)
class ImuEdge:
    start: int
    end: int
    integrator: inertial.ImuPreintegrator
    data: inertial.PreintegratedImuData


def preintegrate_rig_frames(track: ImuTrack, frame_ns: dict[int, int], options: ViBaOptions) -> list[ImuEdge]:
    """Integrate in time order. Each edge owns both the measurements and the live factor data."""
    samples = track.samples
    times = samples.t_ns
    if len(times) < 2:
        return []
    period = float(np.median(np.diff(times)))
    noise = track.noise
    calib = pycolmap.ImuCalibration(
        gyro_noise_density=noise.gyro_noise_density,
        accel_noise_density=noise.accel_noise_density,
        bias_accel_random_walk_sigma=noise.accel_bias_random_walk,
        bias_gyro_random_walk_sigma=noise.gyro_bias_random_walk,
        gravity_magnitude=track.gravity,
        imu_rate=1e9 / period,
    )
    settings = inertial.ImuPreintegrationOptions(
        method=inertial.ImuIntegrationMethod.RK4,
        integration_noise_density=options.integration_noise_density,
        max_condition_number=options.max_condition_number,
    )
    measurements = pycolmap.ImuMeasurements()
    measurements.insert_sorted([pycolmap.ImuMeasurement(int(t), g, a) for t, g, a in zip(times, samples.gyro, samples.accel, strict=True)])
    edges: list[ImuEdge] = []
    frames = sorted(frame_ns.items(), key=lambda item: item[1])
    for (i, start), (j, end) in pairwise(frames):
        if start < times[0] or end > times[-1] or not 0 < end - start <= options.max_imu_gap_s * 1e9:
            continue
        left = times.searchsorted(start, side="right") - 1
        right = times.searchsorted(end)
        if np.any(np.diff(times[left : right + 1]) > 3 * period):
            continue
        integrator = inertial.ImuPreintegrator(settings, calib, start, end)
        integrator.integrate(measurements.extract_measurements_in_range(start, end))
        edges.append(ImuEdge(i, j, integrator, integrator.extract()))
    return edges
