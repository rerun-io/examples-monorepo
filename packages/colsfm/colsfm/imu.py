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
from rerun.catalog import DatasetEntry
from simplecv.imu_calibration import Gravity, ImuCalibration, ImuTimeShift

IMU: Final[str] = "/world/rig_00/imu_00"
DEFAULT_NOISE: Final[tuple[float, float, float, float]] = (0.00073, 0.01884, 0.00039, 0.01259)
INTEGRATION_NOISE_DENSITY: Final[float] = 0.001
MAX_CONDITION_NUMBER: Final[float] = 1e10
MAX_IMU_GAP_S: Final[float] = 5.0


@dataclass(frozen=True, slots=True)
class ImuTrack:
    t_ns: Int64[ndarray, " n"]
    gyro: Float64[ndarray, "n 3"]
    accel: Float64[ndarray, "n 3"]
    noise: tuple[float, float, float, float] = DEFAULT_NOISE
    gravity: float = 9.81
    rig_T_imu: pycolmap.Rigid3d = field(default_factory=pycolmap.Rigid3d)

    def __post_init__(self) -> None:
        if len(self.gyro) != len(self.t_ns) or len(self.accel) != len(self.t_ns) or np.any(np.diff(self.t_ns) <= 0):
            raise ValueError("IMU timestamps must increase and match both streams")
        if not np.isfinite(self.gyro).all() or not np.isfinite(self.accel).all():
            raise ValueError("Nonfinite IMU sample")


def probe_catalog_imu(
    dataset: DatasetEntry, segment: str, timeline: str = "video_time", *, require_full_metadata: bool = True
) -> tuple[ImuTrack | None, str]:
    """Read paired body-frame specific force and angular rate, keeping the conversion clock."""
    selection = dataset.filter_segments(segment)
    table: pa.Table = selection.filter_contents([f"{IMU}/gyro", f"{IMU}/accel"]).reader(index=timeline).to_arrow_table()
    streams: list[tuple[Int64[ndarray, " n"], Float64[ndarray, "n 3"]]] = []
    for name in ("gyro", "accel"):
        key: str = f"{IMU}/{name}:Scalars:scalars"
        if key not in table.column_names:
            return None, "no IMU samples"
        rows = table.filter(table[key].is_valid())
        rows = rows.filter(rows[timeline].is_valid())
        values: Float64[ndarray, "n 3"] = np.asarray(rows[key].combine_chunks().flatten(), dtype=np.float64).reshape(-1, 3)
        finite = np.isfinite(values).all(axis=1)
        times, order = np.unique(np.asarray(rows[timeline].combine_chunks().cast(pa.int64()))[finite], return_index=True)
        if len(times) < 2:
            return None, "no IMU samples"
        streams.append((times, values[finite][order]))
    (ts, gyro), (ta, accel) = streams
    # Interpolation must not turn an accelerometer outage into valid gyro coverage.
    right = np.clip(ta.searchsorted(ts), 1, len(ta) - 1)
    covered = (ta[right] - ta[right - 1] <= 3 * np.median(np.diff(ta))) | (ts == ta[right])
    valid = (ts >= ta[0]) & (ts <= ta[-1]) & covered
    ts, gyro = ts[valid], gyro[valid]
    if len(ts) < 2:
        return None, "no IMU samples"
    accel = np.column_stack([np.interp(ts, ta, a) for a in accel.T])

    static: pa.Table = selection.filter_contents([IMU, "/world"]).reader(index=None).to_arrow_table()
    rot: Float64[ndarray, "3 3"] = np.eye(3)
    trans: Float64[ndarray, "3"] = np.zeros(3)
    has_transform: bool = False
    for component in ("translation", "mat3x3", "quaternion"):
        column: str = f"{IMU}:Transform3D:{component}"
        if column not in static.column_names or not len(cells := static[column].drop_null()):
            continue
        has_transform = True
        value: Float64[ndarray, "..."] = np.asarray(cells[0].as_py()[0], dtype=np.float64)
        if component == "translation":
            trans = value
        elif component == "mat3x3":
            rot = value.reshape(3, 3).T
        else:
            rot = pycolmap.Rotation3d(value).matrix()
    if not has_transform:
        return None, "no rig_T_imu"

    calib: ImuCalibration = ImuCalibration.from_catalog(static, IMU)
    if (
        calib.gyro_noise_density is not None
        and calib.accel_noise_density is not None
        and calib.gyro_bias_random_walk is not None
        and calib.accel_bias_random_walk is not None
    ):
        noise: tuple[float, float, float, float] = (
            calib.gyro_noise_density,
            calib.accel_noise_density,
            calib.gyro_bias_random_walk,
            calib.accel_bias_random_walk,
        )
        noise_source: str = "ImuCalibration"
    elif require_full_metadata:
        return None, "no noise model (ImuCalibration)"
    else:
        noise, noise_source = DEFAULT_NOISE, "default noise model"

    # Older Insta360 bases carry only the already-applied shift, without a typed layer.
    legacy_shift: str = f"{IMU}:applied_time_shift_ns"
    typed_shift: str = f"{IMU}:simplecv.ImuTimeShift:applied_ns"
    if (typed_shift not in static.column_names or not len(static[typed_shift].drop_null())) and legacy_shift in static.column_names:
        values_s = static[legacy_shift].drop_null()
        applied_ns: int | None = int(values_s[0].as_py()[0]) if len(values_s) else None
    else:
        applied_ns = ImuTimeShift.from_catalog(static, IMU).applied_ns
    if require_full_metadata and applied_ns is None:
        return None, "no time shift (ImuTimeShift)"
    gravity: float = Gravity.from_catalog(static, "/world").magnitude_ms2 or 9.81
    rig_T_imu = pycolmap.Rigid3d(np.column_stack((rot, trans)))
    return ImuTrack(ts, gyro, accel, noise, gravity, rig_T_imu), f"{len(ts)} samples, rig_T_imu, {noise_source}, applied_ns={applied_ns}"


@dataclass(frozen=True, slots=True)
class ImuEdge:
    start: int
    end: int
    integrator: inertial.ImuPreintegrator
    data: inertial.PreintegratedImuData


def preintegrate_rig_frames(track: ImuTrack, frame_ns: dict[int, int]) -> list[ImuEdge]:
    """Integrate in time order. Each edge owns both the measurements and the live factor data."""
    times: Int64[ndarray, " n"] = track.t_ns
    if len(times) < 2:
        return []
    period: float = float(np.median(np.diff(times)))
    gyro_n, accel_n, gyro_rw, accel_rw = track.noise
    calib = pycolmap.ImuCalibration(
        gyro_noise_density=gyro_n,
        accel_noise_density=accel_n,
        bias_accel_random_walk_sigma=accel_rw,
        bias_gyro_random_walk_sigma=gyro_rw,
        gravity_magnitude=track.gravity,
        imu_rate=1e9 / period,
    )
    settings = inertial.ImuPreintegrationOptions(
        method=inertial.ImuIntegrationMethod.RK4,
        integration_noise_density=INTEGRATION_NOISE_DENSITY,
        max_condition_number=MAX_CONDITION_NUMBER,
    )
    measurements = pycolmap.ImuMeasurements()
    measurements.insert_sorted([pycolmap.ImuMeasurement(int(t), g, a) for t, g, a in zip(times, track.gyro, track.accel, strict=True)])
    edges: list[ImuEdge] = []
    for (i, start), (j, end) in pairwise(sorted(frame_ns.items(), key=lambda item: item[1])):
        if start < times[0] or end > times[-1] or not 0 < end - start <= MAX_IMU_GAP_S * 1e9:
            continue
        left: int = int(times.searchsorted(start, side="right")) - 1
        right: int = int(times.searchsorted(end))
        if np.any(np.diff(times[left : right + 1]) > 3 * period):
            continue
        integrator = inertial.ImuPreintegrator(settings, calib, start, end)
        integrator.integrate(measurements.extract_measurements_in_range(start, end))
        edges.append(ImuEdge(i, j, integrator, integrator.extract()))
    return edges
