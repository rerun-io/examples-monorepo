"""Match camera timestamps and pair inertial samples without catalog I/O."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from jaxtyping import Float64, Int64
from numpy import ndarray

from slam_rs import _core


@dataclass(slots=True, frozen=True)
class ImuStream:
    """A segment's paired inertial measurements on one clock."""

    t_ns: Int64[ndarray, " n_samples"]
    """Sample timestamps, strictly increasing."""
    gyro_rad_s: Float64[ndarray, "n_samples 3"]
    """Angular velocity, rad/s."""
    accel_m_s2: Float64[ndarray, "n_samples 3"]
    """Linear acceleration, m/s^2."""

    def __len__(self) -> int:
        return int(self.t_ns.shape[0])

    def between(self, first_ns: int, last_ns: int) -> "ImuStream":
        """Samples with ``first_ns < t <= last_ns``, owned so queued frames do not retain a whole segment."""
        start: int = int(np.searchsorted(self.t_ns, first_ns, side="right"))
        stop: int = int(np.searchsorted(self.t_ns, last_ns, side="right"))
        return ImuStream(
            t_ns=self.t_ns[start:stop].copy(),
            gyro_rad_s=self.gyro_rad_s[start:stop].copy(),
            accel_m_s2=self.accel_m_s2[start:stop].copy(),
        )


def _frame_nearest_anchor(times: Int64[ndarray, " n_frames"], cursor: int, anchor_t_ns: int, tolerance_ns: int) -> tuple[int | None, int]:
    """Select a camera frame nearest the anchor, breaking ties towards the later frame."""
    return _core.catalog_frame_nearest_anchor(times, cursor, anchor_t_ns, tolerance_ns)


def match_framesets(camera_t_ns: Sequence[Int64[ndarray, " n_frames"]], tolerance_ns: int) -> tuple[Int64[ndarray, " n_framesets"], Int64[ndarray, "n_framesets n_cameras"]]:
    """Group camera frames around camera 0 anchors within ``tolerance_ns``."""
    return _core.catalog_match_framesets(camera_t_ns, tolerance_ns)


def pair_accel_onto_gyro(
    gyro_t_ns: Int64[ndarray, " n_gyro"],
    gyro_rad_s: Float64[ndarray, "n_gyro 3"],
    accel_t_ns: Int64[ndarray, " n_accel"],
    accel_m_s2: Float64[ndarray, "n_accel 3"],
) -> ImuStream:
    """Linearly interpolate the accelerometer onto the gyroscope's timestamps over their overlap."""
    return _core.catalog_pair_imu(gyro_t_ns, gyro_rad_s, accel_t_ns, accel_m_s2)
