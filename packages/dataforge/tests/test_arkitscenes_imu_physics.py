"""The ARKitScenes IMU against the ARKit poses of real captures, one per quarter turn: still samples read +1 g up in the
world, and the gyro in the rig frame follows the pose rate at zero lag. Skips without the captures under
``<DATAFORGE_RAW_ROOT>/arkitscenes``.

The checks follow the 2026-12-12 audit of the small tier (``/home/pablo/data/arkit-imu-check/astra/audit.py``).
"""

from pathlib import Path

import numpy as np
import pytest
from conftest import raw_asset
from jaxtyping import Bool, Float64
from scipy.ndimage import maximum_filter1d
from scipy.spatial.transform import Rotation, Slerp

from dataforge import paths
from dataforge.datasets.arkitscenes_cdn import VideoMetadata, load_metadata
from dataforge.datasets.arkitscenes_rig import Trajectory, rotate_trajectory
from dataforge.datasets.arkitscenes_source import Capture, read_capture

pytestmark = pytest.mark.integration

CAPTURES: dict[str, int] = {"42447310": 0, "41124801": 1, "47332195": 2, "42445988": 3}
"""One capture per measured quarter turn, each with at least 10 still IMU samples (the audit's ``still_n``)."""


def read(video_id: str) -> Capture:
    """The capture, or a skip naming its MOV."""
    root: Path = paths.raw_root() / "arkitscenes"
    metadata: VideoMetadata = load_metadata(raw_asset("ARKitScenes metadata.csv", root / "metadata.csv"))[video_id]
    folder: Path = root / metadata.fold / video_id
    raw_asset(f"ARKitScenes capture {video_id}", folder / f"{video_id}.mov")
    return read_capture(folder, metadata)


def interp(times: Float64[np.ndarray, "n"], values: Float64[np.ndarray, "n 3"], query: Float64[np.ndarray, "m"]) -> Float64[np.ndarray, "m 3"]:
    """Per-axis linear interpolation."""
    return np.column_stack([np.interp(query, times, column) for column in values.T])


def centred_correlation(a: Float64[np.ndarray, "n 3"], b: Float64[np.ndarray, "n 3"]) -> float:
    """Correlation of two vector series with each axis mean removed (a constant gyro bias does not count)."""
    x: Float64[np.ndarray, "n 3"] = a - a.mean(axis=0)
    y: Float64[np.ndarray, "n 3"] = b - b.mean(axis=0)
    return float(np.sum(x * y) / (np.linalg.norm(x) * np.linalg.norm(y)))


@pytest.mark.parametrize("video_id", list(CAPTURES))
def test_still_specific_force_points_up_and_the_gyro_follows_the_poses_at_zero_lag(video_id: str) -> None:
    """world_T_rig * rig_T_imu takes the still accelerometer to +9.81 +/- 0.1 m/s^2 along world z, and the gyro in the rig
    frame correlates above 0.99 with the pose rate, best at 0 ms on a 1 ms grid."""
    capture: Capture = read(video_id)
    assert capture.quarter_turns == CAPTURES[video_id]
    poses: Trajectory = rotate_trajectory(capture.pose_selection.trajectory, capture.quarter_turns)
    times: Float64[np.ndarray, "n"] = poses.timestamps
    world_from_rig: Rotation = Rotation.from_quat(poses.quaternion_xyzw)
    imu = capture.imu

    dt: Float64[np.ndarray, "n1"] = np.diff(times)
    mid: Float64[np.ndarray, "n1"] = times[:-1] + dt / 2.0
    valid: Bool[np.ndarray, "n1"] = (mid > imu.gyro_timestamps[0] + 0.06) & (mid < imu.gyro_timestamps[-1] - 0.06) & (dt < 0.025)
    pose_rate: Float64[np.ndarray, "v 3"] = (world_from_rig[:-1].inv() * world_from_rig[1:]).as_rotvec()[valid] / dt[valid, None]
    mid = mid[valid]
    lags_ms: range = range(-50, 51)
    scores: list[float] = [
        centred_correlation(pose_rate, capture.rig_from_device.apply(interp(imu.gyro_timestamps, imu.gyro_rads, mid + lag * 1e-3))) for lag in lags_ms
    ]
    assert scores[50] > 0.99
    assert lags_ms[int(np.argmax(scores))] == 0

    accel_times: Float64[np.ndarray, "a"] = imu.accel_timestamps
    world_from_rig_at_accel: Rotation = Slerp(times, world_from_rig)(np.clip(accel_times, times[0], times[-1]))
    world_force: Float64[np.ndarray, "a 3"] = world_from_rig_at_accel.apply(capture.rig_from_device.apply(imu.accel_ms2))
    # Stillness from the poses and the gyro only, never from the accelerometer it then judges.
    speed: Float64[np.ndarray, "a"] = np.linalg.norm(
        (interp(times, poses.translation, accel_times + 0.1) - interp(times, poses.translation, accel_times - 0.1)) / 0.2, axis=1
    )
    spin: Float64[np.ndarray, "a"] = np.linalg.norm(interp(imu.gyro_timestamps, imu.gyro_rads, accel_times), axis=1)
    inside: Bool[np.ndarray, "a"] = (accel_times > max(times[0], imu.gyro_timestamps[0]) + 0.2) & (accel_times < min(times[-1], imu.gyro_timestamps[-1]) - 0.2)
    still: Bool[np.ndarray, "a"] = inside & (maximum_filter1d(np.maximum(speed / 0.05, spin / 0.08), size=21) <= 1.0)
    assert still.sum() >= 10
    assert world_force[still, 2].mean() == pytest.approx(9.81, abs=0.1)
