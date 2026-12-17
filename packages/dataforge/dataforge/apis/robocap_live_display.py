"""Prepare DataForge's RoboCap geometry and blueprint for the live Rust recorder."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simplecv.camera_parameters import Fisheye62Parameters

from dataforge.datasets.robocap import (
    IMU_DEVICE,
    LIVE_APPLICATION_ID,
    MAG_DEVICE,
    MAG_NAME,
    RIG,
    RobocapConfig,
    RobocapDataset,
    build_blueprint,
    write_layouts,
)
from dataforge.logging_toolkit import ImuChannel, log_imu, log_magnetometer
from dataforge.robocap_kalibr import CAMERA_DISPLAY_ORDER
from dataforge.writing import atomic_recording


@dataclass
class Config:
    """Export reusable static display data, without camera or IMU recordings."""

    output: Path
    """Destination recording path; must not already exist."""
    source_device: str = "f408193e6447b3b0"
    """Device identifier whose factory calibration supplies the display geometry."""
    root: Path = RobocapConfig.root
    """RoboCap dataset root containing factory calibration and mesh assets."""
    layouts_dir: Path | None = None
    """Also write every screen layout (``write_layouts``: ``robocap-<layout>.rbl``) here, for clients that pick one by screen."""


def main(config: Config) -> None:
    """Use the existing calibration importer and scene logger to prepare the live display."""
    if config.output.exists():
        raise FileExistsError(config.output)
    dataset: RobocapDataset = RobocapDataset(RobocapConfig(root=config.root))
    cameras: dict[str, Fisheye62Parameters] = dataset.factory_calibration(config.source_device).fisheye62()
    missing_cameras: list[str] = [name for name in CAMERA_DISPLAY_ORDER if name not in cameras]
    if missing_cameras:
        raise ValueError(f"Calibration for {config.source_device} is missing cameras: {', '.join(missing_cameras)}")
    with atomic_recording(
        config.output,
        application_id=LIVE_APPLICATION_ID,
        # Contract with the Rust display loader: "{calibration_device}-display".
        recording_id=f"{config.source_device}-display",
        default_blueprint=build_blueprint(list(CAMERA_DISPLAY_ORDER)),
    ) as recording:
        dataset.log_scene(recording, cameras)
        # The live recorder streams the samples; the asset carries the static sensor nodes a converted recording has.
        empty: ImuChannel = ImuChannel(times_ns=np.zeros(0, dtype=np.int64), values_xyz=np.zeros((0, 3), dtype=np.float64))
        log_imu(recording, RIG, IMU_DEVICE, gyro=empty, accel=empty, name=f"dev{IMU_DEVICE}")
        log_magnetometer(recording, RIG, MAG_DEVICE, field=empty, name=MAG_NAME)
    if config.layouts_dir is not None:
        write_layouts(config.layouts_dir)
