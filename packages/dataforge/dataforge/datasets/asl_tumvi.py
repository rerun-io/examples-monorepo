"""TUM-VI (the TUM Visual-Inertial benchmark, 512x512 16-bit release): an ASL-format dataset (``dataforge.datasets.asl``).

Each local ``dataset-<name>_512_16`` directory (``asl_tumvi_source`` describes the layout) becomes ``tum-vi__<name>``, with
the layers ``dataforge.datasets.asl`` describes. What TUM-VI adds to the shared path:

* the cameras are Kalibr's ``dso/camchain.yaml``: KB4 (equidistant) pinholes, ``rig_T_cam`` = ``T_cam_imu`` inverted.
  The 16-bit PNGs go to the encoder as they are. They carry ~12 significant bits (values in steps of 16); the 8-bit
  video keeps the top 8 (room1's median grey is ~29), while RootSLAM reads the 16-bit PNGs;
* the ground truth is mocap0. Outside the motion-capture room there is none, so the corridor, magistrale and slides
  runs have ground truth at their start and end only; the gt layer's spans show it (in-room occlusions split them too:
  room1 has 2 spans, room2 6, room3 5, so a span count is not a count of room visits);
* the noise model is ``dso/imu_config.yaml``, Kalibr's inflated values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from simplecv.imu_calibration import ImuCalibration

from dataforge import paths
from dataforge.basalt import FollowFrame
from dataforge.datasets.asl import AslConfig, AslLayout
from dataforge.datasets.asl_tumvi_source import ImuNoise, read_camchain, read_imu_noise


def sequence_name(directory: Path) -> str:
    """``dataset-magistrale1_512_16`` → ``magistrale1``: the identity part and the segment id's suffix."""
    return directory.name.removeprefix("dataset-").removesuffix("_512_16")


def imu_calibration(sequence: Path) -> ImuCalibration:
    """``dso/imu_config.yaml``'s noise model, as the sensor_metadata layer carries it."""
    noise: ImuNoise = read_imu_noise(sequence / "dso/imu_config.yaml")
    return ImuCalibration(
        gyro_noise_density=noise.gyroscope_noise_density,
        accel_noise_density=noise.accelerometer_noise_density,
        gyro_bias_random_walk=noise.gyroscope_random_walk,
        accel_bias_random_walk=noise.accelerometer_random_walk,
        rate_hz=noise.update_rate,
        source="TUM-VI dso/imu_config.yaml (Kalibr; white noise x2 and bias random walk x10 over the Allan values, as the file states)",
    )


TUMVI: AslLayout = AslLayout(
    label="tum-vi",
    sequence_glob="dataset-*_512_16",
    sequence_name=sequence_name,
    required_files=(
        "mav0/cam0/data.csv",
        "mav0/cam1/data.csv",
        "mav0/imu0/data.csv",
        "mav0/mocap0/data.csv",
        "dso/camchain.yaml",
        "dso/imu_config.yaml",
    ),
    read_cameras=lambda sequence: read_camchain(sequence / "dso/camchain.yaml"),
    read_imu_calibration=imu_calibration,
    gt_csv="mav0/mocap0/data.csv",
    gt_source="mocap0 (motion capture, world_T_imu0; start and end only outside the room)",
    # Measured on room1: gravity read through the mocap0 rotation points +z at 0.997 of |g|.
    world_up="+z",
    # basalt.follow_frame of camchain.yaml (identical in all 20 sequences). The cameras look along IMU -y with image-up
    # along IMU +z, so no camera needs a quarter turn.
    follow=FollowFrame(forward=(-0.030, -0.999, 0.011), up=(-0.027, 0.012, 1.0)),
    # The stereo baseline is ~10 cm.
    image_plane_distance=0.1,
)
"""TUM-VI's place in the ASL format."""


@dataclass
class TumViConfig(AslConfig):
    """TUM-VI: hardware-synchronized fisheye stereo, a 200 Hz IMU and motion-capture ground truth (raw ASL tree)."""

    command: ClassVar[str] = "tum-vi"
    """Registry key, CLI subcommand and catalog dataset."""
    layout: ClassVar[AslLayout] = TUMVI
    """TUM-VI's calibration, ground truth and world."""
    root: Path = field(default_factory=lambda: paths.raw_root() / "tum-vi")
    """The raw tree holding the ``dataset-<name>_512_16`` directories; only read."""

    @property
    def smoke_sequences(self) -> tuple[str, ...]:
        """The smallest of the 28 ``512_16`` tars on TUM's server, 1.1 GB (2026-11-30); with the median (``slides3``, 4.5 GB) the pair
        exceeds 5 GB."""
        return ("corridor4",)
