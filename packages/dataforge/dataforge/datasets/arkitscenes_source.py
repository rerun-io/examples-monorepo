"""One ARKitScenes capture read from its raw folder: clocks, orientation, calibration, poses and IMU, before any layer is written.

Moved from the per-sequence half of ``arkitscenes_download.ingest.cli.ingest_sequence`` (and ``ingest/depth.py``).
Image, depth, confidence, calibration and camera poses are orientation-baked: the frames are turned upright by the
gravity-measured quarter turns. IMU acceleration and gyro Scalars stay in the original device frame; the IMU node's
``rig_T_imu`` maps them into the baked rig frame.
"""

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun as rr
from jaxtyping import Float64, Int64, UInt16
from numpy import ndarray
from scipy.spatial.transform import Rotation
from simplecv.depth_video import millimetres_to_codes

from dataforge import schema
from dataforge.datasets.arkitscenes_cdn import VideoMetadata
from dataforge.datasets.arkitscenes_clock import (
    CLOCK_ACCEPTANCE_FRACTION,
    ClockAlignment,
    clamped_to_epoch,
    recover_clock_from_packets,
    shared_epoch,
    timestamp_from_path,
)
from dataforge.datasets.arkitscenes_imu import ImuSamples, decode_imu
from dataforge.datasets.arkitscenes_metadata import (
    CameraDistortion,
    CameraExtrinsics,
    PoseSelection,
    decode_camera_distortions_from_packets,
    decode_ultrawide_extrinsics_from_packets,
    select_pose_source,
)
from dataforge.datasets.arkitscenes_mov import MetadataPacket, demux_metadata_streams, track_packet_times
from dataforge.datasets.arkitscenes_rig import (
    DeviceFrameFit,
    Intrinsics,
    Trajectory,
    baked_rig_from_device,
    fit_original_camera_from_device,
    load_intrinsics,
    load_trajectory,
    measured_orientation_quarter_turns,
    orientation_ambiguity,
    resample_trajectory,
    rotate_intrinsics_sequence,
    rotate_trajectory,
    scale_intrinsics,
    sky_angles,
)

WIDE_RESOLUTION: tuple[int, int] = (1920, 1440)
"""Source size of the wide camera (``mov`` track 0), before the orientation bake."""
ULTRAWIDE_RESOLUTION: tuple[int, int] = (640, 480)
"""Source size of the ultrawide camera (``mov`` track 2)."""
LOWRES_RESOLUTION: tuple[int, int] = (256, 192)
"""Size of the ARKit depth and confidence maps (and of ``lowres_wide_intrinsics``)."""
LOWRES_TO_WIDE: float = 7.5
"""The wide camera's K is the lowres K scaled by 1920 / 256."""

DEPTH_MM_PER_CODE: float = 6.0
"""Millimetres per depth-video code: the top code, 1023, means "at or beyond 6.138 m". ARKit depth does reach further (up to
7.5 m in 4 of 10 validation captures, 0.04-0.6 % of their pixels); those pixels saturate (``simplecv.depth_video``)."""
DEPTH_METER: float = 1000.0 / DEPTH_MM_PER_CODE
"""Codes per metre (``DepthVideoStream:meter``)."""
DEPTH_RANGE_CODES: tuple[float, float] = (0.0, 4000.0 / DEPTH_MM_PER_CODE)
"""Colormap range: 0-4 m, the scale the earlier PNG depth layers used, so colours match."""


class ArkitDepthConfidence(IntEnum):
    """ARKit per-pixel depth confidence, stored as uint8 in the raw confidence PNGs."""

    LOW = 0
    MEDIUM = 1
    HIGH = 2


def sorted_timestamped_paths(directory: Path, suffix: str = ".png") -> list[Path]:
    """List assets in timestamp order."""
    return sorted(directory.glob(f"*{suffix}"), key=timestamp_from_path)


def depth_codes(depth_mm: UInt16[ndarray, "*frames h w"]) -> UInt16[ndarray, "*frames h w"]:
    """ARKit millimetres as 10-bit codes of ``DEPTH_MM_PER_CODE``, clamped at the last code."""
    return millimetres_to_codes(depth_mm, DEPTH_MM_PER_CODE)


def times_ns(times_s: Float64[ndarray, "n"], epoch: float) -> Int64[ndarray, "n"]:
    """Uptime seconds as ``video_time`` nanoseconds from ``epoch``, converted exactly as ``rr.TimeColumn`` converts float seconds."""
    column: pa.Array = rr.TimeColumn(schema.TIMELINE, duration=times_s - epoch).as_arrow_array()
    return column.cast(pa.int64()).to_numpy(zero_copy_only=False).astype(np.int64)


@dataclass(frozen=True, slots=True)
class Capture:
    """Everything one capture's layers are written from, except the pixels (videos, depth and confidence are read by the writers)."""

    video_id: str
    """ARKitScenes sequence id."""
    sequence_dir: Path
    """``<root>/<fold>/<video_id>``."""
    metadata: VideoMetadata
    """The capture's ``metadata.csv`` row."""
    alignment: ClockAlignment
    """MOV PTS -> ARKit uptime, per camera."""
    epoch: float
    """Uptime of ``video_time`` zero: the first instant both cameras have a frame."""
    wide_drop: int
    """Leading wide packets before the epoch (the hidden pre-roll included)."""
    wide_frame_times_s: Float64[ndarray, "w"]
    """Uptime of each frame the wide video keeps, the first snapped onto the epoch (``frame_index`` counts these)."""
    ultrawide_drop: int
    """Leading ultrawide packets before the epoch."""
    ultrawide_frame_times_s: Float64[ndarray, "u"]
    """Uptime of each frame the ultrawide video keeps, the first snapped onto the epoch."""
    quarter_turns: int
    """Counter-clockwise quarter turns baked into every image, from measured gravity."""
    orientation_ambiguous: bool
    """Gravity did not settle the orientation clearly (spread or near a 45-degree boundary)."""
    wide_intrinsics: Intrinsics
    """Baked per-frame wide K."""
    wide_resolution: tuple[int, int]
    """Baked wide size."""
    lowres_intrinsics: Intrinsics
    """Baked per-frame depth-map K."""
    lowres_resolution: tuple[int, int]
    """Baked depth-map size."""
    ultrawide_intrinsics: Intrinsics
    """Baked per-frame ultrawide K."""
    ultrawide_resolution: tuple[int, int]
    """Baked ultrawide size."""
    trajectory_sparse: Trajectory
    """Baked 10 Hz ``lowres_wide.traj`` poses (sky angles of the ultrawide)."""
    pose_selection: PoseSelection
    """Unbaked dense poses and where they came from (mebx stream 4, or the slerped 10 Hz trajectory)."""
    extrinsics: CameraExtrinsics
    """Baked wide-from-ultrawide calibration."""
    rig_from_device: Rotation
    """Baked rig frame from the CoreMotion device frame (the IMU's ``rig_T_imu``)."""
    imu: ImuSamples
    """Raw inertial samples, in the device frame."""
    distortions: list[CameraDistortion]
    """Apple's per-frame lens polynomial of each camera (mebx stream 10)."""
    depth_paths: list[Path]
    """``lowres_depth/*.png`` in time order."""
    confidence_paths: list[Path]
    """``confidence/*.png`` in time order."""

    @property
    def mov_path(self) -> Path:
        """The capture's MOV: both videos and every timed-metadata stream."""
        return self.sequence_dir / f"{self.video_id}.mov"

    @property
    def portrait(self) -> bool:
        """Whether the baked frames are taller than wide."""
        return self.wide_resolution[0] < self.wide_resolution[1]


def read_capture(sequence_dir: Path, metadata: VideoMetadata) -> Capture:
    """Recover the clocks, orientation, calibration and poses of one raw capture.

    Raises:
        ValueError: The clock recovery fails its gate.
    """
    video_id: str = metadata.video_id
    mov_path: Path = sequence_dir / f"{video_id}.mov"
    metadata_packets: dict[int, list[MetadataPacket]] = demux_metadata_streams(mov_path, (1, 3, 4, 5, 10))
    depth_paths: list[Path] = sorted_timestamped_paths(sequence_dir / "lowres_depth")
    alignment: ClockAlignment = recover_clock_from_packets(metadata_packets[1], metadata_packets[3], depth_paths)
    if alignment.within_two_ms_fraction < CLOCK_ACCEPTANCE_FRACTION:
        raise ValueError(f"{video_id}: clock validation failed: only {alignment.within_two_ms_fraction:.3%} within 2 ms")
    print(
        f"{video_id} clock: wide={alignment.offset_seconds:.9f}s ultra={alignment.ultrawide_offset_seconds:.9f}s "
        f"dispersion={alignment.dispersion_seconds * 1e3:.3f}ms drift={alignment.drift_seconds_per_second * 1e6:.3f}us/s "
        f"agreement={alignment.ultrawide_agreement_seconds * 1e3:.3f}ms depth_max={alignment.max_depth_residual_seconds * 1e3:.3f}ms"
    )
    trajectory_sparse_unbaked: Trajectory = load_trajectory(sequence_dir / "lowres_wide.traj")
    imu: ImuSamples = decode_imu(mov_path)
    lowres_intrinsics: Intrinsics = load_intrinsics(sorted((sequence_dir / "lowres_wide_intrinsics").glob("*.pincam")))
    wide_intrinsics: Intrinsics = scale_intrinsics(lowres_intrinsics, LOWRES_TO_WIDE)
    trajectory_unbaked: Trajectory = resample_trajectory(trajectory_sparse_unbaked, lowres_intrinsics.timestamps)
    unbaked_sky_angles: Float64[ndarray, "n"] = sky_angles(trajectory_unbaked.quaternion_xyzw)
    quarter_turns: int = measured_orientation_quarter_turns(unbaked_sky_angles)
    orientation_is_ambiguous, circular_spread, boundary_distance = orientation_ambiguity(unbaked_sky_angles)
    warning: str = " WARNING: AMBIGUOUS ORIENTATION" if orientation_is_ambiguous else ""
    print(
        f"{video_id} orientation: label={metadata.sky_direction}, source=measured_gravity, quarter_turns={quarter_turns}, "
        f"spread={np.rad2deg(circular_spread):.2f}deg boundary_distance={np.rad2deg(boundary_distance):.2f}deg{warning}"
    )
    ultrawide_intrinsics: Intrinsics = load_intrinsics(sorted((sequence_dir / "ultrawide_intrinsics").glob("*.pincam")))
    wide_intrinsics, wide_resolution = rotate_intrinsics_sequence(wide_intrinsics, WIDE_RESOLUTION, quarter_turns)
    lowres_intrinsics, lowres_resolution = rotate_intrinsics_sequence(lowres_intrinsics, LOWRES_RESOLUTION, quarter_turns)
    ultrawide_intrinsics, ultrawide_resolution = rotate_intrinsics_sequence(ultrawide_intrinsics, ULTRAWIDE_RESOLUTION, quarter_turns)
    extrinsics: CameraExtrinsics = decode_ultrawide_extrinsics_from_packets(metadata_packets[5])
    baked_from_original: Rotation = Rotation.from_euler("z", -quarter_turns * np.pi / 2.0)
    baked_extrinsics_rotation: Rotation = baked_from_original * Rotation.from_quat(extrinsics.quaternion_xyzw) * baked_from_original.inv()
    extrinsics = CameraExtrinsics(baked_from_original.apply(extrinsics.translation_m), baked_extrinsics_rotation.as_quat())
    pose_selection: PoseSelection = select_pose_source(mov_path, trajectory_sparse_unbaked, metadata_packets[4])
    device_fit: DeviceFrameFit = fit_original_camera_from_device(trajectory_sparse_unbaked, imu.accel_timestamps, imu.accel_ms2)
    rig_from_device: Rotation = baked_rig_from_device(Rotation.from_quat(device_fit.quaternion_xyzw), quarter_turns)
    print(f"{video_id} IMU frame: original_cam_from_device={device_fit.quaternion_xyzw.tolist()} residual={np.rad2deg(device_fit.rms_residual_rad):.3f}deg")
    # Rebase the shared timeline so t=0 is the first instant BOTH cameras have a frame: leading frames of the earlier
    # camera are trimmed at transcode time (the encoder restarts on a keyframe), and every other stream drops its
    # pre-epoch samples so nothing precedes the first visible frame.
    wide_source_times: Float64[ndarray, "w"] = track_packet_times(mov_path, 0) + alignment.offset_seconds
    ultrawide_source_times: Float64[ndarray, "u"] = track_packet_times(mov_path, 2) + alignment.ultrawide_offset_seconds
    epoch, wide_drop, ultrawide_drop = shared_epoch(wide_source_times, ultrawide_source_times)
    # The frames each video keeps: the hidden negative-PTS pre-roll never decodes (``arkitscenes_mov.prepare_video_track``).
    wide_first_kept: int = max(wide_drop, int(np.count_nonzero(wide_source_times < alignment.offset_seconds)))
    ultrawide_first_kept: int = max(ultrawide_drop, int(np.count_nonzero(ultrawide_source_times < alignment.ultrawide_offset_seconds)))
    print(f"{video_id} timeline: epoch={epoch:.6f}s dropped_leading=(wide={wide_drop}, ultrawide={ultrawide_drop}) portrait={wide_resolution[0] < wide_resolution[1]}")
    return Capture(
        video_id=video_id,
        sequence_dir=sequence_dir,
        metadata=metadata,
        alignment=alignment,
        epoch=epoch,
        wide_drop=wide_drop,
        wide_frame_times_s=clamped_to_epoch(wide_source_times[wide_first_kept:], epoch),
        ultrawide_drop=ultrawide_drop,
        ultrawide_frame_times_s=clamped_to_epoch(ultrawide_source_times[ultrawide_first_kept:], epoch),
        quarter_turns=quarter_turns,
        orientation_ambiguous=orientation_is_ambiguous,
        wide_intrinsics=wide_intrinsics,
        wide_resolution=wide_resolution,
        lowres_intrinsics=lowres_intrinsics,
        lowres_resolution=lowres_resolution,
        ultrawide_intrinsics=ultrawide_intrinsics,
        ultrawide_resolution=ultrawide_resolution,
        trajectory_sparse=rotate_trajectory(trajectory_sparse_unbaked, quarter_turns),
        pose_selection=pose_selection,
        extrinsics=extrinsics,
        rig_from_device=rig_from_device,
        imu=imu,
        distortions=decode_camera_distortions_from_packets(metadata_packets[10]),
        depth_paths=depth_paths,
        confidence_paths=sorted_timestamped_paths(sequence_dir / "confidence"),
    )
