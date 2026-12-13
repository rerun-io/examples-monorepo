"""One ARKitScenes capture read from its raw folder: clocks, orientation, calibration, poses and IMU, before any layer is written.

Moved from the per-sequence half of ``arkitscenes_download.ingest.cli.ingest_sequence`` (and ``ingest/depth.py``).
Image, depth, confidence, calibration and camera poses are orientation-baked: the frames are turned upright by the
gravity-measured quarter turns. IMU acceleration and gyro Scalars stay in the original device frame; the IMU node's
``rig_T_imu`` maps them into the baked rig frame.
"""

import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import pyarrow as pa
import rerun as rr
from arkitscenes_download.paths import DEPTH_METER
from jaxtyping import Float64, Int64, UInt16
from numpy import ndarray
from scipy.spatial.transform import Rotation
from simplecv.depth_video import codes_from_millimetres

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
    Intrinsics,
    Trajectory,
    baked_rig_from_device,
    intrinsics_from_texts,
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


def _zip_members(archive: zipfile.ZipFile, suffix: str) -> dict[str, str]:
    """File name -> member name of the ``suffix`` files of an asset zip, wrapped in ``<folder>/`` or not."""
    return {PurePosixPath(member).name: member for member in archive.namelist() if member.endswith(suffix) and not member.endswith("/")}


def list_asset(capture_dir: Path, folder: str, suffix: str) -> list[Path]:
    """The ``suffix`` files of one asset folder in timestamp order, as ``<capture_dir>/<folder>/<name>``.

    The folder may still be Apple's ``<folder>.zip``: a base-only rebuild never extracts it, and only the names (and the
    pincam values, ``asset_texts``) are read. An absent asset lists nothing.
    """
    directory: Path = capture_dir / folder
    if directory.is_dir():
        return sorted(directory.glob(f"*{suffix}"), key=timestamp_from_path)
    packed: Path = capture_dir / f"{folder}.zip"
    if not packed.is_file():
        return []
    with zipfile.ZipFile(packed) as archive:
        names: list[str] = list(_zip_members(archive, suffix))
    return sorted((directory / name for name in names), key=timestamp_from_path)


def asset_texts(capture_dir: Path, folder: str, paths: list[Path]) -> list[str]:
    """The text of each listed file (``list_asset``), from the folder or from the zip it is still packed in."""
    if (capture_dir / folder).is_dir():
        return [path.read_text() for path in paths]
    with zipfile.ZipFile(capture_dir / f"{folder}.zip") as archive:
        members: dict[str, str] = _zip_members(archive, "")
        return [archive.read(members[path.name]).decode() for path in paths]


def depth_codes(depth_mm: UInt16[ndarray, "*frames h w"]) -> UInt16[ndarray, "*frames h w"]:
    """ARKit millimetres as 10-bit codes at ``DEPTH_METER``, clamped at the last code."""
    return codes_from_millimetres(depth_mm, DEPTH_METER)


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
    """Inertial samples in the device frame: the gyro as recorded, the accelerometer as specific force."""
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
    depth_paths: list[Path] = list_asset(sequence_dir, "lowres_depth", ".png")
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
    lowres_pincams: list[Path] = list_asset(sequence_dir, "lowres_wide_intrinsics", ".pincam")
    lowres_intrinsics: Intrinsics = intrinsics_from_texts(lowres_pincams, asset_texts(sequence_dir, "lowres_wide_intrinsics", lowres_pincams))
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
    ultrawide_pincams: list[Path] = list_asset(sequence_dir, "ultrawide_intrinsics", ".pincam")
    ultrawide_intrinsics: Intrinsics = intrinsics_from_texts(ultrawide_pincams, asset_texts(sequence_dir, "ultrawide_intrinsics", ultrawide_pincams))
    wide_intrinsics, wide_resolution = rotate_intrinsics_sequence(wide_intrinsics, WIDE_RESOLUTION, quarter_turns)
    lowres_intrinsics, lowres_resolution = rotate_intrinsics_sequence(lowres_intrinsics, LOWRES_RESOLUTION, quarter_turns)
    ultrawide_intrinsics, ultrawide_resolution = rotate_intrinsics_sequence(ultrawide_intrinsics, ULTRAWIDE_RESOLUTION, quarter_turns)
    extrinsics: CameraExtrinsics = decode_ultrawide_extrinsics_from_packets(metadata_packets[5])
    baked_from_original: Rotation = Rotation.from_euler("z", -quarter_turns * np.pi / 2.0)
    baked_extrinsics_rotation: Rotation = baked_from_original * Rotation.from_quat(extrinsics.quaternion_xyzw) * baked_from_original.inv()
    extrinsics = CameraExtrinsics(baked_from_original.apply(extrinsics.translation_m), baked_extrinsics_rotation.as_quat())
    pose_selection: PoseSelection = select_pose_source(mov_path, trajectory_sparse_unbaked, metadata_packets[4])
    rig_from_device: Rotation = baked_rig_from_device(quarter_turns)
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
        confidence_paths=list_asset(sequence_dir, "confidence", ".png"),
    )
