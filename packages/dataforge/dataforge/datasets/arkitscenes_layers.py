"""ARKitScenes layer writers: ``base`` (rig, cameras, poses, IMU), ``video_wide``/``video_ultrawide`` (``write_video``), ``depth``
(the ARKit depth camera) and ``gt`` (mesh, boxes).

Moved from the layer half of ``arkitscenes_download.ingest.cli.ingest_sequence``; entity paths follow exoego:v2.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun as rr
from arkitscenes_download import paths as contract
from arkitscenes_download.paths import DEPTH_METER, DEPTH_RANGE_CODES, ArkitDepthConfidence
from jaxtyping import Float64, Int64, UInt8, UInt16
from numpy import ndarray
from PIL import Image
from simplecv.depth_video import encode_depth_av1, log_depth_video
from simplecv.rerun_custom_types import CameraDistortion as RerunCameraDistortion
from simplecv.rig import CameraKind

from dataforge import paths, schema, writing
from dataforge.clocks import nearest_framesets
from dataforge.datasets.arkitscenes_clock import clamped_to_epoch, path_timestamps
from dataforge.datasets.arkitscenes_distortion import PerFrameFit, per_frame_coefficients
from dataforge.datasets.arkitscenes_gt import log_boxes, log_env_mesh
from dataforge.datasets.arkitscenes_metadata import CameraDistortion
from dataforge.datasets.arkitscenes_mov import AV1_CQ, VideoSamples, prepare_video_track
from dataforge.datasets.arkitscenes_rig import (
    Intrinsics,
    Trajectory,
    interpolate_sky_angles,
    resample_trajectory,
    rotate_pixels,
    rotate_resolution,
    rotate_trajectory,
    sky_angles,
)
from dataforge.datasets.arkitscenes_source import (
    ULTRAWIDE_RESOLUTION,
    WIDE_RESOLUTION,
    Capture,
    depth_codes,
    times_ns,
)
from dataforge.identity import SequenceIdentity
from dataforge.logging_toolkit import (
    IDENTITY_TRANSFORM,
    ImuChannel,
    annotation_context,
    frame_index_column,
    log_camera_source,
    log_imu,
    log_pose_track,
    log_rig_node,
    log_video_stream,
    time_column,
)
from dataforge.timing import SequenceTimer
from dataforge.video_encoding import AV1_GOP, encode_concurrently

RIG: int = 0
"""The iPad: the one rig, moving."""
WIDE: int = 0
"""``cam_00``: the wide camera, the rig's reference."""
ULTRAWIDE: int = 1
"""``cam_01``: the ultrawide camera."""
DEPTH_CAM: int = 2
"""``cam_02``: the ARKit low-res depth camera (``kind = "depth"``, exoego §4), on the wide camera's frame."""
IMU: int = 0
"""``imu_00``: CoreMotion accelerometer, gyroscope and attitude."""
NUM_VIDEO_CAMERAS: int = 2
"""Cameras with video (``num_cameras`` counts these only, exoego §4)."""
VIDEO_LAYERS: dict[int, str] = dict(zip((WIDE, ULTRAWIDE), contract.VIDEO_LAYERS, strict=True))
"""Camera -> the layer of its video (``arkitscenes_download.paths.VIDEO_LAYERS``), at the camera's ``pinhole/video`` path:
video is most of the bytes and rarely changes, so rewrites of the base's metadata don't move it."""
IMAGE_PLANE_DISTANCE: float = 0.1
"""Frustum length in metres: a room-scale capture."""
CONFIDENCE: str = f"/{contract.CONFIDENCE}"
"""The ARKit confidence maps (a SegmentationImage; the layouts drop its plane from the 3D views)."""
DECODE_THREADS: int = 8
"""PNG-decoding threads for depth and confidence."""
CONFIDENCE_CHUNK_FRAMES: int = 1000
"""Confidence images per ``send_columns`` call (49 KB each)."""
CLOCK_SOURCE: str = "ARKit uptime: MOV PTS + per-camera offset recovered from mebx timestamps; video_time 0 = first instant both cameras have a frame"
"""``property:capture:clock_source``."""
SOURCE_REVISION: str = "ARKitScenes v1 raw (docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1)"
"""``property:capture:source_revision``."""
BASE_CONVERT_VERSION: str = "3"
"""``property:convert:version`` of the base: 3 stores the accelerometer as specific force and the nominal ``rig_T_imu``
(2 stored CoreMotion's sign and a mount fitted to it, turned about 180 degrees)."""


def log_breathing_camera_node(
    recording: rr.RecordingStream,
    cam: int,
    *,
    name: str,
    kind: CameraKind,
    rig_T_cam: rr.Transform3D,
    intrinsics: Intrinsics,
    resolution: tuple[int, int],
    epoch: float,
    wide_ns: Int64[ndarray, "w"],
    quarter_turns: int,
    extrinsics_source: str | None = None,
) -> None:
    """One camera node whose K changes per frame (exoego §6.2): ``name``/``kind`` and ``rig_T_cam`` static, ``Pinhole:image_plane_distance``
    static and ``Pinhole:image_from_camera`` with ``Pinhole:resolution`` per row, from the epoch onward, on ``video_time`` and
    on ``frame_index`` (the nearest wide frame of ``wide_ns``, as the videos: ARKit writes one K per frame, 0.25 ms apart).

    ``logging_toolkit.log_camera_node`` logs the whole Pinhole static, which would shadow the per-frame K. As there, the
    optional keys are named and a None one is left off: ``image_rotation_cw_deg`` is the clockwise turn of frames baked by
    ``quarter_turns`` counter-clockwise (absent when unturned). Twin to merge into a per-frame-K ``logging_toolkit`` helper:
    ``mamma_syn.write_bedlam_base`` logs its zoom camera the same way.
    """
    rr.log(
        schema.cam_path(RIG, cam),
        rr.AnyValues(
            drop_untyped_nones=True,
            name=name,
            kind=kind,
            image_rotation_cw_deg=(-90 * quarter_turns) % 360 or None,
            extrinsics_source=extrinsics_source,
        ),
        rig_T_cam,
        static=True,
        recording=recording,
    )
    pinhole: str = schema.pinhole_path(RIG, cam)
    # Only the frustum depth is static: a static resolution would make the entity a pinhole on every timeline, also those
    # without K rows (preview_time), where the viewer then warns "missing transform" (minimal repro, 2026-12-07).
    rr.log(pinhole, rr.Pinhole.from_fields(image_plane_distance=IMAGE_PLANE_DISTANCE), static=True, recording=recording)
    keep: np.ndarray = intrinsics.timestamps >= epoch
    rows_ns: Int64[ndarray, "k"] = times_ns(clamped_to_epoch(intrinsics.timestamps[keep], epoch), epoch)
    rr.send_columns(
        pinhole,
        indexes=[time_column(rows_ns), rr.TimeColumn(schema.FRAME_INDEX, sequence=nearest_framesets(wide_ns, rows_ns))],
        # The resolution rides on every row: the 0.44 viewer resolves a pinhole from its temporal rows, and one whose rows
        # carry only image_from_camera draws no frustum and no image ("Invalid pinhole resolution", 2026-12-07).
        columns=rr.Pinhole.columns(image_from_camera=intrinsics.matrices[keep], resolution=[resolution] * int(keep.sum())),
        recording=recording,
    )


def log_distortions(
    recording: rr.RecordingStream,
    distortions: list[CameraDistortion],
    cameras: dict[str, tuple[Intrinsics, tuple[int, int]]],
    quarter_turns: int,
    epoch: float,
    wide_ns: Int64[ndarray, "w"],
) -> None:
    """Log the standard fit of Apple's calibration and the framing metadata needed by rectification.

    ``cameras`` maps a camera name to its baked pinhole sequence and resolution; the rows kept are those
    ``log_breathing_camera_node`` logs (at or after the epoch, on ``video_time`` and ``frame_index``). Each row is paired with the Apple sample nearest in time and
    gets coefficients that match that sample's field (``per_frame_coefficients``). A camera whose rows all come out equal
    (the ultrawide) logs one static value.
    """
    camera_paths: dict[str, str] = {"wide": schema.pinhole_path(RIG, WIDE), "ultrawide": schema.pinhole_path(RIG, ULTRAWIDE)}
    for distortion in distortions:
        dimensions_wh: tuple[int, int] = tuple(int(value) for value in distortion.reference_dimensions_wh)  # type: ignore[assignment]
        baked_dimensions_wh: tuple[int, int] = rotate_resolution(dimensions_wh, quarter_turns)
        path: str = camera_paths[distortion.camera_name]
        intrinsics, resolution = cameras[distortion.camera_name]
        keep: np.ndarray = intrinsics.timestamps >= epoch
        if not np.any(keep):
            raise ValueError(f"{distortion.camera_name} has no pinhole calibration at or after the shared epoch")
        logged_matrices: np.ndarray = intrinsics.matrices[keep]
        logged_timestamps: np.ndarray = intrinsics.timestamps[keep]
        # Both clocks are ARKit uptime: pair every logged pinhole row with the Apple sample nearest in time.
        sample_times: np.ndarray = distortion.timestamps
        if np.any(np.diff(sample_times) < 0.0):
            raise ValueError(f"{distortion.camera_name}: Apple calibration samples are not in time order")
        nearest: np.ndarray = np.searchsorted((sample_times[1:] + sample_times[:-1]) / 2.0, logged_timestamps)  # midpoints split the samples
        centers_n2: np.ndarray = rotate_pixels(distortion.centers_xy[nearest], dimensions_wh, quarter_turns)
        per_frame: PerFrameFit = per_frame_coefficients(logged_matrices, distortion.coefficients[nearest], centers_n2, baked_dimensions_wh, resolution)
        # simplecv's 14-term brown_conrady layout: the 8 OpenCV terms, then thin-prism and tilt terms the fit leaves at zero.
        coefficient_rows: np.ndarray = np.pad(per_frame.coefficients_n8, ((0, 0), (0, 6))).astype(np.float32)
        standard_components: RerunCameraDistortion = RerunCameraDistortion(model="brown_conrady", coefficients=coefficient_rows[0])
        if np.all(per_frame.coefficients_n8 == per_frame.coefficients_n8[0]):
            recording.log(path, standard_components, static=True)
        else:
            model_batch, coefficients_batch = standard_components.as_component_batches()  # no inverse coefficients in this fit
            recording.log(path, [model_batch], static=True)
            # One list-valued instance per row: the same Arrow type as the static form (AnyBatchValue.column would flatten it).
            descriptor: rr.ComponentDescriptor = coefficients_batch.component_descriptor()
            rows = rr.AnyBatchValue(descriptor, pa.array(coefficient_rows.tolist(), type=pa.list_(pa.float32())))
            rows_ns: Int64[ndarray, "k"] = times_ns(clamped_to_epoch(logged_timestamps, epoch), epoch)
            rr.send_columns(
                path,
                indexes=[time_column(rows_ns), rr.TimeColumn(schema.FRAME_INDEX, sequence=nearest_framesets(wide_ns, rows_ns))],
                columns=rr.ComponentColumnList([rr.ComponentColumn(descriptor, rows)]),
                recording=recording,
            )
        recording.log(
            path,
            rr.AnyValues(distortion_center_xy=centers_n2[0].tolist(), reference_dimensions_wh=list(baked_dimensions_wh)),
            static=True,
        )
        print(
            f"Distortion fit {distortion.camera_name}: model=brown_conrady center=pinhole_principal_point rows={len(logged_matrices)} "
            f"refits={per_frame.refits} max_error={per_frame.max_error_px:.4f}px"
        )


@dataclass(frozen=True, slots=True)
class CaptureVideos:
    """Both MOV tracks transcoded to AV1 (in the caller's work directory); their frame times are ``read_capture``'s."""

    wide: VideoSamples
    """The wide track."""
    ultrawide: VideoSamples
    """The ultrawide track."""


def transcode_videos(capture: Capture, work: Path, timer: SequenceTimer) -> CaptureVideos:
    """Each MOV track to AV1, rotated upright, its pre-epoch leading frames dropped (the encoder opens on a keyframe).

    Raises:
        ValueError: If a video keeps other frames than ``read_capture`` counted, or a track's times do not increase.
    """
    with timer.stage("transcode"):
        wide, ultrawide = encode_concurrently(
            [
                partial(prepare_video_track, capture.mov_path, 0, work / "wide.mp4", capture.quarter_turns, capture.wide_drop),
                partial(prepare_video_track, capture.mov_path, 2, work / "ultrawide.mp4", capture.quarter_turns, capture.ultrawide_drop),
            ]
        )
    print(f"{capture.video_id} transcode: wide {wide.transcode_seconds:.1f}s, ultrawide {ultrawide.transcode_seconds:.1f}s")
    for name, video, offset_s, frame_times_s in (
        ("wide", wide, capture.alignment.offset_seconds, capture.wide_frame_times_s),
        ("ultrawide", ultrawide, capture.alignment.ultrawide_offset_seconds, capture.ultrawide_frame_times_s),
    ):
        if not np.array_equal(clamped_to_epoch(video.frame_pts_s + offset_s, capture.epoch), frame_times_s):
            raise ValueError(f"{capture.video_id}: the {name} video keeps other frames than read_capture counted")
        if not np.all(np.diff(frame_times_s) > 0.0):
            raise ValueError(f"{capture.video_id} {name}: clock-aligned frame times are not strictly increasing")
    return CaptureVideos(wide, ultrawide)


def write_video(recording: rr.RecordingStream, capture: Capture, videos: CaptureVideos, cam: int) -> None:
    """One camera's AV1 video (layer ``VIDEO_LAYERS[cam]``) at its base path, on ``video_time`` and ``frame_index``."""
    video, frame_times_s = (videos.wide, capture.wide_frame_times_s) if cam == WIDE else (videos.ultrawide, capture.ultrawide_frame_times_s)
    wide_ns: Int64[ndarray, "w"] = times_ns(capture.wide_frame_times_s, capture.epoch)
    frame_ns: Int64[ndarray, "n"] = times_ns(frame_times_s, capture.epoch)
    log_video_stream(recording, video.path, schema.video_path(RIG, cam), times_ns=frame_ns, frame_indices=nearest_framesets(wide_ns, frame_ns))


def write_base(recording: rr.RecordingStream, capture: Capture, identity: SequenceIdentity, timer: SequenceTimer) -> None:
    """Rig, both cameras (calibration, per-frame distortion, source and codec notes), the 60 Hz pose track, IMU and the
    capture properties; the videos are their own layers (``write_video``)."""
    epoch: float = capture.epoch
    recording.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, annotation_context(), static=True)
    log_rig_node(recording, RIG, reference=schema.CAM0_REFERENCE, num_cameras=NUM_VIDEO_CAMERAS, name="iPad Pro", kind="ego")
    wide_times_s: Float64[ndarray, "w"] = capture.wide_frame_times_s
    ultrawide_times_s: Float64[ndarray, "u"] = capture.ultrawide_frame_times_s
    wide_ns: Int64[ndarray, "w"] = times_ns(wide_times_s, epoch)
    resolutions: list[str] = []
    cameras: tuple[tuple[int, str, Intrinsics, tuple[int, int], tuple[int, int], rr.Transform3D], ...] = (
        (WIDE, "wide", capture.wide_intrinsics, capture.wide_resolution, WIDE_RESOLUTION, IDENTITY_TRANSFORM),
        (
            ULTRAWIDE,
            "ultrawide",
            capture.ultrawide_intrinsics,
            capture.ultrawide_resolution,
            ULTRAWIDE_RESOLUTION,
            rr.Transform3D(translation=capture.extrinsics.translation_m, quaternion=rr.Quaternion(xyzw=capture.extrinsics.quaternion_xyzw)),
        ),
    )
    for cam, name, intrinsics, resolution, source_resolution, rig_T_cam in cameras:
        log_breathing_camera_node(
            recording,
            cam,
            name=name,
            kind="rgb",
            rig_T_cam=rig_T_cam,
            intrinsics=intrinsics,
            resolution=resolution,
            epoch=epoch,
            wide_ns=wide_ns,
            quarter_turns=capture.quarter_turns,
            extrinsics_source="mebx" if cam == ULTRAWIDE else None,
        )
        resolutions.append(
            log_camera_source(
                recording, RIG, cam, name=name, source_width=source_resolution[0], source_height=source_resolution[1], video_codec="av1", cq=AV1_CQ, gop=AV1_GOP
            )
        )
    pose: Trajectory = rotate_trajectory(resample_trajectory(capture.pose_selection.trajectory, wide_times_s), capture.quarter_turns)
    before: int = int(np.count_nonzero(wide_times_s < capture.pose_selection.trajectory.timestamps[0]))
    after: int = int(np.count_nonzero(wide_times_s > capture.pose_selection.trajectory.timestamps[-1]))
    print(f"{capture.video_id} pose coverage: source={capture.pose_selection.source} before={before} after={after}")
    log_pose_track(
        recording,
        schema.rig_path(RIG),
        times_ns=wide_ns,
        translations_xyz=pose.translation,
        quaternions_xyzw=pose.quaternion_xyzw,
        frame_indices=np.arange(len(wide_ns), dtype=np.int64),
    )
    for cam, angle_times_s, angles in (
        (WIDE, wide_times_s, sky_angles(pose.quaternion_xyzw)),
        (ULTRAWIDE, ultrawide_times_s, interpolate_sky_angles(capture.trajectory_sparse, ultrawide_times_s)),
    ):
        rr.send_columns(
            f"{schema.pinhole_path(RIG, cam)}/sky_angle_rad",
            indexes=[time_column(times_ns(angle_times_s, epoch))],
            columns=rr.Scalars.columns(scalars=angles),
            recording=recording,
        )
    with timer.stage("distortion"):
        log_distortions(
            recording,
            capture.distortions,
            {"wide": (capture.wide_intrinsics, capture.wide_resolution), "ultrawide": (capture.ultrawide_intrinsics, capture.ultrawide_resolution)},
            capture.quarter_turns,
            epoch,
            wide_ns,
        )
    write_imu(recording, capture)
    metadata = capture.metadata
    writing.send_capture_properties(
        recording,
        identity,
        BASE_CONVERT_VERSION,
        num_cameras=NUM_VIDEO_CAMERAS,
        num_frames=len(wide_ns),
        video_id=capture.video_id,
        visit_id=None if metadata.visit_id.strip().upper() in ("", "NA") else int(float(metadata.visit_id)),
        split=metadata.fold,
        orientation="portrait" if capture.portrait else "landscape",
        orientation_quarter_turns_ccw=int(capture.quarter_turns),
        pose_source=capture.pose_selection.source,
        uptime_epoch_seconds=float(epoch),
        source_revision=SOURCE_REVISION,
        clock_source=CLOCK_SOURCE,
        source_resolution=pa.array(resolutions),
    )
    recording.send_property(
        "quality",
        rr.AnyValues(pose_fit_translation_rms_m=float(capture.pose_selection.translation_rms_m), orientation_ambiguous=bool(capture.orientation_ambiguous)),
    )
    recording.send_property("faro", rr.AnyValues(has_scans=bool(metadata.has_laser_scanner_point_clouds)))


def write_imu(recording: rr.RecordingStream, capture: Capture) -> None:
    """Accelerometer (specific force) and gyroscope in the device frame (``rig_T_imu`` maps them into the baked rig frame), and CoreMotion attitude."""
    imu = capture.imu
    epoch: float = capture.epoch

    def channel(timestamps: Float64[ndarray, "n"], values: Float64[ndarray, "n 3"]) -> ImuChannel:
        keep: np.ndarray = timestamps >= epoch
        return ImuChannel(times_ns=times_ns(timestamps[keep], epoch), values_xyz=values[keep])

    log_imu(
        recording,
        RIG,
        IMU,
        name="imu",
        gyro=channel(imu.gyro_timestamps, imu.gyro_rads),
        accel=channel(imu.accel_timestamps, imu.accel_ms2),
        rig_T_imu=rr.Transform3D(quaternion=rr.Quaternion(xyzw=capture.rig_from_device.as_quat())),
    )
    recording.log(
        schema.imu_path(RIG, IMU),
        rr.AnyValues(
            values_frame="CoreMotion device; entity transform maps values into baked rig frame",
            accel_convention="specific force: CoreMotion acceleration negated, +9.81 m/s^2 up at rest",
        ),
        static=True,
    )
    motion_keep: np.ndarray = imu.motion_timestamps >= epoch
    rr.send_columns(
        f"{schema.imu_path(RIG, IMU)}/motion/attitude",
        indexes=[time_column(times_ns(imu.motion_timestamps[motion_keep], epoch))],
        columns=rr.Scalars.columns(scalars=imu.attitude_xyzw[motion_keep]),
        recording=recording,
    )


def read_depth_codes(item: tuple[Path, int]) -> UInt16[ndarray, "h w"]:
    """One raw depth PNG (uint16 millimetres), orientation-baked, as depth-video codes."""
    asset, quarter_turns = item
    with Image.open(asset) as image:
        depth_hw: UInt16[ndarray, "h w"] = np.asarray(image, dtype=np.uint16)
    return np.ascontiguousarray(depth_codes(np.rot90(depth_hw, quarter_turns)))


def read_confidence(item: tuple[Path, int]) -> UInt8[ndarray, "h w"]:
    """One raw confidence PNG (``ArkitDepthConfidence`` labels), orientation-baked."""
    asset, quarter_turns = item
    with Image.open(asset) as image:
        labels_hw: UInt8[ndarray, "h w"] = np.asarray(image, dtype=np.uint8)
    return np.ascontiguousarray(np.rot90(labels_hw, quarter_turns))


def kept_after_epoch(paths: list[Path], epoch: float) -> tuple[list[Path], Float64[ndarray, "n"]]:
    """The timestamped assets at or after the epoch and their times, the first snapped onto the epoch."""
    all_times: Float64[ndarray, "m"] = path_timestamps(paths)
    keep: np.ndarray = all_times >= epoch
    return [path for path, kept in zip(paths, keep, strict=True) if kept], clamped_to_epoch(all_times[keep], epoch)


def write_depth(recording: rr.RecordingStream, capture: Capture) -> None:
    """The ARKit depth camera ``cam_02``: its calibration, the depth maps as a 10-bit AV1 ``DepthVideoStream`` and the
    confidence maps as a ``SegmentationImage``.

    Depth is codes at ``DEPTH_METER`` (6 mm), clamped at the last code; the 3D cloud takes its colour from the wide video.
    ``frame_index`` is the nearest wide video frame.
    """
    epoch: float = capture.epoch
    wide_ns: Int64[ndarray, "w"] = times_ns(capture.wide_frame_times_s, epoch)
    log_breathing_camera_node(
        recording,
        DEPTH_CAM,
        name="depth",
        kind="depth",
        rig_T_cam=IDENTITY_TRANSFORM,
        intrinsics=capture.lowres_intrinsics,
        resolution=capture.lowres_resolution,
        epoch=epoch,
        wide_ns=wide_ns,
        quarter_turns=capture.quarter_turns,
    )
    depth_paths, depth_times_s = kept_after_epoch(capture.depth_paths, epoch)
    depth_ns: Int64[ndarray, "d"] = times_ns(depth_times_s, epoch)
    with ThreadPoolExecutor(max_workers=DECODE_THREADS) as pool:
        codes: list[UInt16[ndarray, "h w"]] = list(pool.map(read_depth_codes, [(path, capture.quarter_turns) for path in depth_paths]))
    log_depth_video(
        recording,
        schema.depth_path(RIG, DEPTH_CAM),
        encode_depth_av1(codes, scratch=paths.work_root()),
        times_ns=depth_ns,
        frame_indices=nearest_framesets(wide_ns, depth_ns),
        meter=DEPTH_METER,
        color_reference=schema.video_path(RIG, WIDE),
        depth_range=DEPTH_RANGE_CODES,
    )
    recording.log(
        CONFIDENCE,
        rr.AnnotationContext(
            [
                rr.AnnotationInfo(id=ArkitDepthConfidence.LOW, label="low", color=(255, 0, 0)),
                rr.AnnotationInfo(id=ArkitDepthConfidence.MEDIUM, label="medium", color=(255, 255, 0)),
                rr.AnnotationInfo(id=ArkitDepthConfidence.HIGH, label="high", color=(0, 255, 0)),
            ]
        ),
        static=True,
    )
    confidence_paths, confidence_times_s = kept_after_epoch(capture.confidence_paths, epoch)
    confidence_ns: Int64[ndarray, "c"] = times_ns(confidence_times_s, epoch)
    with ThreadPoolExecutor(max_workers=DECODE_THREADS) as pool:
        for start in range(0, len(confidence_paths), CONFIDENCE_CHUNK_FRAMES):
            rows: slice = slice(start, start + CONFIDENCE_CHUNK_FRAMES)
            labels: list[UInt8[ndarray, "h w"]] = list(pool.map(read_confidence, [(path, capture.quarter_turns) for path in confidence_paths[rows]]))
            # Raw buffers carry no shape: without an explicit ImageFormat column the viewer cannot interpret the pixels.
            formats: list[rr.components.ImageFormat] = [
                rr.components.ImageFormat(width=label.shape[1], height=label.shape[0], channel_datatype=rr.encodings.ChannelDatatype.U8) for label in labels
            ]
            rr.send_columns(
                CONFIDENCE,
                indexes=[time_column(confidence_ns[rows]), frame_index_column(nearest_framesets(wide_ns, confidence_ns[rows]))],
                columns=rr.SegmentationImage.columns(buffer=[label.tobytes() for label in labels], format=formats),
                recording=recording,
            )


def write_gt(recording: rr.RecordingStream, capture: Capture) -> None:
    """The ARKit mesh at ``/world/gt/env_mesh`` and the 3DOD boxes at ``/world/gt/boxes`` (exoego §17)."""
    vertices: int = log_env_mesh(recording, capture.sequence_dir, capture.video_id)
    boxes: int = log_boxes(recording, capture.sequence_dir, capture.video_id)
    print(f"{capture.video_id} gt: mesh {vertices} vertices, {boxes} boxes")
