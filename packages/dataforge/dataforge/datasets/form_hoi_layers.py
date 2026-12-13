"""FORM-HOI layer writers: base, derived floor, AV1 depth video and class-id segmentation masks."""

import functools
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.chunk as rrc
from jaxtyping import Bool, Float32, Float64, UInt8, UInt16
from numpy import ndarray
from rerun.experimental import Hdf5Reader
from simplecv import depth_video as dv
from simplecv.camera_parameters import PinholeParameters
from simplecv.rerun_log_utils import floor_mesh
from simplecv.segmentation_media import encode_segmentation_png, log_encoded_segmentation_images

from dataforge import logging_toolkit as lt
from dataforge import paths, schema, writing
from dataforge.datasets.base import DataforgeDataset
from dataforge.datasets.form_hoi_source import CLOCK_SOURCE, DEPTH_SCALE, SOURCE_REVISION, VIEWS, FormHoiCamera, FormHoiEpisode
from dataforge.identity import SequenceIdentity
from dataforge.layer_validation import LayerSpec, layer_problem
from dataforge.logging_toolkit import log_video_stream
from dataforge.video_encoding import AV1_GOP

QUALITY_PATH, GROUND_PATH, FLOOR_LAYER, FLOOR_PATH = "/world/gt/quality/failure", "/world/gt/ground_plane", "floor", "/world/gt/floor"
DEPTH_LAYER, DEPTH_CAM, MM_PER_CODE, MASK_BATCH_FRAMES, MASK_ENCODE_THREADS = paths.DEPTH_LAYER, 1, 10.0, 64, 8
DEPTH_METER: float = 1000.0 / MM_PER_CODE
MASK_CLASSES: dict[str, tuple[int, tuple[int, int, int]]] = {"human": (1, (60, 140, 255)), "object": (2, (255, 170, 40))}


def write_base(recording: rr.RecordingStream, episode: FormHoiEpisode, identity: SequenceIdentity) -> None:
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True, recording=recording)
    resolutions: list[str] = []
    for cam in episode.cameras:
        lt.log_rig_node(recording, cam.rig, reference=None, num_cameras=1, name=cam.name, kind="exo")
        lt.log_camera_node(recording, cam.rig, 0, cam.pinhole(), name=cam.name, kind="rgb", image_plane_distance=0.3)
        resolutions.append(lt.log_camera_source(recording, cam.rig, 0, name=cam.name, source_width=cam.width, source_height=cam.height, video_codec="h264", gop=AV1_GOP))
        if (samples := log_video_stream(recording, episode.video_path(cam.view), schema.video_path(cam.rig, 0), times_ns=episode.times_ns, frame_indices=episode.frame_indices, gop=AV1_GOP)) != episode.count:
            raise ValueError(f"{episode.sequence_id}/{cam.name}: {samples} video samples, expected {episode.count}")
    rr.log(GROUND_PATH, rr.AnyValues(plane=pa.array(episode.ground_plane.plane, type=pa.float64()), foot_plane_dist_median_m=episode.ground_plane.foot_plane_dist_stats.median), static=True, recording=recording)
    flagged: Float32[ndarray, "n"] = episode.failure_mask().astype(np.float32)
    rr.send_columns(QUALITY_PATH, indexes=[lt.time_column(episode.times_ns), lt.frame_index_column(episode.frame_indices)], columns=rr.Scalars.columns(scalars=flagged), recording=recording)
    segs, meta = episode.failure_segments, episode.metadata
    rr.log(QUALITY_PATH, rr.AnyValues(segment_ids=pa.array([s.id for s in segs], type=pa.string()), categories=pa.array([s.failure_category for s in segs], type=pa.string()), reasons=pa.array([s.reason for s in segs], type=pa.string()), start_frames=pa.array([s.start_frame for s in segs], type=pa.int64()), end_frames=pa.array([s.end_frame for s in segs], type=pa.int64())), static=True, recording=recording)
    writing.send_capture_properties(recording, identity, num_frames=episode.count, num_cameras=len(episode.cameras), source_revision=SOURCE_REVISION, clock_source=CLOCK_SOURCE, source_resolution=pa.array(resolutions), task=meta.action_desc)
    recording.send_property("episode", rr.AnyValues(object_id=meta.object.id, object_prompt=meta.object.prompt, person_id=meta.person.id, rig_name=meta.rig_name, calibration=meta.calib_seq_name, record_datetime=meta.record_datetime or "", failure_segments=len(segs), failure_frames=int(flagged.sum()), valid_object_poses=int(episode.pose_valid.sum())))


def floor_inputs(base: Path) -> tuple[tuple[float, float, float, float], Float64[ndarray, "n 3"]]:
    cams, vals = [schema.cam_path(rig, 0) for rig in range(len(VIEWS))], {}
    for ch in rrc.RrdReader(base).store().stream().filter(is_static=True, content=[GROUND_PATH, *cams]).to_chunks():
        b = ch.to_record_batch()
        for col in ("plane", "Transform3D:mat3x3", "Transform3D:translation"):
            if col in b.schema.names:
                vals[(ch.entity_path, col)] = np.asarray(b.column(col).to_pylist()[0], dtype=np.float64).reshape(-1)
    if (GROUND_PATH, "plane") not in vals or any((c, k) not in vals for c in cams for k in ("Transform3D:mat3x3", "Transform3D:translation")):
        raise ValueError(f"{base}: missing static plane or camera transforms")
    # log_camera_node logs cam_from_world; Rerun stores mat3x3 column-major, so reshape(3, 3) is cam_R_world.T.
    a, b_c, c_c, d = vals[(GROUND_PATH, "plane")].tolist()
    return (a, b_c, c_c, d), np.stack([-vals[(c, "Transform3D:mat3x3")].reshape(3, 3) @ vals[(c, "Transform3D:translation")] for c in cams])


FLOOR_SPEC: LayerSpec = LayerSpec(
    static_components={FLOOR_PATH: ("Mesh3D:vertex_positions", "Mesh3D:triangle_indices")},
    require_temporal=False,
)


def write_floor(recording: rr.RecordingStream, base: Path) -> None:
    rr.log(FLOOR_PATH, floor_mesh(*floor_inputs(base)), static=True, recording=recording)


def floor_layer_problem(target: Path, *, recording_id: str) -> str | None:
    """Return a reason ``target`` is not a valid floor layer for ``recording_id``, or None when valid."""
    return layer_problem(target, recording_id=recording_id, spec=FLOOR_SPEC)


def publish_floor(dataset: DataforgeDataset, identity: SequenceIdentity, base: Path, target: Path) -> bool:
    """Write ``floor`` exclusively from ``base``; return False if a valid concurrent write beat us."""
    try:
        with dataset.layer_recording(identity, FLOOR_LAYER, target, exclusive=True) as rec:
            write_floor(rec, base)
    except FileExistsError:
        if (problem := floor_layer_problem(target, recording_id=identity.recording_id)) is not None:
            raise RuntimeError(f"{target}: concurrent write left invalid {FLOOR_LAYER} ({problem})") from None
        return False
    return True


@functools.cache
def code_lut() -> UInt16[ndarray, "65536"]:
    with np.errstate(divide="ignore"):
        lut: UInt16[ndarray, "65536"] = dv.codes_from_meters((65535.0 / np.arange(65536, dtype=np.float64) - 1.0).reshape(1, -1), DEPTH_METER).reshape(-1)
    lut.flags.writeable = False
    return lut


def depth_m_from_pixels(pixels: UInt16[ndarray, "h w"]) -> Float32[ndarray, "h w"]:
    with np.errstate(divide="ignore"):
        depth: Float32[ndarray, "h w"] = np.float32(65535.0) / pixels.astype(np.float32) - np.float32(1.0)
    depth[pixels == 0] = np.nan
    return depth


def depth_codes(pixels: UInt16[ndarray, "h w"]) -> UInt16[ndarray, "h w"]: return np.take(code_lut(), pixels)
def source_step_mm(depth_m: float) -> float: return (depth_m + 1.0) ** 2 / 65535.0 * 1000.0
def depth_camera(camera: FormHoiCamera) -> PinholeParameters: return camera.pinhole(scale=DEPTH_SCALE, name=f"{camera.name}_depth")


def iter_depth_pixels(path: Path, *, expected_shape: tuple[int, int] | None = None) -> Iterator[UInt16[ndarray, "h w"]]:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type, stream.thread_count = "AUTO", 4
        for frame in container.decode(stream):
            if frame.format.name != "gray16le":
                raise ValueError(f"{path}: depth frames are {frame.format.name}, not gray16le")
            pixels: UInt16[ndarray, "h w"] = frame.to_ndarray()
            if expected_shape is not None and pixels.shape != expected_shape:
                raise ValueError(f"{path}: depth frame shape {pixels.shape}, expected {expected_shape}")
            yield pixels


def check_sidecar(episode: FormHoiEpisode, camera: FormHoiCamera) -> None:
    path, parts = episode.depth_sidecar_path(camera.view), []
    for chunk in Hdf5Reader(path).stream(ignore_datasets=["/keyframe_indices"]).drop(content="/__hdf5_properties/**").to_chunks():
        col = chunk.to_record_batch().column("frame_pts").flatten()
        if col.null_count or not (pa.types.is_integer(col.type) or pa.types.is_floating(col.type)):
            raise ValueError(f"{path}: frame_pts must be non-null numeric")
        parts.append(col.to_numpy(zero_copy_only=False))
    raw = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    if raw.shape != (episode.count,) or (np.issubdtype(raw.dtype, np.floating) and not (np.isfinite(raw).all() and np.array_equal(raw, np.trunc(raw)))) or ((raw < 0) | (raw > 10**12)).any():
        raise ValueError(f"{path}: invalid/fractional/out-of-bounds frame_pts for {episode.count} frames")
    if np.abs(raw.astype(np.int64) * 1_000_000 - episode.times_ns).max(initial=0) > 1_000_000:
        raise ValueError(f"{path}: frame_pts differ from i / 30 s by more than 1 ms")


def write_depth_layer(recording: rr.RecordingStream, episode: FormHoiEpisode) -> int:
    total = 0
    for cam in episode.cameras:
        check_sidecar(episode, cam)
        lt.log_camera_node(recording, cam.rig, DEPTH_CAM, depth_camera(cam), name=f"{cam.name}_depth", kind="depth", image_plane_distance=0.2)
        batches = ([depth_codes(p) for p in b] for b in batched(iter_depth_pixels(episode.depth_video_path(cam.view), expected_shape=(cam.height // DEPTH_SCALE, cam.width // DEPTH_SCALE)), dv.DEPTH_ENCODE_FRAMES))
        written = dv.log_depth_batches(recording, schema.depth_path(cam.rig, DEPTH_CAM), batches, times_ns=episode.times_ns, frame_indices=episode.frame_indices, meter=DEPTH_METER, color_reference=schema.video_path(cam.rig, 0), depth_range=(0.0, 8.0 * DEPTH_METER), scratch=paths.work_root())
        if written != episode.count:
            raise ValueError(f"{episode.sequence_id}/{cam.name}: {written} depth frames, expected {episode.count}")
        total += written
    recording.send_property(DEPTH_LAYER, rr.AnyValues(decode="depth_m = 65535 / pixel - 1; pixel 0 = no depth", decode_source="github.com/AlexWUrobot/v2d-track1 reconstruction/modules/v2d_common/datatypes.py @ 04fba1fa", decode_status="verified on smoke (floor, cross-camera, body and object mesh)", num_frames=total, mm_per_code=MM_PER_CODE, range_m=pa.array([[MM_PER_CODE / 1000.0, dv.CODE_MAX / DEPTH_METER]], type=pa.list_(pa.float64())), source_step_mm_at_2m=source_step_mm(2.0), source_step_mm_at_8m=source_step_mm(8.0), value=f"z-depth along each view's optical axis, {MM_PER_CODE:g} mm per code; 0 is no depth; saturated at {dv.CODE_MAX / DEPTH_METER:.2f} m"))
    return total


def _check_mask_hdf5_shape(path: Path, size_wh: tuple[int, int]) -> None:
    found: tuple[int, int] | None = None
    for ch in Hdf5Reader(path).stream(entity_path_prefix="/mask").filter(content=["/mask/__hdf5_properties/**"]).to_chunks():
        b = ch.to_record_batch()
        if "width" in b.schema.names and "height" in b.schema.names:
            found = (int(b.column("width").to_pylist()[0][0]), int(b.column("height").to_pylist()[0][0]))
    if found is None or found != size_wh:
        raise ValueError(f"{path}: HDF5 mask {'missing width/height' if found is None else f'dimensions {found} disagree with camera {size_wh}'}")


def mask_frames(path: Path, size_wh: tuple[int, int]) -> Iterator[Bool[ndarray, "h w"]]:
    _check_mask_hdf5_shape(path, size_wh)
    w, h = size_wh
    for ch in Hdf5Reader(path).stream(entity_path_prefix="/mask").drop(content="/mask/__hdf5_properties/**"):
        frames = ch.to_record_batch().column("frames")
        flat = frames.values.values.to_numpy(zero_copy_only=False)
        if flat.size != len(frames) * h * w:
            raise ValueError(f"{path}: mask chunk has {flat.size} pixels for {len(frames)} frames of {h}x{w}")
        yield from (flat.reshape(len(frames), h, w) >= 128)


def class_ids(human: Bool[ndarray, "h w"], obj: Bool[ndarray, "h w"]) -> UInt8[ndarray, "h w"]: return np.where(obj, MASK_CLASSES["object"][0], np.where(human, MASK_CLASSES["human"][0], 0)).astype(np.uint8)
def masks_entity(camera: FormHoiCamera) -> str: return schema.segmentation_path(camera.rig, 0)


def write_masks_layer(recording: rr.RecordingStream, episode: FormHoiEpisode) -> int:
    context = rr.AnnotationContext([rr.AnnotationInfo(id=0, label="background", color=(0, 0, 0, 0)), *(rr.AnnotationInfo(id=cid, label=k, color=col) for k, (cid, col) in MASK_CLASSES.items())])
    total = 0
    with ThreadPoolExecutor(max_workers=MASK_ENCODE_THREADS) as pool:
        for cam in episode.cameras:
            entity, size, written = masks_entity(cam), (cam.width, cam.height), 0
            recording.log(entity, context, static=True)
            for batch in batched(zip(mask_frames(episode.human_mask_path(cam.view), size), mask_frames(episode.object_mask_path(cam.view), size), strict=True), MASK_BATCH_FRAMES):
                rows = slice(written, written + len(batch))
                if rows.stop > episode.count:
                    raise ValueError(f"{episode.sequence_id}: {cam.view} has more than {episode.count} mask frames")
                log_encoded_segmentation_images(recording, entity, list(pool.map(encode_segmentation_png, [class_ids(h, o) for h, o in batch])), indexes=[lt.time_column(episode.times_ns[rows]), lt.frame_index_column(episode.frame_indices[rows])])
                written = rows.stop
            if written != episode.count:
                raise ValueError(f"{episode.sequence_id}: {cam.view} has {written} mask frames, expected {episode.count}")
            total += written
    recording.send_property(paths.MASKS_LAYER, rr.AnyValues(encoding="EncodedSegmentationImage: indexed PNG of class ids at the source's full 1536x1152, lossless; 0 background, 1 human, 2 object (object where both source masks are set); labels in the AnnotationContext", kinds=pa.array([list(MASK_CLASSES)], type=pa.list_(pa.string())), num_frames=total))
    return total
