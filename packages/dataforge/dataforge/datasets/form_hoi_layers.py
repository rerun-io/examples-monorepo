"""FORM-HOI layer writers: base, derived floor, AV1 depth video and palette-PNG masks."""

import functools
from collections.abc import Iterator
from itertools import batched
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.chunk as rrc
from jaxtyping import Bool, Float32, Float64, Int64, UInt16
from numpy import ndarray
from rerun.experimental import Hdf5Reader
from simplecv import depth_video as dv
from simplecv.camera_parameters import PinholeParameters
from simplecv.rerun_log_utils import floor_mesh

from dataforge import logging_toolkit as lt
from dataforge import paths, schema, writing
from dataforge.clocks import frame_times
from dataforge.datasets.form_hoi_source import CLOCK_SOURCE, DEPTH_SCALE, FRAME_RATE, SOURCE_REVISION, VIEWS, FormHoiCamera, FormHoiEpisode
from dataforge.identity import SequenceIdentity
from dataforge.logging_toolkit import log_video_stream
from dataforge.masks import MASK_OPACITY, palette_png
from dataforge.video_encoding import AV1_GOP

QUALITY_PATH, GROUND_PATH, FLOOR_LAYER, FLOOR_PATH = "/world/gt/quality/failure", "/world/gt/ground_plane", "floor", "/world/gt/floor"
DEPTH_LAYER, DEPTH_CAM, MASKS_LAYER = paths.DEPTH_LAYER, 1, paths.MASKS_LAYER
MM_PER_CODE: float = 10.0  # codes reach 10.23 m, past the farthest floor (~9.55 m)
DEPTH_METER: float = 1000.0 / MM_PER_CODE
MASK_KINDS: dict[str, tuple[tuple[int, int, int], float]] = {"human": ((60, 140, 255), 10.0), "object": ((255, 170, 40), 11.0)}


_PROP_TYPES: dict[type, pa.DataType] = {bool: pa.bool_(), int: pa.int64(), float: pa.float64(), str: pa.string()}


def _typed_props(recording: rr.RecordingStream, group: str, **items: str | int | float | pa.Array) -> None:
    """Send explicit Arrow-typed recording properties (immune to Rerun's process-global AnyBatchValue inference)."""
    typed: dict[str, pa.Array] = {k: v if isinstance(v, pa.Array) else pa.array([v], type=_PROP_TYPES[type(v)]) for k, v in items.items()}
    recording.send_property(group, rr.AnyValues(**typed))


def write_base(recording: rr.RecordingStream, episode: FormHoiEpisode, identity: SequenceIdentity) -> None:
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True, recording=recording)
    resolutions: list[str] = []
    for cam in episode.cameras:
        lt.log_rig_node(recording, cam.rig, reference=None, num_cameras=1, name=cam.name, kind="exo")
        lt.log_camera_node(recording, cam.rig, 0, cam.pinhole(), name=cam.name, kind="rgb", image_plane_distance=0.3)
        resolutions.append(lt.log_camera_source(recording, cam.rig, 0, name=cam.name, source_width=cam.width, source_height=cam.height, video_codec="h264", gop=AV1_GOP))
        samples: int = log_video_stream(recording, episode.video_path(cam.view), schema.video_path(cam.rig, 0), times_ns=episode.times_ns, frame_indices=episode.frame_indices, gop=AV1_GOP)
        if samples != episode.count:
            raise ValueError(f"{episode.sequence_id}/{cam.name}: {samples} video samples, expected {episode.count}")
    rr.log(GROUND_PATH, rr.AnyValues(plane=pa.array(episode.ground_plane.plane, type=pa.float64()), foot_plane_dist_median_m=episode.ground_plane.foot_plane_dist_stats.median), static=True, recording=recording)
    flagged: Float32[ndarray, "n"] = episode.failure_mask().astype(np.float32)
    rr.send_columns(QUALITY_PATH, indexes=[lt.time_column(episode.times_ns), lt.frame_index_column(episode.frame_indices)], columns=rr.Scalars.columns(scalars=flagged), recording=recording)
    segs, meta = episode.failure_segments, episode.metadata
    rr.log(
        QUALITY_PATH,
        rr.AnyValues(
            segment_ids=pa.array([s.id for s in segs], type=pa.string()),
            categories=pa.array([s.failure_category for s in segs], type=pa.string()),
            reasons=pa.array([s.reason for s in segs], type=pa.string()),
            start_frames=pa.array([s.start_frame for s in segs], type=pa.int64()),
            end_frames=pa.array([s.end_frame for s in segs], type=pa.int64()),
        ),
        static=True, recording=recording,
    )
    writing.send_capture_properties(
        recording, identity, num_frames=episode.count, num_cameras=len(episode.cameras),
        source_revision=SOURCE_REVISION, clock_source=CLOCK_SOURCE, source_resolution=pa.array(resolutions), task=meta.action_desc,
    )
    _typed_props(
        recording, "episode", object_id=meta.object.id, object_prompt=meta.object.prompt, person_id=meta.person.id,
        rig_name=meta.rig_name, calibration=meta.calib_seq_name, record_datetime=meta.record_datetime or "",
        failure_segments=len(segs), failure_frames=int(flagged.sum()), valid_object_poses=int(episode.pose_valid.sum()),
    )


def floor_inputs(base: Path) -> tuple[tuple[float, float, float, float], Float64[ndarray, "n 3"]]:
    cams: list[str] = [schema.cam_path(rig, 0) for rig in range(len(VIEWS))]
    vals: dict[tuple[str, str], Float64[ndarray, "k"]] = {}
    for chunk in rrc.RrdReader(base).store().stream().filter(is_static=True, content=[GROUND_PATH, *cams]).to_chunks():
        batch: pa.RecordBatch = chunk.to_record_batch()
        for col in ("plane", "Transform3D:mat3x3", "Transform3D:translation"):
            if col in batch.schema.names:
                vals[(chunk.entity_path, col)] = np.asarray(batch.column(col).to_pylist()[0], dtype=np.float64).reshape(-1)
    if (GROUND_PATH, "plane") not in vals:
        raise ValueError(f"{base}: no static plane at {GROUND_PATH}")
    centres: list[Float64[ndarray, "3"]] = []
    for cam in cams:
        if (cam, "Transform3D:mat3x3") not in vals or (cam, "Transform3D:translation") not in vals:
            raise ValueError(f"{base}: no static transform at {cam}")
        # log_camera_node logs cam_from_world; Rerun stores mat3x3 column-major, so reshape(3, 3) is already cam_R_world.T.
        centres.append(-vals[(cam, "Transform3D:mat3x3")].reshape(3, 3) @ vals[(cam, "Transform3D:translation")])
    a, b, c, d = vals[(GROUND_PATH, "plane")].tolist()
    return (a, b, c, d), np.stack(centres)


def write_floor(recording: rr.RecordingStream, base: Path) -> None:
    plane, centres = floor_inputs(base)
    rr.log(FLOOR_PATH, floor_mesh(plane, centres), static=True, recording=recording)


def floor_layer_problem(target: Path, *, recording_id: str) -> str | None:
    """Return a reason ``target`` is not a valid floor layer for ``recording_id``, or None when valid."""
    if not target.is_file() or target.stat().st_size == 0:
        return "no file"
    try:
        reader = rrc.RrdReader(target)
        recs = reader.recordings()
        if not recs or recs[0].recording_id != recording_id:
            return f"wrong recording_id {recs[0].recording_id if recs else None!r}, expected {recording_id!r}"
        cols: set[str] = set()
        for chunk in reader.store().stream().filter(is_static=True, content=[FLOOR_PATH]).to_chunks():
            cols.update(chunk.to_record_batch().schema.names)
        missing: list[str] = [c for c in ("Mesh3D:vertex_positions", "Mesh3D:triangle_indices") if c not in cols]
        if missing:
            return f"missing static floor components {missing}"
    except (OSError, RuntimeError, ValueError) as error:
        return f"unreadable floor rrd ({error})"
    return None


@functools.cache
def code_lut() -> UInt16[ndarray, "65536"]:
    with np.errstate(divide="ignore"):
        meters: Float64[ndarray, "1 65536"] = (65535.0 / np.arange(65536, dtype=np.float64) - 1.0).reshape(1, -1)
        lut: UInt16[ndarray, "65536"] = dv.codes_from_meters(meters, DEPTH_METER).reshape(-1)
    lut.flags.writeable = False
    return lut


def depth_m_from_pixels(pixels: UInt16[ndarray, "h w"]) -> Float32[ndarray, "h w"]:
    with np.errstate(divide="ignore"):
        depth: Float32[ndarray, "h w"] = np.float32(65535.0) / pixels.astype(np.float32) - np.float32(1.0)
    depth[pixels == 0] = np.nan
    return depth


def depth_codes(pixels: UInt16[ndarray, "h w"]) -> UInt16[ndarray, "h w"]:
    return np.take(code_lut(), pixels)


def source_step_mm(depth_m: float) -> float:
    return (depth_m + 1.0) ** 2 / 65535.0 * 1000.0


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
    path: Path = episode.depth_sidecar_path(camera.view)
    stream = Hdf5Reader(path).stream(ignore_datasets=["/keyframe_indices"]).drop(content="/__hdf5_properties/**")
    parts: list[ndarray] = []
    for chunk in stream.to_chunks():
        col: pa.Array = chunk.to_record_batch().column("frame_pts").flatten()
        if col.null_count or not (pa.types.is_integer(col.type) or pa.types.is_floating(col.type)):
            raise ValueError(f"{path}: frame_pts must be non-null numeric, got {col.type} with {col.null_count} nulls")
        parts.append(col.to_numpy(zero_copy_only=False))
    raw: ndarray = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    if raw.shape != (episode.count,):
        raise ValueError(f"{path}: {raw.size} frame_pts for {episode.count} frames")
    if np.issubdtype(raw.dtype, np.floating) and not (np.isfinite(raw).all() and np.array_equal(raw, np.trunc(raw))):
        raise ValueError(f"{path}: frame_pts contains non-finite or fractional timestamps")
    if ((raw < 0) | (raw > 10**12)).any():
        raise ValueError(f"{path}: frame_pts out of valid millisecond bounds [0, 1e12]")
    pts_ms: Int64[ndarray, "n"] = raw.astype(np.int64)
    if np.abs(pts_ms * 1_000_000 - episode.times_ns).max(initial=0) > 1_000_000:
        raise ValueError(f"{path}: frame_pts differ from i / 30 s by more than 1 ms")


def depth_camera(camera: FormHoiCamera) -> PinholeParameters:
    return camera.pinhole(scale=DEPTH_SCALE, name=f"{camera.name}_depth")


def write_depth_layer(recording: rr.RecordingStream, episode: FormHoiEpisode) -> int:
    total: int = 0
    for cam in episode.cameras:
        check_sidecar(episode, cam)
        lt.log_camera_node(recording, cam.rig, DEPTH_CAM, depth_camera(cam), name=f"{cam.name}_depth", kind="depth", image_plane_distance=0.2)
        expected_hw: tuple[int, int] = (cam.height // DEPTH_SCALE, cam.width // DEPTH_SCALE)
        pixel_batches = batched(iter_depth_pixels(episode.depth_video_path(cam.view), expected_shape=expected_hw), dv.DEPTH_ENCODE_FRAMES)
        batches = ([depth_codes(p) for p in batch] for batch in pixel_batches)
        written: int = 0
        for rows, samples in dv.encode_depth_batches(batches, qp=dv.DEPTH_QP, gop=dv.DEPTH_GOP, scratch=paths.work_root()):
            if rows.stop > episode.count:
                raise ValueError(f"{episode.sequence_id}/{cam.name}: the depth MKV holds more than {episode.count} frames")
            dv.log_depth_video(
                recording, schema.depth_path(cam.rig, DEPTH_CAM), samples, times_ns=episode.times_ns[rows],
                frame_indices=episode.frame_indices[rows], meter=DEPTH_METER, color_reference=schema.video_path(cam.rig, 0),
                chunk_frames=dv.DEPTH_CHUNK_FRAMES, depth_range=(0.0, 8.0 * DEPTH_METER), with_static=rows.start == 0,
            )
            written = rows.stop
        if written != episode.count:
            raise ValueError(f"{episode.sequence_id}/{cam.name}: {written} depth frames, expected {episode.count}")
        total += written
    _typed_props(
        recording, DEPTH_LAYER, decode="depth_m = 65535 / pixel - 1; pixel 0 = no depth",
        decode_source="github.com/AlexWUrobot/v2d-track1 reconstruction/modules/v2d_common/datatypes.py @ 04fba1fa",
        decode_status="verified on smoke (floor, cross-camera, body and object mesh)",
        decode_checks=(
            "smoke segments, median mm per view front/back/left/right: floor plane 2.7/11.5/5.2/46.7 (hook frame 0); "
            "object mesh at its pose 5.9/8.5/8.7/9.4 (hook) and 12.6/9.1/27.6/6.7 (trash can); SOMA body signed "
            "-9.5/-3.0/-3.8/-3.3 (hook); static background vs the other three clouds along the ray +3..+19 (back), "
            "0..-3 (left), -9..-13 (right, about 3 cm across the ray, cause open)"
        ),
        num_frames=total, mm_per_code=MM_PER_CODE,
        range_m=pa.array([[MM_PER_CODE / 1000.0, dv.CODE_MAX / DEPTH_METER]], type=pa.list_(pa.float64())),
        source_step_mm_at_2m=source_step_mm(2.0), source_step_mm_at_8m=source_step_mm(8.0),
        value=(
            f"z-depth along each view's optical axis, {MM_PER_CODE:g} mm per code at every depth; 0 is no depth; "
            f"depth at or beyond {dv.CODE_MAX / DEPTH_METER:.2f} m is stored as the top code (saturated)"
        ),
    )
    return total


def _check_mask_hdf5_shape(path: Path, size_wh: tuple[int, int]) -> None:
    props = Hdf5Reader(path).stream(entity_path_prefix="/mask").filter(content=["/mask/__hdf5_properties/**"]).to_chunks()
    found: tuple[int, int] | None = None
    for chunk in props:
        batch: pa.RecordBatch = chunk.to_record_batch()
        if "width" in batch.schema.names and "height" in batch.schema.names:
            found = (int(batch.column("width").to_pylist()[0][0]), int(batch.column("height").to_pylist()[0][0]))
    if found is None:
        raise ValueError(f"{path}: HDF5 mask is missing width/height properties")
    if found != size_wh:
        raise ValueError(f"{path}: HDF5 mask dimensions {found} disagree with camera {size_wh}")


def png_column(frames: pa.Array, *, size: tuple[int, int], colour: tuple[int, int, int]) -> pa.Array:
    w, h = size
    blobs: list[bytes] = []
    for i in range(len(frames)):
        flat = frames[i].values.to_numpy(zero_copy_only=False)
        if flat.size != h * w:
            raise ValueError(f"mask frame {i} has {flat.size} pixels, expected {h}x{w}")
        blobs.append(palette_png(flat.reshape(h, w), size, colour))
    return pa.array([np.frombuffer(b, dtype=np.uint8) for b in blobs], type=pa.list_(pa.uint8()))


def retime(chunk: rrc.Chunk) -> list[rrc.Chunk]:
    batch: pa.RecordBatch = chunk.to_record_batch()
    index: int = batch.schema.get_field_index("row_index")
    if index < 0:
        raise ValueError(f"{chunk.entity_path}: mask chunk is missing row_index")
    frames: Int64[ndarray, "n"] = np.asarray(batch.column(index), dtype=np.int64)
    batch = batch.set_column(index, lt.FRAME_INDEX_FIELD, pa.array(frames, type=pa.int64()))
    batch = batch.add_column(index, lt.VIDEO_TIME_FIELD, pa.array(frame_times(frames, FRAME_RATE), type=pa.duration("ns")))
    return rrc.Chunk.from_record_batch(batch)


def mask_frames(path: Path, size_wh: tuple[int, int]) -> Iterator[Bool[ndarray, "h w"]]:
    _check_mask_hdf5_shape(path, size_wh)
    w, h = size_wh
    for chunk in Hdf5Reader(path).stream(entity_path_prefix="/mask").drop(content="/mask/__hdf5_properties/**"):
        frames: pa.ListArray = chunk.to_record_batch().column("frames")
        flat = frames.values.values.to_numpy(zero_copy_only=False)
        if flat.size != len(frames) * h * w:
            raise ValueError(f"{path}: mask chunk has {flat.size} pixels for {len(frames)} frames of {h}x{w}")
        yield from (flat.reshape(len(frames), h, w) >= 128)


def mask_stream(episode: FormHoiEpisode, camera: FormHoiCamera, kind: str) -> rrc.LazyChunkStream:
    path: Path = episode.human_mask_path(camera.view) if kind == "human" else episode.object_mask_path(camera.view)
    size: tuple[int, int] = (camera.width, camera.height)
    _check_mask_hdf5_shape(path, size)
    entity: str = f"{schema.segmentation_path(camera.rig, 0)}/{kind}"
    colour, _ = MASK_KINDS[kind]
    lens = rrc.DeriveLens("frames").to_component(
        rr.EncodedImage.descriptor_blob(), rrc.Selector(".").pipe(lambda f: png_column(f, size=size, colour=colour)), cast_to="auto"
    )
    stream = Hdf5Reader(path).stream(entity_path_prefix=entity).drop(content=f"{entity}/__hdf5_properties/**")
    return stream.lenses(lens, output_mode="drop_unmatched").flat_map(retime)


def write_masks_layer(recording: rr.RecordingStream, episode: FormHoiEpisode) -> int:
    for cam in episode.cameras:
        for kind, (_, draw_order) in MASK_KINDS.items():
            img = rr.EncodedImage.from_fields(media_type="image/png", opacity=MASK_OPACITY, draw_order=draw_order)
            rr.log(f"{schema.segmentation_path(cam.rig, 0)}/{kind}", img, static=True, recording=recording)
    store = rrc.LazyChunkStream.merge(*(mask_stream(episode, cam, kind) for cam in episode.cameras for kind in MASK_KINDS)).collect()
    seen: dict[str, list[Int64[ndarray, "k"]]] = {}
    for chunk in store.stream().to_chunks():
        seen.setdefault(chunk.entity_path, []).append(chunk.to_record_batch().column("frame_index").to_numpy(zero_copy_only=False))
    if len(seen) != len(episode.cameras) * len(MASK_KINDS) or any(
        not np.array_equal(np.sort(np.concatenate(parts)), episode.frame_indices) for parts in seen.values()
    ):
        counts: dict[str, int] = {k: int(sum(len(p) for p in v)) for k, v in seen.items()}
        raise ValueError(f"{episode.sequence_id}: mask frame coverage mismatch {counts}, expected 0..{episode.count - 1} for each entity")
    rr.send_chunks(store, recording=recording)
    total: int = len(seen) * episode.count
    _typed_props(
        recording, MASKS_LAYER,
        encoding="palette PNG at the source's full 1536x1152, lossless: index 1 = inside (source 255), index 0 = background (source 0, drawn transparent)",
        kinds=pa.array([list(MASK_KINDS)], type=pa.list_(pa.string())), num_frames=total,
    )
    return total
