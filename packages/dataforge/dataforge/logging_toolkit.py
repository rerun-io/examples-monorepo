"""exoego:v2 writers + video remux: the taps every dataforge converter reuses.

These taps live together because every dataset needs them *identically* and each
one hides an invariant that is easy to break silently: the rig node's honest key
set, the ``Mp4Reader`` → ``send_chunks`` pass-through (which must not mint fresh
row ids), and the IMU/magnetometer nodes' mandatory static ``rig_T_sensor``.

The encoder that produces the mp4 these writers remux lives next door in
``dataforge.video_encoding`` and is re-exported here, so a converter that
encodes an image sequence and then logs it has one import to make.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.chunk as rrc
from jaxtyping import Bool, Float32, Float64, Int64, UInt8
from numpy import ndarray
from simplecv.camera_parameters import Fisheye62Parameters, PinholeParameters
from simplecv.catalog_video import CatalogVideo, catalog_codec, catalog_keyframes, packet_views
from simplecv.catalog_video_codec import CatalogCodecName
from simplecv.data.skeleton.coco133_layers import COCO133_ROI_COLORS, COCO133_ROI_LABELS, Coco133RoiLayer
from simplecv.data.skeleton.coco_133 import COCO_133_ID2NAME, COCO_133_LINKS
from simplecv.rerun_log_utils import log_pinhole
from simplecv.rerun_walk_path import path_indices, send_trail
from simplecv.rig import CameraKind, PeerSensorKind

from dataforge import schema
from dataforge.audio import AudioTrack, read_audio_track
from dataforge.video_encoding import FFMPEG_ENV
from dataforge.video_encoding import (
    RAW_PIXEL_FORMATS as RAW_PIXEL_FORMATS,
)
from dataforge.video_encoding import (
    FrameKind as FrameKind,
)
from dataforge.video_encoding import (
    FrameSource as FrameSource,
)
from dataforge.video_encoding import (
    encode_frames_to_mp4 as encode_frames_to_mp4,
)
from dataforge.video_encoding import (
    mp4_frame_count as mp4_frame_count,
)
from dataforge.video_encoding import (
    require_av1_nvenc as require_av1_nvenc,
)
from dataforge.video_encoding import (
    resolve_ffmpeg as resolve_ffmpeg,
)

VIDEO_CODEC_COMPONENT: str = "VideoStream:codec"
"""The static codec column of a ``VideoStream``."""
VIDEO_SAMPLE_COMPONENT: str = "VideoStream:sample"
"""Component that marks an ``Mp4Reader`` chunk as carrying samples, not keyframe flags."""

VIDEO_KEYFRAME_COMPONENT: str = "VideoStream:is_keyframe"
"""Component of the trailing chunk that flags which samples are keyframes."""

VideoChunkKind: TypeAlias = Literal["codec", "sample", "keyframe"]
"""What one chunk out of an ``Mp4Reader`` stream is, by the components it carries."""

IDENTITY_TRANSFORM: rr.Transform3D = rr.Transform3D(translation=[0.0, 0.0, 0.0], mat3x3=np.eye(3, dtype=np.float32))
"""Explicit identity pose; an argument-less ``Transform3D`` logs no components at all."""


def classify_video_chunk(record_batch: pa.RecordBatch) -> VideoChunkKind:
    """Name one ``Mp4Reader`` chunk by its component set, or refuse to guess.

    ``Mp4Reader`` emits three shapes and the retiming tap treats each one
    differently, so which is which is decided here rather than by an ``else``
    that would silently absorb a fourth shape a later reader adds: a static
    ``codec`` chunk carrying no index at all, the per-GOP ``sample`` chunks whose
    index *is* the presentation clock, and one trailing ``keyframe`` chunk
    indexed on the same timeline but holding one row per keyframe rather than per
    sample.

    Args:
        record_batch: One chunk's batch, whose ``rerun:*`` schema metadata still
            carries the entity path an unrecognized shape is reported against.

    Returns:
        Which of the three shapes this batch is.

    Raises:
        ValueError: The batch is indexed on ``video_time`` but carries neither a
            sample nor a keyframe column, so retiming it would be a guess.
    """
    names: list[str] = list(record_batch.schema.names)
    if schema.TIMELINE not in names:
        return "codec"
    if VIDEO_SAMPLE_COMPONENT in names:
        return "sample"
    if VIDEO_KEYFRAME_COMPONENT in names:
        return "keyframe"
    metadata: dict[bytes, bytes] = record_batch.schema.metadata or {}
    entity_path: str = metadata.get(b"rerun:entity_path", b"<unknown entity>").decode(errors="replace")
    raise ValueError(
        f"{entity_path}: an Mp4Reader chunk indexed on {schema.TIMELINE} carries neither {VIDEO_SAMPLE_COMPONENT} "
        f"nor {VIDEO_KEYFRAME_COMPONENT}, only {names}; the reader's chunk shapes changed and retiming it would be a guess"
    )


def read_video_stream(store: rrc.LazyStore, entity: str) -> CatalogVideo:
    """The ``VideoStream`` at ``entity`` as simplecv's ``CatalogVideo``: zero-copy packet views (``packet_views``) with
    their ``video_time`` stamps (int64 ns) and keyframe flags, in time order, and the codec.

    Chunks are told apart by ``classify_video_chunk`` (the ``Mp4Reader`` shapes ``log_video_stream`` writes, keyframe
    flags in their own chunk, so matched by stamp). Read from the chunks rather than a dataframe query, which holds
    about twice the samples in memory (6.4 GB against 2.7 GB for a two-lens 1920 px base of 17 minutes).

    Raises:
        ValueError: If the entity holds no samples or no codec, or two samples share a stamp.
    """
    codec: CatalogCodecName | None = None
    times: list[Int64[ndarray, " c"]] = []
    samples: list[UInt8[ndarray, " b"]] = []
    keyframe_times: list[Int64[ndarray, " f"]] = []
    for chunk in store.stream().filter(content=[entity]).to_chunks():
        if chunk.entity_path != entity:
            continue
        batch: pa.RecordBatch = chunk.to_record_batch()
        kind: VideoChunkKind = classify_video_chunk(batch)
        if kind == "codec":
            codec = catalog_codec(pa.chunked_array([batch.column(VIDEO_CODEC_COMPONENT)]), entity)
            continue
        stamps: Int64[ndarray, " c"] = batch.column(schema.TIMELINE).cast(pa.int64()).to_numpy()
        if kind == "sample":
            times.append(stamps)
            samples += packet_views(pa.chunked_array([batch.column(VIDEO_SAMPLE_COMPONENT)]))
        if VIDEO_KEYFRAME_COMPONENT in batch.schema.names:  # its own chunk (Mp4Reader) or beside the samples
            flags: Bool[ndarray, " c"] = np.asarray(catalog_keyframes(pa.chunked_array([batch.column(VIDEO_KEYFRAME_COMPONENT)])), dtype=np.bool_)
            keyframe_times.append(stamps[flags])
    if not samples or codec is None:
        raise ValueError(f"{entity} holds no VideoStream samples or no codec")
    all_times: Int64[ndarray, " n"] = np.concatenate(times)
    order: Int64[ndarray, " n"] = np.argsort(all_times, kind="stable")
    times_ns: Int64[ndarray, " n"] = all_times[order]
    if np.any(np.diff(times_ns) <= 0):
        raise ValueError(f"{entity}: expected samples with strictly increasing stamps")
    keyframes: Bool[ndarray, " n"] = np.isin(times_ns, np.concatenate(keyframe_times)) if keyframe_times else np.zeros(times_ns.size, dtype=np.bool_)
    return CatalogVideo(times=times_ns, samples=[samples[k] for k in order.tolist()], keyframes=keyframes.tolist(), codec=codec)


def time_column(times_ns: Int64[ndarray, "n_samples"]) -> rr.TimeColumn:
    """The ``video_time`` index column for one stream's sample times.

    ``view`` rather than ``astype``: ``timedelta64[ns]`` and ``int64`` share a
    layout, so the column reinterprets the caller's array instead of copying a
    1 kHz stream's worth of stamps. That only holds for ``int64``, hence the
    dtype check — a float clock would be reinterpreted as nonsense nanoseconds.

    Args:
        times_ns: Sample times on the ``video_time`` clock, in nanoseconds.

    Returns:
        The index column every ``send_columns`` call in this package passes.
    """
    assert times_ns.dtype == np.int64, f"video_time is an int64 nanosecond clock, got {times_ns.dtype}"
    return rr.TimeColumn(schema.TIMELINE, duration=times_ns.view("timedelta64[ns]"))


def capture_column(times_ns: Int64[ndarray, "n_samples"]) -> rr.TimeColumn:
    """Build the as-cut duration index from Int64[ndarray, 'n_samples'] nanoseconds."""
    assert times_ns.dtype == np.int64, f"capture_time is an int64 nanosecond clock, got {times_ns.dtype}"
    return rr.TimeColumn(schema.CAPTURE_TIMELINE, duration=times_ns.view("timedelta64[ns]"))


def frame_index_column(indices: Int64[ndarray, "n"]) -> rr.TimeColumn:
    """Sequence timeline holding the upstream frame indices (Int64[ndarray, 'n'])."""
    return rr.TimeColumn(schema.FRAME_INDEX, sequence=indices)


def index_field(column: rr.TimeColumn, name: str) -> pa.Field:
    """The Arrow field Rerun gives the index ``name`` of ``column``: what a chunk map adding a timeline must use."""
    return rrc.Chunk.from_columns("/", indexes=[column], columns=rr.Scalars.columns(scalars=[0.0])).to_record_batch().schema.field(name)


FRAME_INDEX_FIELD: pa.Field = index_field(frame_index_column(np.array([0], dtype=np.int64)), schema.FRAME_INDEX)
VIDEO_TIME_FIELD: pa.Field = index_field(time_column(np.array([0], dtype=np.int64)), schema.TIMELINE)
CAPTURE_TIME_FIELD: pa.Field = index_field(capture_column(np.array([0], dtype=np.int64)), schema.CAPTURE_TIMELINE)


def log_rig_node(
    recording: rr.RecordingStream,
    rig: int,
    *,
    reference: str | None,
    num_cameras: int,
    name: str | None = None,
    kind: str | None = None,
) -> None:
    """Tag one ``/world/rig_NN`` node with the static metadata exoego:v2 requires.

    Deliberately NO static ``Transform3D`` on the rig node: per exoego:v2 a
    world-anchored rig carries no transform, and a static one would permanently
    shadow the temporal ``world_T_rig`` a slam/pose layer stacks on the same
    entity (verified: static components shadow temporal ones per component,
    silently).

    Args:
        recording: Destination recording stream.
        rig: Rig index; the node is ``schema.rig_path(rig)``.
        reference: Id of the sensor child whose frame the rig frame coincides
            with — usually ``schema.CAM0_REFERENCE`` (``"cam_00"``), but an inertially-referenced rig names
            its ``imu_MM`` instead. ``None`` omits the key: a static world-anchored
            rig with no sensor at its origin (exoego:v2 §4).
        num_cameras: Number of cameras actually logged under this rig.
        name: Optional human device label (``"robocap"``, ``"oak"``, an iPhone name).
        kind: Optional device role (``"exo"`` / ``"ego"`` / ``"quest"``).
    """
    # AnyValues omits a None-valued kwarg while its key is still untyped, so name/kind
    # simply stay off the node when a dataset has nothing meaningful to say. The registry
    # is process-global: once any recording types the key, later Nones arrive as nulls.
    rr.log(
        schema.rig_path(rig),
        rr.AnyValues(schema_version=schema.EXOEGO_SCHEMA_VERSION, reference=reference, num_cameras=num_cameras, name=name, kind=kind),
        static=True,
        recording=recording,
    )


def log_video_stream(
    recording: rr.RecordingStream,
    video_path: Path,
    entity_path: str,
    *,
    shift_ns: int = 0,
    capture_time: bool = False,
    times_ns: Int64[ndarray, "n_samples"] | None = None,
    frame_indices: Int64[ndarray, "n"] | None = None,
    gop: int | None = None,
) -> int:
    """Remux one mp4 as a ``VideoStream``, optionally retimed, and count its samples.

    Packs complete GoPs near 2 MiB using bounded optimizer windows.

    Five invariants ride along, in the order they bite:

    1. ``Mp4Reader`` emits one **static** codec chunk that carries no index; it
       must pass through untouched (its ``timeline_names`` is empty).
    2. ``send_chunks`` drives the lazy stream to completion, so ``sample_count``
       is final on return — anything short of a fully-consuming terminal would
       silently leave it at 0.
    3. ``Chunk.from_record_batch`` is called **bare**: the batch's ``rerun:*``
       metadata already carries index and entity path, and passing either
       override forces fresh row/chunk ids.
    4. Raw sample PTS is wall clock only when ``shift_ns == 0``. A non-zero
       shift means the file's PTS are offsets from a capture epoch, and the
       ``video_time`` column is rewritten to the absolute clock.
    5. Not every indexed chunk is a sample: after the per-GOP ``VideoStream:sample``
       chunks the reader emits one trailing ``VideoStream:is_keyframe`` chunk,
       indexed on the same timeline, with one row per keyframe. Only the sample
       chunks count toward ``sample_count`` and consume ``times_ns``; the keyframe
       chunk is retimed by looking its PTS up among the samples already seen.
       ``classify_video_chunk`` names each shape from its components and refuses
       an unrecognized one, so a reader that grows a fourth shape fails loudly
       instead of having it silently retimed as a keyframe chunk.

    ``shift_ns`` and ``times_ns`` answer different questions and cannot be
    combined: a shift means "the file's own PTS are right, the origin is not",
    while ``times_ns`` means "the file's PTS are a nominal-rate fiction" — which
    is the case for any mp4 this package encoded from an image sequence, where
    the real capture times live in a separate timestamp file.

    Args:
        recording: Destination recording stream.
        video_path: mp4 to remux, with GPU transcoding when B-frames require it.
        entity_path: ``.../pinhole/video`` entity to log under.
        capture_time: Duplicate the final video_time index as the immutable as-cut clock.
        shift_ns: Nanoseconds added to every indexed chunk's ``video_time``.
        times_ns: Exact ``video_time`` per sample, in presentation order; must
            hold one value per sample in the file.
        frame_indices: Optional Int64[ndarray, "n"] source indices; requires times_ns.
        gop: Keyframe interval of the re-encode a B-frame source forces; None keeps the source's own. A long source GOP
            (FORM-HOI's 250 frames) makes every seek decode that many frames before the view updates. No effect on a remux.

    Returns:
        Number of video samples written.

    Raises:
        ValueError: If both retiming modes are given, or if ``times_ns`` does not
            have exactly one value per sample in the mp4.
    """
    if times_ns is not None and shift_ns != 0:
        raise ValueError("shift_ns and times_ns are mutually exclusive: a per-sample clock is not an offset from the file's own")
    if frame_indices is not None and (times_ns is None or frame_indices.size != times_ns.size):
        raise ValueError("frame_indices requires times_ns with the same number of samples")
    sample_count: int = 0
    # Original PTS of every sample chunk seen so far. The trailing keyframe chunk
    # concatenates them once, rather than paying for a per-sample dict on a
    # stream that can run to millions of frames.
    seen_pts_ns: list[Int64[ndarray, "n_rows"]] = []

    def retimed(
        record_batch: pa.RecordBatch, index: int, values_ns: Int64[ndarray, "n_rows"], positions: Int64[ndarray, "n_rows"]
    ) -> list[rrc.Chunk]:
        """Same batch, same row ids, new index values (still a ``duration("ns")``)."""
        column: pa.Array = pa.array(values_ns, type=pa.duration("ns"))
        updated: pa.RecordBatch = record_batch.set_column(index, record_batch.schema.field(index), column)
        if frame_indices is not None:
            updated = updated.add_column(index + 1, FRAME_INDEX_FIELD, pa.array(frame_indices[positions], type=pa.int64()))
        return rrc.Chunk.from_record_batch(updated)  # invariant 3

    def tap(chunk: rrc.Chunk) -> list[rrc.Chunk]:
        nonlocal sample_count
        record_batch: pa.RecordBatch = chunk.to_record_batch()
        kind: VideoChunkKind = classify_video_chunk(record_batch)  # invariant 5
        if kind == "codec":
            return [chunk]  # invariant 1: the static codec chunk carries no index
        index: int = record_batch.schema.get_field_index(schema.TIMELINE)
        if kind == "sample":
            sample_count += record_batch.num_rows
        if times_ns is None:
            # invariant 4: the file's own PTS are the clock, so a plain remux never
            # reads the index out at all and a shift only adds a constant to it.
            if shift_ns == 0:
                return [chunk]
            updated: pa.RecordBatch = record_batch.set_column(
                index,
                record_batch.schema.field(index),
                pa.array(np.asarray(record_batch.column(index).cast(pa.int64())) + shift_ns, type=pa.duration("ns")),
            )
            return rrc.Chunk.from_record_batch(updated)

        original_ns: Int64[ndarray, "n_rows"] = np.asarray(record_batch.column(index).cast(pa.int64()))
        if kind == "sample":
            if sample_count > times_ns.size:
                raise ValueError(f"{video_path.name} has more samples than the {times_ns.size} timestamps given")
            replacement: Int64[ndarray, "n_rows"] = times_ns[sample_count - record_batch.num_rows : sample_count]
            seen_pts_ns.append(original_ns)
            return retimed(record_batch, index, replacement, np.arange(sample_count - record_batch.num_rows, sample_count, dtype=np.int64))

        # The trailing keyframe chunk. ``-bf 0`` forbids reordering, so the samples'
        # PTS are one ascending array and a single searchsorted places every keyframe
        # among them; comparing what it landed on is what catches a reader that
        # started emitting the keyframes before their samples.
        if not seen_pts_ns:
            raise ValueError(f"{video_path.name}: a keyframe chunk arrived before any sample; the reader's chunk order changed")
        sample_pts_ns: Int64[ndarray, "n_samples"] = np.concatenate(seen_pts_ns)
        found: Int64[ndarray, "n_rows"] = np.searchsorted(sample_pts_ns, original_ns)
        if int(found.max(initial=-1)) >= sample_pts_ns.size or not np.array_equal(sample_pts_ns[found], original_ns):
            raise ValueError(f"{video_path.name}: keyframe PTS {original_ns[:4].tolist()} precede their samples; the reader's chunk order changed")
        # The samples seen so far took times_ns[:sample_count], so a keyframe's
        # position among their PTS is its position in times_ns.
        return retimed(record_batch, index, times_ns[found], found)

    # A B-frame source (iPhone/insta360 HEVC) forces Mp4Reader into an FFmpeg
    # re-encode; everything else passes through untouched, and then these options
    # are documented no-ops. try_gpu turns that unavoidable re-encode into NVENC
    # when the ffmpeg build has it, which not every build does, so DATAFORGE_FFMPEG
    # points at an NVENC-capable binary (e.g. the fleet's ~/.pixi/bin/ffmpeg).
    ffmpeg_override: str | None = os.environ.get(FFMPEG_ENV)
    reader: rr.experimental.Mp4Reader = rr.experimental.Mp4Reader(
        video_path,
        mode="stream",
        entity_path=entity_path,
        timeline_name=schema.TIMELINE,
        transcode=rr.experimental.Mp4TranscodeOptions(gop_size=gop, try_gpu=True, ffmpeg_override=ffmpeg_override),
    )
    def with_capture_time(chunk: rrc.Chunk) -> list[rrc.Chunk]:
        batch: pa.RecordBatch = chunk.to_record_batch()
        if schema.TIMELINE not in batch.schema.names:
            return [chunk]
        return rrc.Chunk.from_record_batch(batch.add_column(batch.schema.get_field_index(schema.TIMELINE) + 1, CAPTURE_TIME_FIELD, batch.column(schema.TIMELINE)))

    stream: rrc.LazyChunkStream = reader.stream().flat_map(tap)
    if capture_time:
        stream = stream.flat_map(with_capture_time)
    # Mp4Reader already emits complete GoPs and exact keyframe indexes. Compact
    # these chunks without deriving a second set of keyframe rows.
    batcher = ChunkBatcher(profile=replace(rrc.OptimizationProfile.OBJECT_STORE, gop_batching=False))
    recording.send_chunks(stream.flat_map(batcher))  # invariant 2
    recording.send_chunks(batcher.flush())
    if times_ns is not None and sample_count != times_ns.size:
        raise ValueError(f"{video_path.name} holds {sample_count} samples but {times_ns.size} timestamps were given")
    return sample_count


@dataclass(frozen=True, slots=True)
class ImuChannel:
    """One raw IMU channel (gyro or accel) at its native sample rate."""

    times_ns: Int64[ndarray, "n_samples"]
    """Sample times on the ``video_time`` clock, in nanoseconds."""
    values_xyz: Float64[ndarray, "n_samples 3"]
    """Scaled samples (rad/s for gyro, m/s^2 for accel)."""


def _log_scalar_channel(recording: rr.RecordingStream, entity_path: str, channel: ImuChannel, *, capture_time: bool = False) -> None:
    """Send one sensor channel's samples columnar on ``video_time``; an empty channel logs nothing."""
    if channel.times_ns.size == 0:
        return
    rr.send_columns(
        entity_path,
        indexes=[time_column(channel.times_ns), *([capture_column(channel.times_ns)] if capture_time else [])],
        columns=rr.Scalars.columns(scalars=channel.values_xyz),
        recording=recording,
    )


def _log_sensor_node(
    recording: rr.RecordingStream, node: str, *, name: str, kind: PeerSensorKind, rig_T_sensor: rr.Transform3D | None = None, **extra: object
) -> None:
    """Tag one non-camera peer sensor node with the static pair exoego:v2 §6 requires.

    The ``rig_T_sensor`` is **not** optional: a reader that cannot place a
    sensor's samples in the rig frame has to special-case the writer instead. It
    defaults to the identity, which is right for the sensor a rig names as its
    ``reference`` and wrong for any other — a device with two IMUs (Aria's
    imu-right and imu-left) passes the second one's real pose.
    ``**extra`` carries a sensor's own optional keys (the magnetometer's ``unit``).
    ``kind`` is a ``PeerSensorKind`` and not the wider ``SensorKind``: this writer
    logs no ``Pinhole``, so a camera word here would produce a camera node with
    no calibration.
    """
    rr.log(node, IDENTITY_TRANSFORM if rig_T_sensor is None else rig_T_sensor, static=True, recording=recording)
    rr.log(node, rr.AnyValues(drop_untyped_nones=True, name=name, kind=kind, **extra), static=True, recording=recording)


def log_audio_track(recording: rr.RecordingStream, video_path: Path, rig: int, audio: int, *, label: str) -> bool:
    """Log an mp4's sound on ``audio_path``: the FLAC track at its first sample, and its loudness curve beneath.

    Both land on ``video_time`` and ``capture_time``, from the file's own clock, like the video beside them.

    Args:
        recording: Destination recording stream.
        video_path: The mp4 whose first audio stream is logged.
        rig: Rig index owning the microphone.
        audio: Microphone index within the rig.
        label: Series name of the loudness curve (the device's short name).

    Returns:
        False when the file has no audio stream, in which case nothing is logged.
    """
    track: AudioTrack | None = read_audio_track(video_path)
    if track is None:
        return False
    start: Int64[ndarray, "1"] = np.array([track.start_ns], dtype=np.int64)
    rr.send_columns(
        schema.audio_path(rig, audio),
        indexes=[time_column(start), capture_column(start)],
        columns=rr.AssetAudio.columns(blob=[track.flac], media_type=["audio/flac"]),
        recording=recording,
    )
    rr.log(schema.loudness_path(rig, audio), rr.SeriesLines(names=[label], widths=[1.5]), static=True, recording=recording)
    times: Int64[ndarray, "n"] = track.loudness_times_ns()
    rr.send_columns(
        schema.loudness_path(rig, audio),
        indexes=[time_column(times), capture_column(times)],
        columns=rr.Scalars.columns(scalars=track.loudness_db),
        recording=recording,
    )
    return True


def layout_frustum_m(centres_xy: Float64[ndarray, "c 2"]) -> float:
    """Frustum length for a layout of static cameras: 5 % of the layout's radius, at least 0.1 m.

    The viewer fits its eye to the layout (a kitchen, a soccer pitch), so a frustum keeps one on-screen size only if it
    grows with the layout.
    """
    return max(0.1, 0.05 * float(np.linalg.norm(centres_xy - centres_xy.mean(axis=0), axis=1).max()))


def log_camera_node(
    recording: rr.RecordingStream,
    rig: int,
    cam: int,
    camera: PinholeParameters | Fisheye62Parameters,
    *,
    name: str,
    kind: CameraKind,
    image_plane_distance: float,
    camera_model: str | None = None,
    distortion_valid_radius: float | None = None,
    image_rotation_cw_deg: int | None = None,
) -> None:
    """Tag one ``/world/rig_NN/cam_MM`` node and log its calibration under it.

    The node's metadata and its ``rig_T_cam`` + ``Pinhole`` belong together: a
    camera whose calibration lands without its ``name``/``kind`` reads as an
    unlabelled frustum, and one whose metadata lands without its calibration
    cannot be projected at all.

    The optional keys are **named** rather than taken as ``**extra``: they are a
    closed set that consumers read off the node, and a kwargs bag turns a
    misspelt one into a silently different AnyValue key.

    Args:
        recording: Destination recording stream.
        rig: Rig index owning the camera.
        cam: Camera index within the rig.
        camera: The camera's simplecv parameters (intrinsics, distortion, ``rig_T_cam``).
        name: Human stream label (``"cam0"``, ``"left-eye"``, …).
        kind: Image content; ``"grayscale"``, ``"rgb"`` or ``"depth"``.
        image_plane_distance: Frustum length in metres.
        camera_model: Projection the coefficients belong to (``"kb4"``,
            ``"pinhole-radtan8"``), so a consumer need not infer it from the
            distortion component; ``None`` leaves the key off.
        distortion_valid_radius: Normalized image radius past which the model
            stops holding, for the models that declare one; ``None`` leaves the
            key off, which is what a model without such a limit means.
        image_rotation_cw_deg: Clockwise rotation already applied to this
            camera's encoded frames — and to the ``camera`` parameters above,
            which describe the rotated image — so a consumer relating the video
            to the raw sensor readout knows how far it was turned. ``None``
            leaves the key off, which is what an unturned camera means: a
            logged ``0`` would state a decision where none was needed.
    """
    # drop_untyped_nones is AnyValues' default, but it is stated because callers
    # rely on it: a kb4 camera passes distortion_valid_radius=None to mean "this
    # model has no such radius", and the key must be absent rather than logged as
    # an untyped null.
    rr.log(
        schema.cam_path(rig, cam),
        rr.AnyValues(
            drop_untyped_nones=True,
            name=name,
            kind=kind,
            camera_model=camera_model,
            distortion_valid_radius=distortion_valid_radius,
            image_rotation_cw_deg=image_rotation_cw_deg,
        ),
        static=True,
        recording=recording,
    )
    log_pinhole(
        camera,
        cam_log_path=Path(schema.cam_path(rig, cam)),
        image_plane_distance=image_plane_distance,
        static=True,
        recording=recording,
    )


def log_camera_source(
    recording: rr.RecordingStream,
    rig: int,
    cam: int,
    *,
    name: str,
    source_width: int,
    source_height: int,
    video_codec: str,
    cq: int | None = None,
    gop: int | None = None,
    stored_width: int | None = None,
    stored_height: int | None = None,
    stream_id: str | None = None,
    source_num_frames: int | None = None,
) -> str:
    """Tag one ``/world/rig_NN/cam_MM`` node with where its video came from and how it was stored.

    Every dataforge base layer writes this one key set, so a consumer reads the
    same keys whatever the dataset, and passes the returned entries, one per
    camera in logging order, as the capture property ``source_resolution``.
    The optional keys are named for the reason ``log_camera_node`` gives; a
    ``None`` leaves the key off the node.

    Args:
        recording: Destination recording stream.
        rig: Rig index owning the camera.
        cam: Camera index within the rig.
        name: The camera's name, as ``log_camera_node`` logs it; the
            ``source_resolution`` id of a camera without a ``stream_id``.
        source_width: Width of the source camera image in pixels, the grid its
            calibration and shipped 2D labels describe (before any rotation
            ``image_rotation_cw_deg`` states; one tile of a tiled source).
        source_height: Height of the source camera image in pixels.
        video_codec: Codec of the logged video stream (``"av1"``).
        cq: Constant-quality level of dataforge's encode; ``None`` when the
            logged stream is the source's own bitstream, remuxed unchanged.
        gop: Keyframe interval of dataforge's encode; ``None`` as for ``cq``.
        stored_width: Width of the logged video when the source ships it
            rescaled from ``source_width``; ``None`` when it keeps the source grid.
        stored_height: Height of the logged video, under the same rule.
        stream_id: The source's own stream id (an Aria VRS ``"214-1"``).
        source_num_frames: Frames in this camera's source stream, for a dataset
            whose cameras do not share one count (the capture property
            ``source_num_frames`` covers the shared case).

    Returns:
        The camera's ``source_resolution`` entry, ``"<id>:<W>x<H>"`` with the source
        size and the id its ``stream_id`` when it has one, its ``name`` otherwise.
    """
    # None-valued keys are dropped here rather than through AnyValues' drop_untyped_nones:
    # that flag depends on a process-global registry, so a key typed by one camera would
    # arrive as a null on the next one instead of being absent.
    values: dict[str, int | str | None] = dict(
        source_width=source_width,
        source_height=source_height,
        stored_width=stored_width,
        stored_height=stored_height,
        stream_id=stream_id,
        source_num_frames=source_num_frames,
        video_codec=video_codec,
        cq=cq,
        gop=gop,
    )
    present: dict[str, Any] = {key: value for key, value in values.items() if value is not None}
    rr.log(schema.cam_path(rig, cam), rr.AnyValues(**present), static=True, recording=recording)
    return f"{stream_id or name}:{source_width}x{source_height}"


def log_dense_pose_track(
    recording: rr.RecordingStream,
    path: str,
    *,
    times_ns: Int64[ndarray, "n"],
    frame_indices: Int64[ndarray, "n"],
    transforms: Float32[ndarray, "n 4 4"] | Float64[ndarray, "n 4 4"],
) -> None:
    """Write dense poses with NaN translation and mat3x3 on missing rows.

    Rerun 0.38.1 treats a NaN quaternion as an invalid transform and falls back
    to identity (draws at the parent origin); a NaN mat3x3 hides the subtree.
    """
    if len(frame_indices) != len(times_ns):
        raise ValueError("pose frame_indices and times_ns must have the same length")
    valid: Bool[ndarray, "n"] = np.isfinite(transforms).all(axis=(1, 2))
    translations: Float64[ndarray, "n 3"] = np.where(valid[:, None], transforms[:, :3, 3], np.nan).astype(np.float64)
    rotations: Float64[ndarray, "n 3 3"] = np.where(valid[:, None, None], transforms[:, :3, :3], np.nan).astype(np.float64)
    rr.send_columns(
        path,
        indexes=[time_column(times_ns), frame_index_column(frame_indices)],
        columns=rr.Transform3D.columns(translation=translations, mat3x3=rotations),
        recording=recording,
    )


def log_pose_track(
    recording: rr.RecordingStream,
    entity_path: str,
    *,
    times_ns: Int64[ndarray, "n_poses"],
    translations_xyz: Float32[ndarray, "n_poses 3"] | Float64[ndarray, "n_poses 3"],
    quaternions_xyzw: Float32[ndarray, "n_poses 4"] | Float64[ndarray, "n_poses 4"],
    capture_time: bool = False,
    frame_indices: Int64[ndarray, "n"] | None = None,
) -> None:
    """Send a temporal pose track columnar: one ``Transform3D`` per sample on ``video_time``.

    The rig node's ``world_T_rig``, and every other track that animates an
    entity, go through here so the quaternion layout stays one decision: Rerun
    wants the scalar **last**, whatever order the source file wrote.

    To hide an entity on a missing row, use ``log_dense_pose_track`` with NaN
    translation and mat3x3. Rerun 0.38.1 treats a NaN quaternion as an invalid
    transform and falls back to identity (draws at the parent origin); a NaN
    mat3x3 hides the subtree.

    Args:
        recording: Destination recording stream.
        entity_path: Entity to animate, usually ``schema.rig_path(rig)``.
        times_ns: Pose times on the ``video_time`` clock, in nanoseconds.
        translations_xyz: Positions in metres, in whichever float width the
            source holds them; Rerun's transform components are float32 either way.
        quaternions_xyzw: Orientations, scalar last, same widths.
        capture_time: Also log the unmodified capture clock.
        frame_indices: Optional Int64[ndarray, "n"] source sequence index per pose.
    """
    if frame_indices is not None and len(frame_indices) != len(times_ns):
        raise ValueError("pose frame_indices and times_ns must have the same length")
    rr.send_columns(
        entity_path,
        indexes=[
            time_column(times_ns),
            *([capture_column(times_ns)] if capture_time else []),
            *([] if frame_indices is None else [frame_index_column(frame_indices)]),
        ],
        columns=rr.Transform3D.columns(translation=translations_xyz, quaternion=quaternions_xyzw),
        recording=recording,
    )


TRAJECTORY_COLOR: tuple[int, int, int] = (110, 180, 255)
"""Fixed tint of a whole ground-truth path; one trajectory is one quantity, not a per-row class."""
TRAJECTORY_RADIUS_UI_POINTS: float = 1.5
"""Default stroke of a whole ground-truth path, in **screen** points rather than metres.

A walk can be hundreds of metres long, so the overview view frames all of it at once
and any honest metric width is a small fraction of a pixel there (0.01 m over a 400 m
shot is 0.06 px, i.e. invisible). Rerun reads a negative radius as UI points, which
keeps the path one visible hairline at every zoom."""
TRAIL_COLOR: tuple[int, int, int] = (255, 215, 90)
"""Fixed tint of the recent-motion trail; warm, so it reads against the cool full path."""
TRAIL_RADIUS_UI_POINTS: float = 3.0
"""Stroke width of a trail, in ui points: a screen-space width, so one number serves a
headset and a vehicle alike."""


def log_trail_segments(
    recording: rr.RecordingStream,
    entity_path: str,
    *,
    times_ns: Int64[ndarray, "n_poses"],
    translations_xyz: Float64[ndarray, "n_poses 3"],
    frame_times_ns: Int64[ndarray, "n_frames"] | None = None,
    color: tuple[int, int, int] = TRAIL_COLOR,
    radius_ui_points: float = TRAIL_RADIUS_UI_POINTS,
) -> None:
    """Send a motion trail columnar: one ``LineStrips3D`` row per camera frame, the poses since the previous frame
    (``simplecv.rerun_walk_path.send_trail``, the trail every run writer shares: slam-rs, colsfm, dataforge).

    A trail is what a blueprint shows through a cursor-relative window, so it is logged at the times it reached its
    poses rather than as one growing strip — but a per-pose ``Points3D`` draws it as dots, and at a 1 kHz sample rate a dot
    wide enough to see is wider than the gap between samples, so the trail reads as a string of scattered balls. Strips
    draw the same poses as a stroke the eye follows, and a row per frame rather than per pose keeps the window's row
    count at the video's: a 1 kHz trail of a row per pose put 9,200 rows in the 10 s window and cost 34 ms a frame.

    Two decisions the caller does not get to vary per row:

    * **The first pose starts with a zero-length step**, so a track no faster than the camera keeps exactly as many
      rows as the pose track it trails.
    * **The tint and the width are static.** One trail is one quantity, not a
      per-row class. The width is in ui points because it is a stroke on screen:
      a metric radius would have to be re-picked for every device whose motion
      is on a different scale.

    Args:
        recording: Destination recording stream.
        entity_path: Entity to draw the trail on, usually ``schema.trail_path(source)``.
        times_ns: Pose times on the ``video_time`` clock, in nanoseconds.
        translations_xyz: Positions in metres, in the same order as ``times_ns``.
        frame_times_ns: Frame times of the camera the follow view shows (``fastest_frame_times``) on the same clock;
            ``None`` falls back to 30 rows a second.
        color: Trail tint, RGB.
        radius_ui_points: Stroke width in ui points; Rerun carries it as a
            negative radius, which is what keeps it screen-space.
    """
    send_trail(
        entity_path,
        times_ns,
        translations_xyz,
        color,
        frame_times_ns=frame_times_ns,
        timeline=schema.TIMELINE,
        radius_ui=radius_ui_points,
        recording=recording,
    )


@dataclass(frozen=True, slots=True)
class GtTrajectory:
    """A ground truth as the rig moves through it, in the columns ``rr.Transform3D`` takes, whatever file it came from."""

    times_ns: Int64[ndarray, "n_poses"]
    """Pose times on the sequence's ``video_time`` clock, nanoseconds."""
    translations_xyz: Float64[ndarray, "n_poses 3"]
    """``world_t_rig``, metres."""
    quaternions_xyzw: Float64[ndarray, "n_poses 4"]
    """``world_R_rig``, scalar **last**; a repaired dropout row holds identity."""
    num_sanitized: int = 0
    """Rows whose quaternion was not unit-norm and was replaced with identity (``euroc.sanitized``)."""

    @property
    def length_m(self) -> float:
        """Path length, summed over consecutive poses; 0.0 for fewer than two."""
        return float(np.linalg.norm(np.diff(self.translations_xyz, axis=0), axis=1).sum())

    @property
    def duration_s(self) -> float:
        """Span from the first pose to the last; 0.0 for none."""
        return float((self.times_ns[-1] - self.times_ns[0]) / 1e9) if self.times_ns.size else 0.0


def fastest_frame_times(frame_times: Sequence[Int64[ndarray, " f"]]) -> Int64[ndarray, " f"]:
    """The frame times of the fastest camera, by median frame interval, which a gt trail is grouped by (``log_gt_path``).

    Args:
        frame_times: Each camera's frame times, ascending, at least two each.

    Returns:
        The element of ``frame_times`` with the shortest median interval; the first of a tie.
    """
    return min(frame_times, key=lambda times: float(np.median(np.diff(times))))


def read_frame_times(base_rrd: Path, rig: int, num_cameras: int) -> Int64[ndarray, " f"]:
    """The fastest camera's frame times (``fastest_frame_times``), read back out of a base layer's ``VideoStream`` stamps.

    Only the stamp column of each sample chunk is read (``classify_video_chunk``); the packets stay in their chunks,
    unlike ``read_video_stream``, which builds a view per packet.

    Args:
        base_rrd: A base-layer rrd whose cameras ``0 .. num_cameras - 1`` of ``rig`` carry a ``VideoStream``.
        rig: The rig the cameras belong to.
        num_cameras: How many cameras the rig carries.

    Returns:
        Stamps on ``video_time``, int64 ns, ascending.
    """
    stamps: dict[str, list[Int64[ndarray, " c"]]] = {schema.video_path(rig, cam): [] for cam in range(num_cameras)}
    for chunk in rrc.RrdReader(base_rrd).store().stream().filter(is_static=False, content=list(stamps)).to_chunks():
        batch: pa.RecordBatch = chunk.to_record_batch()
        if chunk.entity_path in stamps and classify_video_chunk(batch) == "sample":
            stamps[chunk.entity_path].append(batch.column(schema.TIMELINE).cast(pa.int64()).to_numpy())
    return fastest_frame_times([np.sort(np.concatenate(chunks)) for chunks in stamps.values()])


def read_accel(base_rrd: Path, rig: int, imu: int) -> ImuChannel:
    """One IMU's accelerometer, read back out of a base layer's ``accel`` samples, for ``world_up.measured_world_up``.

    The base layer already holds every sample, so a gt layer measures gravity from there and not from the raw capture, a
    file of several GB that may be gone. Only that entity's chunks are decoded.

    Args:
        base_rrd: A base-layer rrd whose IMU ``imu`` of ``rig`` was logged with ``log_imu``.
        rig: The rig the IMU belongs to.
        imu: The IMU's index on the rig.

    Returns:
        The channel in m/s^2, on the ``video_time`` stamps the base layer logged it with, ascending.
    """
    entity_path: str = schema.accel_path(rig, imu)
    store: rrc.ChunkStore = rrc.RrdReader(base_rrd).store().stream().filter(content=entity_path).collect()
    samples: pa.Table = store.reader(index=schema.TIMELINE).to_arrow_table().sort_by(schema.TIMELINE)
    return ImuChannel(
        times_ns=np.asarray(samples.column(schema.TIMELINE).combine_chunks().cast(pa.int64()), dtype=np.int64),
        values_xyz=np.asarray(samples.column(f"{entity_path}:Scalars:scalars").combine_chunks().flatten(), dtype=np.float64).reshape(-1, 3),
    )


GT_GAP_NS: int = 1_000_000_000
"""A pause in a ground truth longer than this splits it into spans: the path and the trail break there (the rig keeps its
last pose, ``log_gt_path``).
On TUM-VI it splits the exits from the motion-capture room and also the in-room occlusions, which stay under 3.5 s: a span
is a stretch without a gap over 1 s, not a visit to the room. EuRoC's ground truth has one span (its largest gap is 5 ms)."""


def gt_span_bounds(times_ns: Int64[ndarray, "n_poses"], gap_ns: int = GT_GAP_NS) -> list[tuple[int, int]]:
    """``[start, stop)`` pose indices of each stretch of ``times_ns`` without a pause over ``gap_ns``."""
    if times_ns.size == 0:
        return []
    starts: list[int] = [0, *(int(index) + 1 for index in np.flatnonzero(np.diff(times_ns) > gap_ns))]
    return list(zip(starts, [*starts[1:], int(times_ns.size)], strict=True))


def log_trail_spans(
    recording: rr.RecordingStream,
    entity_path: str,
    *,
    times_ns: Int64[ndarray, "n_poses"],
    translations_xyz: Float64[ndarray, "n_poses 3"],
    spans: Sequence[tuple[int, int]],
    frame_times_ns: Int64[ndarray, "n_frames"] | None,
) -> None:
    """``log_trail_segments`` once per span (``gt_span_bounds``), so no trail row bridges a gap; each span gets the frame
    times inside it, and a span with none (or ``frame_times_ns=None``) falls back to 30 rows a second."""
    for start, stop in spans:
        frames: Int64[ndarray, "k"] | None = None
        if frame_times_ns is not None:
            lo: int = int(np.searchsorted(frame_times_ns, times_ns[start], side="left"))
            hi: int = int(np.searchsorted(frame_times_ns, times_ns[stop - 1], side="right"))
            frames = frame_times_ns[lo:hi] if hi > lo else None
        log_trail_segments(recording, entity_path, times_ns=times_ns[start:stop], translations_xyz=translations_xyz[start:stop], frame_times_ns=frames)


def log_path_spans(
    recording: rr.RecordingStream,
    entity_path: str,
    *,
    times_ns: Int64[ndarray, "n_poses"],
    translations_xyz: Float64[ndarray, "n_poses 3"],
    spans: Sequence[tuple[int, int]],
    frame_times_ns: Int64[ndarray, "n_frames"] | None,
    radius_m: float | None = None,
) -> None:
    """The static whole path: one strip per span (``gt_span_bounds``), so no chord crosses a gap, a pose per frame
    (``path_indices``); ``radius_m`` a metric stroke, ``None`` ``TRAJECTORY_RADIUS_UI_POINTS`` on screen."""
    rr.log(
        entity_path,
        rr.LineStrips3D(
            [translations_xyz[start:stop][path_indices(times_ns[start:stop], frame_times_ns)] for start, stop in spans],
            colors=TRAJECTORY_COLOR,
            radii=rr.Radius.ui_points(TRAJECTORY_RADIUS_UI_POINTS) if radius_m is None else radius_m,
        ),
        static=True,
        recording=recording,
    )


def log_gt_path(
    recording: rr.RecordingStream,
    rig: int,
    trajectory: GtTrajectory,
    *,
    frame_times_ns: Int64[ndarray, "n_frames"] | None,
    radius_m: float | None = None,
) -> None:
    """Send a gt layer's trajectory: ``world_T_rig`` on the rig node, the whole path, and its trail.

    Two views of one trajectory: the static strips are the whole path (one pose per camera frame, ``path_indices``), and
    the per-frame trail is what the blueprint's cursor-relative time range turns into recent motion. The pose track keeps
    every pose and leaves ``from_parent`` unset: the stored value is world_T_rig, the child-to-parent step every child
    frustum rides. The root ``ViewCoordinates`` is the base layer's.

    A ground truth with pauses over ``GT_GAP_NS`` (TUM-VI's exists only inside its motion-capture room) is split into
    spans: one path strip and one run of trail rows per span, so nothing draws a chord across the gap. The rig keeps its
    last pose through a gap. Hiding it does not work in the 0.44 viewer (2026-12-02, TUM-VI corridor4): a NaN pose row
    (exoego §2) hides the rig but empties every 3D view for the whole gap (non-finite bounds; "Can only visualize pinhole
    under isometric transforms"), and a zero rotation draws the rig at the world origin.

    Args:
        recording: Destination recording stream.
        rig: Rig whose node the poses animate.
        trajectory: The poses, on the ``video_time`` clock.
        frame_times_ns: Frame times of the rig's fastest camera on the same clock: the trail is a row per frame and
            the whole path a pose per frame; ``None`` for a gt with no camera beside it (30 a second).
        radius_m: A metric stroke for the whole path; ``None`` draws ``TRAJECTORY_RADIUS_UI_POINTS`` on screen.
    """
    times_ns: Int64[ndarray, "n_poses"] = trajectory.times_ns
    translations_xyz: Float64[ndarray, "n_poses 3"] = trajectory.translations_xyz
    spans: list[tuple[int, int]] = gt_span_bounds(times_ns)
    log_pose_track(recording, schema.rig_path(rig), times_ns=times_ns, translations_xyz=translations_xyz, quaternions_xyzw=trajectory.quaternions_xyzw)
    log_path_spans(
        recording,
        schema.trajectory_path(schema.GT_RUN_SOURCE),
        times_ns=times_ns,
        translations_xyz=translations_xyz,
        spans=spans,
        frame_times_ns=frame_times_ns,
        radius_m=radius_m,
    )
    log_trail_spans(recording, schema.trail_path(schema.GT_RUN_SOURCE), times_ns=times_ns, translations_xyz=translations_xyz, spans=spans, frame_times_ns=frame_times_ns)


def log_imu(
    recording: rr.RecordingStream,
    rig: int,
    imu: int,
    *,
    gyro: ImuChannel,
    accel: ImuChannel,
    name: str,
    capture_time: bool = False,
    rig_T_imu: rr.Transform3D | None = None,
) -> None:
    """Log one IMU node: both channels columnar, plus the static node metadata.

    The static ``rig_T_imu`` is **not** optional — exoego:v2 §8 makes
    ``Transform3D`` part of the IMU node, so a reader can resolve the sensor's
    place in the rig frame without special-casing the writer. It defaults to the
    identity, which is right for the one IMU a rig names as its ``reference``
    and wrong for any other: a device with two IMUs (Aria's imu-right and
    imu-left) must pass the second one's real pose.

    Args:
        recording: Destination recording stream.
        rig: Rig index owning the IMU.
        imu: IMU index within the rig.
        gyro: Angular-velocity samples in rad/s; an empty channel is skipped.
        accel: Linear-acceleration samples in m/s^2; an empty channel is skipped.
        name: Human label for the device (e.g. ``"dev0"``, ``"oak-imu"``).
        capture_time: Also log the unmodified capture clock on both channels.
        rig_T_imu: This IMU's pose in the rig frame; ``None`` logs the identity.
    """
    _log_scalar_channel(recording, schema.gyro_path(rig, imu), gyro, capture_time=capture_time)
    _log_scalar_channel(recording, schema.accel_path(rig, imu), accel, capture_time=capture_time)
    _log_sensor_node(recording, schema.imu_path(rig, imu), name=name, kind="imu", rig_T_sensor=rig_T_imu)


HEADING_COLOR: tuple[int, int, int] = (255, 128, 0)
"""Fixed arrow tint for every magnetometer heading; the field is one quantity, not a per-row class."""


def log_magnetometer(
    recording: rr.RecordingStream,
    rig: int,
    mag: int,
    *,
    field: ImuChannel,
    name: str,
    unit: str | None = None,
    heading_length_m: float = 0.15,
) -> None:
    """Log one magnetometer node: the raw field, a heading arrow, and the node metadata.

    The field is logged in the **sensor's own units** — consumer hardware
    ships unlabelled counts, and inventing a calibration would be worse than
    saying so — with the optional ``unit`` AnyValue recording what they are.
    ``heading`` is a derived convenience: the same samples normalized to a fixed
    length so the field direction is visible in the 3D view, riding the rig like
    every other child. Zero-norm rows (a dropout) get no arrow rather than a NaN.

    The static identity ``rig_T_mag`` is **not** optional, for the same reason as
    the IMU's: a reader resolves the sensor's place in the rig frame without
    special-casing the writer.

    Args:
        recording: Destination recording stream.
        rig: Rig index owning the magnetometer.
        mag: Magnetometer index within the rig.
        field: Timestamped 3-axis field samples; an empty channel logs only the
            static node.
        name: Human label for the device (e.g. ``"reverb-g2"``).
        unit: Physical unit of the samples when it is known (e.g. ``"mG"``);
            ``None`` leaves the key off rather than guessing.
        heading_length_m: Length of the heading arrows, in metres.
    """
    _log_scalar_channel(recording, schema.field_path(rig, mag), field)
    if field.times_ns.size:
        norms: Float64[ndarray, "n_samples"] = np.linalg.norm(field.values_xyz, axis=1)
        measured: Bool[ndarray, "n_samples"] = norms > 0.0
        if measured.any():
            headings: Float64[ndarray, "n_headings 3"] = field.values_xyz[measured] / norms[measured, None] * heading_length_m
            rr.log(schema.heading_path(rig, mag), rr.Arrows3D.from_fields(colors=HEADING_COLOR), static=True, recording=recording)
            rr.send_columns(
                schema.heading_path(rig, mag),
                indexes=[time_column(field.times_ns[measured])],
                columns=rr.Arrows3D.columns(vectors=headings),
                recording=recording,
            )
    _log_sensor_node(recording, schema.mag_path(rig, mag), name=name, kind="mag", unit=unit)


def annotation_context() -> rr.AnnotationContext:
    """Root classes every layer relies on: the COCO-133 skeleton (class 0) and the §13 box labels (100-103)."""
    return rr.AnnotationContext(
        [
            rr.ClassDescription(
                info=rr.AnnotationInfo(id=0, label="Coco Wholebody", color=(0, 0, 255)),
                keypoint_annotations=[rr.AnnotationInfo(id=point, label=name) for point, name in COCO_133_ID2NAME.items()],
                keypoint_connections=COCO_133_LINKS,
            ),
            *(
                rr.ClassDescription(info=rr.AnnotationInfo(id=int(layer), label=COCO133_ROI_LABELS[layer], color=COCO133_ROI_COLORS[layer]))
                for layer in Coco133RoiLayer
            ),
        ]
    )


@dataclass(slots=True)
class ChunkBatcher:
    """A bounded object-store optimizer used as a native stream's flat-map callback.

    Consume ``stream.flat_map(batcher)`` with a native terminal, then send ``flush()``.
    Do not iterate a pipeline with Python callbacks from an iterable send_chunks sink:
    its iterator can block those callbacks from acquiring the GIL in Rerun 0.38.1.
    """

    static_chunks: Sequence[rrc.Chunk] = ()
    """Codec context needed for native keyframe derivation; callers log it once."""
    max_chunks: int = 64
    """Maximum reader outputs retained in one optimizer window."""
    profile: rrc.OptimizationProfile = rrc.OptimizationProfile.OBJECT_STORE
    """Disable GoP rebatching when the reader already supplies complete GoPs and keyframe indexes."""
    _pending: list[rrc.Chunk] = field(default_factory=list, init=False)
    """Reader outputs waiting for the next bounded flush."""

    def __post_init__(self) -> None:
        if self.max_chunks < 1:
            raise ValueError("max_chunks must be positive")

    def __call__(self, chunk: rrc.Chunk) -> list[rrc.Chunk]:
        self._pending.append(chunk)
        return self.flush() if len(self._pending) >= self.max_chunks else []

    def flush(self) -> list[rrc.Chunk]:
        """Optimize the pending window, including the final partial window."""
        if not self._pending:
            return []
        window, self._pending = self._pending, []
        optimized = rrc.LazyChunkStream.from_iter([*self.static_chunks, *window]).collect(optimize=self.profile)
        output = optimized.stream()
        if self.static_chunks:
            output = output.drop(is_static=True)
        return output.to_chunks()
