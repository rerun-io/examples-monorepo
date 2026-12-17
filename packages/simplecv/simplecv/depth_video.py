"""Write and read ``DepthVideoStream`` depth: AV1 samples whose 10-bit luma codes are linear depth, ``depth_m = code / meter``.

The archetype comes from ``packages/depth-video-viewer`` (``depth_video_viewer/log.py`` is its contract; the writer here
repeats the few descriptors so no consumer installs that package, and ``ci/tests/test_depth_video_descriptors.py`` keeps
the names in step; both go once ``DepthVideoStream`` ships in Rerun): static ``DepthVideoStream:codec`` (AV1) and
``DepthVideoStream:meter`` (codes per metre, viewer default 1000), one ``DepthVideoStream:sample`` per frame. As for
``DepthImage``, ``depth_m = code / meter`` and the stream's meter is the only scale: writers encode with
:func:`codes_from_millimetres` at the meter they log, readers decode with the meter they read. Code 0 means
no depth. Depth past the last code is stored as ``CODE_MAX`` (saturation, see :func:`codes_from_millimetres`), so a code at
the top of the range means "at or beyond ``CODE_MAX / meter``" (6.138 m for ARKitScenes' 6 mm codes), not that depth;
the lossy codec also moves saturated pixels a few codes down (1015-1022 measured), so no single code marks them. The
writer also logs ``DepthVideoStream:is_keyframe`` per sample: the viewer finds keyframes in the bitstream,
but the Rerun dataloader needs the markers to fetch a frame's window from its keyframe.

The writer (``encode_depth_av1`` + ``log_depth_video``) is the one dataforge's depth layers and prompt-da's PromptDA layer
share: 10-bit NVENC AV1 at constant QP through :mod:`simplecv.nvenc`, with one encoding by default (``DEPTH_QP``,
``DEPTH_GOP``, ``DEPTH_CHUNK_FRAMES``).

The codes are the luma plane exactly as the bitstream decodes it, read straight from the 10-bit plane with no colour
conversion: libdav1d gives the same codes as libaom (checked on an ARKitScenes NVENC layer, 4,891 frames) at five times
the speed. For random access through the Rerun dataloader see :mod:`simplecv.depth_video_dataloader`.
"""

import functools
from collections.abc import Buffer, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import rerun as rr
from jaxtyping import Bool, Float, Float32, Float64, Int64, UInt8, UInt16
from numpy import ndarray
from rerun.catalog import DatasetSelection
from rerun.chunk import RrdReader
from rerun.experimental.video import detect_gop_start

from simplecv.catalog_video import packet_views
from simplecv.catalog_video_codec import decode_on_cpu
from simplecv.nvenc import encode_raw_to_ivf, require_av1_nvenc, resolve_ffmpeg

ARCHETYPE: str = "rerun.archetypes.DepthVideoStream"
"""Archetype name of every descriptor, as the viewer extension queries it."""
CODE_MAX: int = 1023
"""Largest code: the codes ride in the luma of a 10-bit video."""
SAMPLE: str = "DepthVideoStream:sample"
METER: str = "DepthVideoStream:meter"
CODEC, USE_LOG, SHIFT = "DepthVideoStream:codec", "DepthVideoStream:use_log", "DepthVideoStream:shift"
_STATIC_FIELDS: tuple[str, ...] = (METER, CODEC, USE_LOG, SHIFT)
DEFAULT_METER: float = 1000.0
"""The viewer's ``meter`` when a stream logs none (``archetype.rs`` ``DEFAULT_METER``): one code is one millimetre."""
DEPTH_QP: int = 16
"""Constant QP of the depth videos: about 9x smaller than 16-bit PNGs, median error under a code (measured on HO-Cap)."""
DEPTH_GOP: int = 10
"""Keyframe interval of the depth videos: a seek decodes at most 10 frames."""
DEPTH_CHUNK_FRAMES: int = 20 * DEPTH_GOP
"""Depth frames per chunk: 20 whole GOPs (about 2 MB for HO-Cap, the size of a colour video's chunks)."""
DEPTH_ENCODE_FRAMES: int = 5 * DEPTH_CHUNK_FRAMES
"""Depth frames per NVENC encode, whole chunks: each encode starts a session (0.55 s on the Spark; one 1,495-frame Gen-HumanEgo
encode took 1.3 s, eight of 200 frames 5.5 s), and 1,000 frames of 512x416 codes take 426 MB."""
DEPTH_NVENC_PRESET: str = "p4"
"""AV1 NVENC preset for 10-bit ``DepthVideoStream`` encodes.

Pinned to p4 instead of RGB's p2 (``simplecv.nvenc.NVENC_PRESET``): on ARKitScenes (256x192) and HO-Cap (640x480)
at QP 16, p2 gives no speed gain (~1,064-1,088 fps across p4/p2/p1; small depth frames are bound by pipe and ffmpeg
overhead) while costing +3-5% size, +4-5% MAE, and +20% false-nonzero points in HO-Cap holes (11.14M vs 9.30M).
"""


@dataclass(frozen=True, slots=True)
class DepthVideo:
    """One ``DepthVideoStream`` entity: its encoded samples in time order and how codes map to metres."""

    times_ns: Int64[ndarray, "n"]
    """Index value of each sample on the timeline it was read on (nanoseconds for a temporal timeline)."""
    samples: list[UInt8[ndarray, "n_bytes"]]
    """One AV1 temporal unit per frame; decode with :func:`iter_depth_codes`."""
    meter: float
    """Codes per metre."""
    frame_indices: Int64[ndarray, "n"] | None = None
    """Each sample's ``frame_index``, in the order of ``times_ns``; None when a sample has none."""


def luma_codes(frame: av.VideoFrame) -> UInt16[ndarray, "h w"]:
    """The 10-bit luma plane of a decoded frame, copied out without its line padding.

    Raises:
        ValueError: The frame is not 10-bit, so it carries no depth codes.
    """
    if frame.format.name not in ("gray10le", "yuv420p10le", "yuv422p10le", "yuv444p10le"):
        raise ValueError(f"expected a 10-bit depth video frame, got {frame.format.name}")
    plane = frame.planes[0]
    codes: UInt16[ndarray, "h w"] = np.frombuffer(plane, dtype="<u2").reshape(plane.height, plane.line_size // 2)[:, : plane.width].copy()
    return codes


def iter_depth_codes(samples: Iterable[Buffer], *, threads: int = 1) -> Iterator[UInt16[ndarray, "h w"]]:
    """Decode a whole stream from its first sample (a keyframe) in order: one code image per sample.

    Args:
        samples: Encoded AV1 temporal units starting from a keyframe.
        threads: Decoder threads forwarded to :func:`decode_on_cpu` (``1`` disables frame threading).

    Raises:
        ValueError: A frame is not 10-bit.
    """
    for frame in decode_on_cpu(samples, "av1", threads=threads):
        yield luma_codes(frame)


def depth_codes_at(
    samples: Sequence[Buffer],
    times_ns: Int64[ndarray, "n"],
    query_ns: Int64[ndarray, "q"],
    *,
    threads: int = 1,
) -> UInt16[ndarray, "q h w"]:
    """Latest-at codes for each query time: the stream is decoded in order once, up to the last frame a query needs, and
    only the frames a query lands on are kept. ``times_ns`` are the samples' times, non-decreasing (decode order).

    Raises:
        ValueError: No query, samples and timestamps of different lengths, a query precedes the first sample, or the
            stream decodes fewer frames than the last query needs.
    """
    if not len(query_ns):
        raise ValueError("no query times")
    if len(samples) != len(times_ns):
        raise ValueError(f"{len(samples)} samples for {len(times_ns)} timestamps")
    frame_of_query: Int64[ndarray, "q"] = np.searchsorted(times_ns, query_ns, side="right") - 1
    if (frame_of_query < 0).any():
        raise ValueError(f"a query time ({int(query_ns.min())} ns) precedes the first depth sample ({int(times_ns[0])} ns)")
    slots_of_frame: dict[int, list[int]] = {}
    for slot, index in enumerate(frame_of_query.tolist()):
        slots_of_frame.setdefault(index, []).append(slot)
    # Each decoded frame goes straight into its query slots: no second copy of the result while it is assembled.
    needed: int = int(frame_of_query.max()) + 1
    out: np.ndarray | None = None
    decoded: int = 0
    for index, codes in enumerate(iter_depth_codes(samples[:needed], threads=threads)):
        decoded = index + 1
        slots: list[int] | None = slots_of_frame.get(index)
        if slots is None:
            continue
        if out is None:
            out = np.empty((len(query_ns), *codes.shape), dtype=np.uint16)
        out[slots] = codes
    if out is None or decoded < needed:  # a short decode leaves query slots unwritten (np.empty)
        raise ValueError(f"the depth stream decoded {decoded} of the {needed} frames the queries need")
    return out


def codes_from_millimetres(depth_mm: UInt16[ndarray, "*batch h w"], meter: float) -> UInt16[ndarray, "*batch h w"]:
    """uint16 millimetres as depth-video codes at ``meter`` codes/m, saturating at ``CODE_MAX``."""
    return codes_from_units(depth_mm, units_per_meter=1000.0, meter=meter)


def codes_from_meters(depth_m: Float[ndarray, "*batch h w"], meter: float) -> UInt16[ndarray, "*batch h w"]:
    """Float metres as the depth-video codes of a stream with ``meter`` codes per metre (``code = round(depth_m * meter)``), one
    rounding; NaN and non-positive depth become 0, "no depth", and depth beyond the last code saturates at ``CODE_MAX``
    (:func:`codes_from_millimetres`), however far."""
    metres: Float64[ndarray, "*batch h w"] = depth_m.astype(np.float64)
    valid: Bool[ndarray, "*batch h w"] = np.isfinite(metres) & (metres > 0)
    codes: UInt16[ndarray, "*batch h w"] = np.where(valid, np.minimum(np.rint(np.where(valid, metres, 0.0) * meter), CODE_MAX), 0).astype(np.uint16)
    return codes


@functools.cache
def _unit_code_lut(units_per_meter: float, meter: float) -> UInt16[ndarray, "65536"]:
    """Every uint16 sensor value's code, for a sensor of ``units_per_meter`` and a stream of ``meter`` codes per metre."""
    lut: UInt16[ndarray, "65536"] = np.minimum(np.rint(np.arange(65536) / (units_per_meter / meter)), CODE_MAX).astype(np.uint16)
    lut.flags.writeable = False
    return lut


def codes_from_units(depth: UInt16[ndarray, "*batch h w"], *, units_per_meter: float, meter: float) -> UInt16[ndarray, "*batch h w"]:
    """uint16 sensor depth of ``units_per_meter`` units per metre (TUM's ``depth_factor`` 5000) as the codes of a stream with
    ``meter`` codes per metre, rounded, saturating at ``CODE_MAX`` as :func:`codes_from_millimetres` does."""
    codes: UInt16[ndarray, "*batch h w"] = np.take(_unit_code_lut(units_per_meter, meter), depth)
    return codes


def depth_meters(codes: UInt16[ndarray, "*batch h w"], meter: float) -> Float32[ndarray, "*batch h w"]:
    """Depth in metres, ``code / meter``; code 0 (no depth) stays 0. Codes near ``CODE_MAX`` may be saturated: depth at or
    beyond ``CODE_MAX / meter`` (module docstring)."""
    metres: Float32[ndarray, "*batch h w"] = codes.astype(np.float32) / np.float32(meter)
    return metres


def millimetres_per_code(meter: float) -> int:
    """Whole millimetres per code of a stream with ``meter`` codes per metre, so codes times it are exact uint16 millimetres.
    The catalog stores ``meter`` as float32 (``1000 / 6`` reads back as 166.66667), hence the tolerance.

    Raises:
        ValueError: A code is not a whole number of millimetres.
    """
    step: float = 1000.0 / meter
    whole: int = round(step)
    if whole < 1 or abs(step - whole) > 1e-4 * whole:
        raise ValueError(f"meter {meter} gives {step} mm per code, not a whole number of millimetres")
    return whole


def read_catalog_depth_video(segment: DatasetSelection, entity: str, timeline: str = "video_time") -> DepthVideo:
    """Every sample of one ``DepthVideoStream`` entity of a catalog segment, in time order, and the stream's static meter
    (:data:`DEFAULT_METER` when it logs none): the catalog twin of :func:`read_depth_video`. A segment without samples
    gives an empty ``DepthVideo``.

    ``segment`` is a one-segment selection (``dataset.filter_segments(segment_id)``); the read is narrowed to ``entity``.

    Raises:
        ValueError: The dataset has no ``DepthVideoStream`` samples on ``entity``.
    """
    entity_path: str = f"/{entity.strip('/')}"
    sample_column: str = f"{entity_path}:{SAMPLE}"
    reader = segment.filter_contents([entity_path]).reader(index=timeline)
    if sample_column not in reader.schema().names:
        raise ValueError(f"catalog segment has no depth video samples: {sample_column}")
    # One scale policy for every reader: the static meter only, as read_depth_video and read_catalog_depth_meters read it.
    meter: float = next(iter(_static_meters(segment, entity_path).values()), DEFAULT_METER)
    table: pa.Table = reader.select(timeline, sample_column).to_arrow_table()
    table = table.filter(table.column(sample_column).is_valid())
    if not table.num_rows:
        return DepthVideo(times_ns=np.zeros(0, dtype=np.int64), samples=[], meter=meter)
    times_ns: Int64[ndarray, "n"] = table.column(timeline).cast(pa.int64()).to_numpy().astype(np.int64)
    samples: list[UInt8[ndarray, "n_bytes"]] = packet_views(table.column(sample_column))
    if (np.diff(times_ns) < 0).any():
        order: Int64[ndarray, "n"] = np.argsort(times_ns, kind="stable")
        times_ns, samples = times_ns[order], [samples[index] for index in order]
    return DepthVideo(times_ns=times_ns, samples=samples, meter=meter)


def _check_linear_av1(field: str, value: int | float | bool, source: str) -> None:
    if field == SHIFT or (field == USE_LOG and value) or (field == CODEC and value != rr.components.VideoCodec.AV1.value):
        raise ValueError(f"{source}: {field}={value}, only linear AV1 meter streams are supported")


def _static_meters(selection: DatasetSelection, entity_path: str, requested: set[str] | None = None) -> dict[str, float]:
    """The static ``DepthVideoStream:meter`` of each selected segment that logs one on ``entity_path`` (one static-only query)."""
    reader = selection.filter_contents([entity_path]).reader(index=None)
    names: set[str] = set(reader.schema().names)
    columns: dict[str, str] = {field: f"{entity_path}:{field}" for field in _STATIC_FIELDS if f"{entity_path}:{field}" in names}
    if not columns:
        return {}
    meters: dict[str, float] = {}
    for row in reader.select("rerun_segment_id", *columns.values()).to_arrow_table().to_pylist():
        segment_id: str = str(row["rerun_segment_id"])
        if requested is not None and segment_id not in requested:
            continue
        for field, column in columns.items():
            for value in row[column] or ():
                _check_linear_av1(field, value, f"segment {segment_id} {entity_path}")
                if field == METER:
                    meters[segment_id] = float(value)
    return meters


def read_catalog_depth_meters(selection: DatasetSelection, entity: str, segment_ids: Iterable[str]) -> dict[str, float]:
    """Each of ``segment_ids``' static ``DepthVideoStream:meter`` on ``entity``, :data:`DEFAULT_METER` where it logs none
    (also when nothing on the entity is static), from one static-only query: for readers that decode samples elsewhere
    (the Rerun dataloader) and need only the scale.
    """
    ids: list[str] = list(segment_ids)
    meters: dict[str, float] = _static_meters(selection, f"/{entity.strip('/')}", set(ids))
    return {segment_id: meters.get(segment_id, DEFAULT_METER) for segment_id in ids}


def read_depth_video(path: Path, entity: str, timeline: str = "video_time") -> DepthVideo:
    """The samples and meter of one ``DepthVideoStream`` entity of an ``.rrd``, sorted by ``timeline``.

    For catalog rows, :func:`simplecv.catalog_video.packet_views` on the ``<entity>:DepthVideoStream:sample`` column
    gives the samples to pass to :func:`iter_depth_codes`.

    Raises:
        ValueError: The entity has no ``DepthVideoStream`` samples on ``timeline``.
    """
    entity_path: str = f"/{entity.strip('/')}"
    times: list[pa.Array] = []
    frames: list[pa.Array | None] = []
    samples: list[UInt8[ndarray, "n_bytes"]] = []
    meter: float = DEFAULT_METER
    for chunk in RrdReader(path).stream().filter(content=entity_path, components=[SAMPLE, *_STATIC_FIELDS]).to_chunks():
        batch: pa.RecordBatch = chunk.to_record_batch()
        if chunk.is_static:
            for field in set(batch.schema.names).intersection(_STATIC_FIELDS):
                for value in batch.column(field).flatten().to_pylist():
                    _check_linear_av1(field, value, f"{path} {entity_path}")
                    if field == METER:
                        meter = float(value)
        elif SAMPLE in batch.schema.names and timeline in batch.schema.names:
            times.append(batch.column(timeline))
            frames.append(batch.column("frame_index") if "frame_index" in batch.schema.names else None)
            samples += packet_views(pa.chunked_array([batch.column(SAMPLE)]))
    if not samples:
        raise ValueError(f"{path}: no {SAMPLE} on {entity_path} along {timeline}")
    times_ns: Int64[ndarray, "n"] = np.concatenate([column.cast(pa.int64()).to_numpy() for column in times])
    order: Int64[ndarray, "n"] = np.argsort(times_ns, kind="stable")
    frame_indices: Int64[ndarray, "n"] | None = (
        None
        if any(column is None for column in frames)
        else np.concatenate([column.cast(pa.int64()).to_numpy() for column in frames if column is not None])[order]
    )
    return DepthVideo(times_ns=times_ns[order], samples=[samples[index] for index in order], meter=meter, frame_indices=frame_indices)


def described(batch: rr.ComponentBatchMixin, field: str) -> rr.DescribedComponentBatch:
    """``batch`` under the descriptor ``DepthVideoStream:<field>``."""
    return batch.described(rr.ComponentDescriptor(f"DepthVideoStream:{field}", archetype=ARCHETYPE, component_type=batch.component_type()))


def static_components(
    *, meter: float, color_reference: str | None, depth_range: tuple[float, float] | None = None, point_fill_ratio: float | None = None
) -> list[rr.DescribedComponentBatch]:
    """Codec (AV1), codes per metre and, if set, the colour video whose frames colour the 3D cloud, the colormap's range
    in codes and the 3D points' fill ratio; logged once, static.

    The viewer's fallbacks cover the rest: the depth colormap, the full code range (without ``depth_range``), fill ratio 1
    (without ``point_fill_ratio``) and nearest filtering.
    """
    batches: list[rr.DescribedComponentBatch] = [
        described(rr.components.VideoCodecBatch([rr.components.VideoCodec.AV1]), "codec"),
        described(rr.components.DepthMeterBatch([meter]), "meter"),
    ]
    if color_reference is not None:
        batches.append(described(rr.components.EntityPathBatch([color_reference]), "color_reference"))
    if depth_range is not None:
        batches.append(described(rr.components.ValueRangeBatch([list(depth_range)]), "depth_range"))
    if point_fill_ratio is not None:
        batches.append(described(rr.components.FillRatioBatch([point_fill_ratio]), "point_fill_ratio"))
    return batches


def log_depth_video(
    recording: rr.RecordingStream,
    entity: str,
    samples: list[bytes],
    *,
    times_ns: Int64[ndarray, "n"],
    frame_indices: Int64[ndarray, "n"] | None,
    meter: float,
    color_reference: str | None,
    chunk_frames: int = DEPTH_CHUNK_FRAMES,
    depth_range: tuple[float, float] | None = None,
    point_fill_ratio: float | None = None,
    with_static: bool = True,
) -> None:
    """The static components and one AV1 sample per frame with its keyframe marker, on ``video_time`` (and ``frame_index``
    when ``frame_indices`` is given), ``chunk_frames`` per chunk.

    ``with_static=False`` leaves out the static components, for a writer that logs one stream in several calls and logged
    them with the first. ``depth_range`` fixes the colormap's range, in codes, for a dataset whose colours must match an earlier fixed scale;
    ``point_fill_ratio`` shrinks the 3D points (1 fills the gaps).
    The samples carry codes from :func:`codes_from_millimetres` at the same ``meter``: depth beyond ``CODE_MAX / meter`` is saturated at the top code.

    A chunk is what the catalog serves and the viewer fetches whole, so a frame should not cost the whole stream. Make
    ``chunk_frames`` a multiple of the GOP: then a seek never needs a second chunk to reach its keyframe.

    Raises:
        ValueError: The counts differ, the timestamps decrease (the viewer decodes in time order), the meter is not
            positive or ``color_reference`` is empty: the checks of depth-video-viewer's ``log_depth_video``.
    """
    if len(samples) != len(times_ns) or (frame_indices is not None and len(frame_indices) != len(samples)):
        frames: str = "no" if frame_indices is None else str(len(frame_indices))
        raise ValueError(f"{entity}: {len(samples)} samples for {len(times_ns)} timestamps and {frames} frame indices")
    if (np.diff(times_ns) < 0).any():
        raise ValueError(f"{entity}: timestamps decrease; the viewer would decode the samples out of order")
    if not meter > 0:
        raise ValueError(f"{entity}: meter must be positive, got {meter}")
    if color_reference is not None and not color_reference:
        raise ValueError(f"{entity}: color_reference must name an entity (got an empty path)")
    if with_static:
        rr.log(
            entity,
            static_components(meter=meter, color_reference=color_reference, depth_range=depth_range, point_fill_ratio=point_fill_ratio),
            static=True,
            recording=recording,
        )
    keyframes: list[bool] = [detect_gop_start(sample, rr.components.VideoCodec.AV1) for sample in samples]
    for start in range(0, len(samples), chunk_frames):
        rows: slice = slice(start, start + chunk_frames)
        indexes: list[rr.TimeColumn] = [rr.TimeColumn("video_time", duration=times_ns[rows].astype("timedelta64[ns]"))]
        if frame_indices is not None:
            indexes.append(rr.TimeColumn("frame_index", sequence=frame_indices[rows]))
        rr.send_columns(
            entity,
            indexes=indexes,
            columns=[
                described(rr.components.VideoSampleBatch(samples[rows]), "sample").partition(),
                described(rr.components.IsKeyframeBatch(keyframes[rows]), "is_keyframe").partition(),
            ],
            recording=recording,
        )


def encode_depth_av1(codes: Sequence[UInt16[ndarray, "h w"]], *, qp: int = DEPTH_QP, gop: int = DEPTH_GOP, scratch: Path | None = None) -> list[bytes]:
    """10-bit codes as AV1 NVENC at constant QP, no B-frames: one sample per frame, the codes in luma, flat chroma.

    ``scratch`` holds the encoder's IVF output until it is split (the system's temporary directory when ``None``).

    Raises:
        ValueError: No frames, frames of different sizes, or a code beyond ``CODE_MAX``.
        RuntimeError: The encoder fails or returns another sample count.
    """
    if not codes:
        raise ValueError("no depth frames to encode")
    height, width = codes[0].shape
    if any(frame.shape != (height, width) for frame in codes):
        raise ValueError(f"depth frames of different sizes; the first is {(height, width)}")
    deepest: int = max(int(frame.max(initial=0)) for frame in codes)
    if deepest > CODE_MAX:
        raise ValueError(f"depth codes reach {deepest}; the video holds {CODE_MAX + 1} codes")
    ffmpeg = resolve_ffmpeg()
    require_av1_nvenc(ffmpeg)
    chroma: bytes = (b"\x00\x02" * (height // 2 * width // 2)) * 2  # 512 = neutral 10-bit chroma, little-endian
    command: list[str] = [
        str(ffmpeg), "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-color_range", "pc",
        "-s", f"{width}x{height}", "-r", "30", "-i", "pipe:0", "-pix_fmt", "p010le", "-c:v", "av1_nvenc", "-preset", DEPTH_NVENC_PRESET,
        "-g", str(gop), "-bf", "0", "-rc", "constqp", "-qp", str(qp), "-color_range", "pc", "-f", "ivf", "-y",
    ]  # fmt: skip
    return encode_raw_to_ivf(
        command, lambda: (frame.astype("<u2", copy=False).tobytes() + chroma for frame in codes), count=len(codes), label="depth", scratch=scratch
    )


def encode_depth_batches(batches: Iterable[Sequence[UInt16[ndarray, "h w"]]], *, qp: int = DEPTH_QP, gop: int = DEPTH_GOP, scratch: Path | None = None) -> Iterator[tuple[slice, list[bytes]]]:
    """Double-buffered ``encode_depth_av1`` over consecutive batches, bounding memory to two batches."""
    pending, written = None, 0
    with ThreadPoolExecutor(max_workers=1) as encoder:
        for codes in batches:
            rows = slice(written, written := written + len(codes))
            fut: Future[list[bytes]] = encoder.submit(encode_depth_av1, codes, qp=qp, gop=gop, scratch=scratch)
            if pending is not None:
                yield pending[0], pending[1].result()
            pending = (rows, fut)
        if pending is not None:
            yield pending[0], pending[1].result()


def log_depth_batches(
    recording: rr.RecordingStream, entity: str, batches: Iterable[Sequence[UInt16[ndarray, "h w"]]], *,
    times_ns: Int64[ndarray, "n"], frame_indices: Int64[ndarray, "n"] | None, meter: float,
    color_reference: str | None, qp: int = DEPTH_QP, gop: int = DEPTH_GOP, chunk_frames: int = DEPTH_CHUNK_FRAMES,
    depth_range: tuple[float, float] | None = None, point_fill_ratio: float | None = None, scratch: Path | None = None,
) -> int:
    written = 0
    for rows, samples in encode_depth_batches(batches, qp=qp, gop=gop, scratch=scratch):
        if rows.stop > len(times_ns):
            raise ValueError(f"{entity}: depth frames exceed {len(times_ns)} timestamps")
        log_depth_video(recording, entity, samples, times_ns=times_ns[rows], frame_indices=None if frame_indices is None else frame_indices[rows], meter=meter, color_reference=color_reference, chunk_frames=chunk_frames, depth_range=depth_range, point_fill_ratio=point_fill_ratio, with_static=rows.start == 0)
        written = rows.stop
    return written
