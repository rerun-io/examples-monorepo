"""Bounded-memory reads of a segment's ``VideoStream``s from a Rerun catalog: an index first, packets per time chunk.

A whole-column read of a 4 h, 6-camera RoboCap session is ~42 GB of packets, and decoding it used to hold them up to
three times over (the Arrow result, per-camera copies, a whole-stream MP4). This module reads the same packets in
pieces whose size does not depend on the session's length:

1. :func:`read_video_index`: every sample's timestamp and keyframe flag per stream, in time windows. The server reads
   the blobs of a window to answer it, so a window bounds what it holds; none are shipped.
2. :class:`CatalogVideoReader`: the streams cut into chunks of about ``chunk_s`` seconds. A chunk of a stream is a run
   of whole GOPs (it starts on a keyframe, and the next chunk starts on the next one), so each decodes alone and the
   chunks of a stream partition its samples: decoding chunk by chunk yields exactly the frames of one decoder over the
   whole stream. One query fetches a chunk of every stream.
3. :class:`ChunkedVideoDecoder` for random access, :func:`iter_chunks` and :class:`SharedChunks` for sequential reads
   with the next chunk fetched on a thread.

Two facts about the server decide the queries (rerun 0.42, ``rr.server.Server`` and ``rerun server``):

* The time filter must compare the index column with a literal of the column's own type. ``col(t).cast(int64)``
  is not pushed down: the server scans the whole recording for every query (a 30 s window of a 44 GB RoboCap base:
  56-130 s and 45 GB RSS, against 0.2-0.9 s and < 1 GB uncast).
* ``VideoStream:is_keyframe`` may be logged on keyframes only (dataforge's RoboCap converter does), and the codec is a
  static, so without its sample column a row cannot be attributed to a stream. The index therefore takes one query
  per stream (run concurrently); a chunk takes one query for all streams, split by the non-null sample column.
"""

import threading
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache, partial
from importlib.util import find_spec
from typing import TYPE_CHECKING, Literal, TypeAlias

import numpy as np
import pyarrow as pa
import rerun as rr
import torch
from datafusion import DataFrame, Expr, col, lit
from jaxtyping import Bool, Int64, Shaped, UInt8
from numpy import ndarray
from rerun.catalog import DatasetEntry, DatasetSelection
from torch import Tensor

from simplecv.catalog_rig_layout import POINTED_CLOCKS, VIDEO_POINTER, clock_component
from simplecv.catalog_video import catalog_codec, catalog_keyframes, packet_views
from simplecv.catalog_video_codec import CatalogCodecName, video_codec

if TYPE_CHECKING:
    from simplecv.packet_decode import StreamFrames

INDEX_WINDOW_S: float = 300.0
"""Seconds of every stream one index query covers. The server reads that window's blobs to answer it: 300 s of six
RoboCap cameras is ~0.9 GB; a 4 h session takes 49 windows (~1 min on a local server)."""
CHUNK_S: float = 30.0
"""Seconds of every stream in a chunk: about 90 MB for six RoboCap cameras (1080p fisheye, ~0.5 MB/s each)."""
CACHE_BYTES: int = 1 << 30
"""Whole chunks, least recently used out."""
SEQUENCE_FPS: int = 30
"""How a sequence timeline turns ``chunk_s`` and ``window_s`` into index units: it counts frames at this rate."""

DecodeRequest: TypeAlias = Literal["auto", "cuda", "cpu"]
DecodeDevice: TypeAlias = Literal["cpu", "cuda"]


@cache
def nvdec_unavailable_reason() -> str | None:
    """None when NVDEC can decode in this process; discovered once."""
    if find_spec("torchcodec") is None:
        return "this environment has no torchcodec"
    if not torch.cuda.is_available():
        return "torch sees no CUDA device"
    return None


_CPU_NOTICE_PRINTED: list[bool] = []
_CPU_NOTICE_LOCK: threading.Lock = threading.Lock()


def select_decode_device(requested: DecodeRequest = "auto") -> DecodeDevice:
    """NVDEC whenever CUDA is available; the CPU only without it, said once per process, never silently.

    Raises:
        ValueError: If ``cuda`` is requested and NVDEC is unavailable.
    """
    if requested == "cpu":
        return "cpu"
    reason: str | None = nvdec_unavailable_reason()
    if reason is None:
        return "cuda"
    if requested == "cuda":
        raise ValueError(f"NVDEC decoding is unavailable: {reason}")
    with _CPU_NOTICE_LOCK:
        if not _CPU_NOTICE_PRINTED:
            _CPU_NOTICE_PRINTED.append(True)
            print(f"simplecv: decoding on the CPU because NVDEC is unavailable: {reason}", flush=True)
    return "cpu"


@dataclass(frozen=True, slots=True)
class StreamIndex:
    """One stream's sample timestamps and keyframe flags, without the sample bytes."""

    entity: str
    """With a leading slash."""
    times: Shaped[ndarray, " n"]
    """Strictly increasing, in the timeline's own dtype."""
    keyframes: Bool[ndarray, " n"]
    """A null flag counts as false: RoboCap logs ``is_keyframe`` on keyframes only."""
    codec: CatalogCodecName
    """From ``VideoStream:codec``, logged as a static or on every sample."""

    @property
    def t_ns(self) -> Int64[ndarray, " n"]:
        """The times as nanoseconds, without a copy."""
        return self.times.view(np.int64)


@dataclass(frozen=True, slots=True)
class StreamPackets:
    """One stream's samples in one chunk: whole GOPs, the first a keyframe (unless the stream starts mid-GOP)."""

    first: int
    """Stream sample index of ``samples[0]``."""
    samples: list[UInt8[ndarray, " n_bytes"]]
    """Views into the chunk's Arrow buffers, which they keep alive."""
    keyframes: list[bool]
    """One per sample."""

    @property
    def lead(self) -> int:
        """Samples before the first keyframe: non-zero only in a stream's first chunk when the stream starts mid-GOP."""
        return next((position for position, key in enumerate(self.keyframes) if key), len(self.keyframes))


@dataclass(frozen=True, slots=True)
class VideoChunk:
    """Every stream's samples in one chunk, from one query."""

    index: int
    """Position in :attr:`CatalogVideoReader.starts`."""
    streams: tuple[StreamPackets, ...]
    """In the reader's stream order."""
    nbytes: int
    """The whole query result, which the packet views keep alive: it also holds the neighbouring chunks' samples that
    the union of the streams' spans reaches."""


def time_window(timeline: str, timeline_type: pa.DataType, first: int, last: int) -> Expr:
    """``first <= timeline <= last`` with literals of the column's own type: a cast column is not pushed down."""
    return (col(timeline) >= lit(pa.scalar(first, type=timeline_type))) & (col(timeline) <= lit(pa.scalar(last, type=timeline_type)))


def _entity_path(entity: str) -> str:
    return f"/{entity.strip('/')}"


def _units_per_second(timeline: str, timeline_type: pa.DataType) -> float:
    """Index units in a second: a temporal timeline's own unit, or :data:`SEQUENCE_FPS` frames on a sequence timeline."""
    if pa.types.is_duration(timeline_type) or pa.types.is_timestamp(timeline_type):
        return {"s": 1.0, "ms": 1e3, "us": 1e6, "ns": 1e9}[timeline_type.unit]
    if pa.types.is_integer(timeline_type):
        return float(SEQUENCE_FPS)
    raise ValueError(f"{timeline} is {timeline_type}, neither a temporal nor a sequence timeline")


def _stream_index(table: pa.Table, path: str, timeline: str, where: str) -> StreamIndex:
    """One stream's index from its rows (timeline, ``is_keyframe``, ``codec``), in timeline order."""
    times: Shaped[ndarray, " n"] = table[timeline].combine_chunks().to_numpy(zero_copy_only=False)
    if not len(times) or not np.all(np.diff(times.view(np.int64)) > 0):
        raise ValueError(f"{where} {path}: expected samples with strictly increasing timestamps")
    keyframes: Bool[ndarray, " n"] = np.asarray(catalog_keyframes(table[f"{path}:VideoStream:is_keyframe"]), dtype=bool)
    return StreamIndex(entity=path, times=times, keyframes=keyframes, codec=catalog_codec(table[f"{path}:VideoStream:codec"], f"{where} {path}"))


def _check_stream_columns(schema: pa.Schema, path: str, timeline: str, where: str) -> None:
    if f"{path}:VideoStream:sample" not in schema.names or f"{path}:VideoStream:is_keyframe" not in schema.names:
        raise ValueError(f"{where} {path}: expected samples with keyframe flags on {timeline}, the recording has none")
    if f"{path}:VideoStream:codec" not in schema.names:
        raise ValueError(f"{where} {path}: the video stream carries no codec, so its samples cannot be decoded")


@dataclass(frozen=True, slots=True)
class VideoSource:
    """Where a camera's video samples are, and the names that entity gives our clocks."""

    entity: str
    """The entity with ``VideoStream:sample``: the camera's own video path, or the one its pointer names."""
    clocks: dict[str, str]
    """Our clock name -> the target's; empty when the samples are at the camera's own path."""

    def clock(self, name: str) -> str:
        """The target's name for our clock ``name`` (``name`` itself when the pointer renames none)."""
        return self.clocks.get(name, name)


def video_sources(selection: DatasetEntry | DatasetSelection, paths: Sequence[str]) -> dict[str, VideoSource]:
    """Each camera video path's ``VideoSource``: its own samples, else the stream its static ``VideoFrameReference`` points
    at, with the clock names the pointer states (``clock_component``). Resolved once for every segment of ``selection``.

    Raises:
        ValueError: A pointer is empty, or the segments' pointers of one path disagree (named with their segments).
    """
    out: dict[str, VideoSource] = {}
    for path in map(_entity_path, paths):
        reader: DataFrame = selection.filter_contents([path]).reader(index=None)
        names: list[str] = reader.schema().names
        if f"{path}:VideoStream:sample" in names or f"{path}:{VIDEO_POINTER}" not in names:
            out[path] = VideoSource(path, {})
            continue
        columns: list[str] = [name for name in names if name.startswith(f"{path}:")]
        found: dict[tuple[str, tuple[tuple[str, str], ...]], list[str]] = {}
        for row in reader.select("rerun_segment_id", *columns).to_arrow_table().to_pylist():
            cells: dict[str, str] = {name.removeprefix(f"{path}:"): cell[0] for name, cell in row.items() if name != "rerun_segment_id" and cell}
            if VIDEO_POINTER not in cells:
                raise ValueError(f"{row['rerun_segment_id']} {path}: an empty video pointer")
            clocks: tuple[tuple[str, str], ...] = tuple((clock, cells[clock_component(clock)]) for clock in POINTED_CLOCKS if clock_component(clock) in cells)
            found.setdefault((_entity_path(cells[VIDEO_POINTER]), clocks), []).append(row["rerun_segment_id"])
        if len(found) != 1:
            raise ValueError(f"{path}: the segments point at different videos or clocks: {[(key, segments[:3]) for key, segments in found.items()]}")
        (entity, clocks), _ = found.popitem()
        out[path] = VideoSource(entity, dict(clocks))
    return out


def video_source(selection: DatasetEntry | DatasetSelection, path: str) -> VideoSource:
    """One camera video path's ``VideoSource`` (``video_sources``)."""
    return video_sources(selection, [path])[_entity_path(path)]


def dataset_clock(dataset: DatasetEntry, clock: str) -> str:
    """The name the dataset's videos give ``clock``: what every video pointer of every segment states (``clock_component``),
    else ``clock`` itself. Readers index video and labels together, so a dataset has one answer.

    Raises:
        ValueError: A pointer of some segment names no clock, or the pointers name different clocks (named with their segments).
    """
    component: str = clock_component(clock)
    pointers: list[str] = sorted({c.entity_path for c in dataset.schema().component_columns() if c.component == component})
    if not pointers:
        return clock
    table: pa.Table = dataset.filter_contents(pointers).reader(index=None).select("rerun_segment_id", *(f"{p}:{component}" for p in pointers)).to_arrow_table()
    found: dict[str, list[str]] = {}
    unnamed: list[str] = []
    for row in table.to_pylist():
        for name, cell in row.items():
            if name != "rerun_segment_id":
                where: str = f"{row['rerun_segment_id']} {name.removesuffix(f':{component}')}"
                found.setdefault(cell[0], []).append(where) if cell else unnamed.append(where)
    if unnamed or len(found) != 1:
        raise ValueError(f"the dataset's video pointers do not name one {clock}: {[(name, where[:3]) for name, where in found.items()]}, none: {unnamed[:3]}")
    return next(iter(found))


def read_video_index(
    dataset: DatasetEntry,
    segment_id: str,
    entities: Sequence[str],
    timeline: str,
    *,
    window_s: float = INDEX_WINDOW_S,
) -> tuple[StreamIndex, ...]:
    """Index every stream: one query per stream and window, the streams' queries run concurrently.

    Args:
        dataset: Dataset holding the segment.
        segment_id: Segment to read.
        entities: ``VideoStream`` entity paths, with or without a leading slash; a path holding a video pointer
            (``video_source``) is read at the entity it names.
        timeline: A temporal or a sequence timeline; on a dataset with video pointers, the one ``dataset_clock`` gives.
        window_s: Seconds per query; the server holds that window's blobs to answer it.

    Returns:
        One index per entity, in order; ``entity`` is where the samples are, for ``CatalogVideoReader``.

    Raises:
        ValueError: If a stream has no samples, no codec, or timestamps that do not strictly increase.
    """
    paths: list[str] = [_entity_path(entity) for entity in entities]
    selection = dataset.filter_segments(segment_id)
    ranges: pa.Table = selection.get_index_ranges().to_arrow_table()
    if ranges.num_rows != 1:
        raise ValueError(f"{segment_id}: expected one segment in the index ranges, got {ranges.num_rows}")

    def read_stream(camera_video: str) -> StreamIndex:
        source: VideoSource = video_source(selection, camera_video)
        if source.clock(timeline) != timeline:
            raise ValueError(
                f"{segment_id} {camera_video}: its video ({source.entity}) is on {source.clock(timeline)}, not {timeline}; "
                f"read the dataset on dataset_clock(dataset, {timeline!r})"
            )
        path: str = source.entity
        start: int = int(ranges[f"{timeline}:start"].combine_chunks().cast(pa.int64())[0].as_py())
        end: int = int(ranges[f"{timeline}:end"].combine_chunks().cast(pa.int64())[0].as_py())
        reader: DataFrame = selection.filter_contents([path]).reader(index=timeline)
        schema: pa.Schema = reader.schema()
        _check_stream_columns(schema, path, timeline, segment_id)
        columns: list[str] = [f"{path}:VideoStream:{component}" for component in ("is_keyframe", "codec")]
        timeline_type: pa.DataType = schema.field(timeline).type
        window_units: int = max(1, int(window_s * _units_per_second(timeline, timeline_type)))
        tables: list[pa.Table] = []
        for first in range(start, end + 1, window_units):
            window: Expr = time_window(timeline, timeline_type, first, min(first + window_units - 1, end))
            # The codec is a static on most recordings (then on every row) and a temporal on some; either way one uint32 a row.
            tables.append(reader.filter(window).select(timeline, *columns).to_arrow_table())
        return _stream_index(pa.concat_tables(tables), path, timeline, segment_id)

    with ThreadPoolExecutor(max_workers=len(paths), thread_name_prefix="video-index") as pool:
        futures: list[Future[StreamIndex]] = [pool.submit(read_stream, path) for path in paths]
        return tuple(future.result() for future in futures)


def read_video_indexes(
    dataset: DatasetEntry, segment_ids: Sequence[str], entities: Sequence[str], timeline: str, *, segments_per_query: int = 64
) -> dict[str, tuple[StreamIndex, ...]]:
    """Index every stream of many segments: one query per stream and batch of segments instead of several per segment.

    For episodes of minutes: a query has no time window, so the server reads each queried stream whole once (it reads the
    blobs to answer). Index hours-long sessions one at a time with :func:`read_video_index`, which windows its queries.

    Returns:
        Per segment, one index per entity in order.

    Raises:
        ValueError: If a segment lacks a stream, or a stream lacks keyframe flags or a codec, or its pointer names another
            clock than ``timeline``.
    """
    sources: dict[str, VideoSource] = video_sources(dataset.filter_segments(list(segment_ids)), entities)
    for camera_video, source in sources.items():
        if source.clock(timeline) != timeline:
            raise ValueError(f"{camera_video}: its video ({source.entity}) is on {source.clock(timeline)}, not {timeline}; read on dataset_clock(dataset, {timeline!r})")
    paths: list[str] = [source.entity for source in sources.values()]
    schema: pa.Schema = dataset.filter_contents(paths).reader(index=timeline).schema()  # once: per-segment schemas cost a dataset scan each
    for path in paths:
        _check_stream_columns(schema, path, timeline, "the dataset")

    def read_stream(batch: list[str], path: str) -> dict[str, StreamIndex]:
        columns: list[str] = [f"{path}:VideoStream:{component}" for component in ("is_keyframe", "codec")]
        table: pa.Table = (
            dataset.filter_segments(batch)
            .filter_contents([path])
            .reader(index=timeline)
            .select("rerun_segment_id", timeline, *columns)
            .to_arrow_table()
        )
        table = table.sort_by([("rerun_segment_id", "ascending"), (timeline, "ascending")])
        ids: ndarray = table["rerun_segment_id"].combine_chunks().to_numpy(zero_copy_only=False)
        bounds: list[int] = [0, *(np.flatnonzero(ids[1:] != ids[:-1]) + 1).tolist(), len(ids)]
        return {
            str(ids[lo]): _stream_index(table.slice(lo, hi - lo), path, timeline, str(ids[lo]))
            for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)
        }

    out: dict[str, tuple[StreamIndex, ...]] = {}
    with ThreadPoolExecutor(max_workers=len(paths), thread_name_prefix="video-index") as pool:
        for first in range(0, len(segment_ids), segments_per_query):
            batch: list[str] = list(segment_ids[first : first + segments_per_query])
            per_path: list[dict[str, StreamIndex]] = [future.result() for future in [pool.submit(read_stream, batch, path) for path in paths]]
            for segment in batch:
                missing: list[str] = [path for path, found in zip(paths, per_path, strict=True) if segment not in found]
                if missing:
                    raise ValueError(f"{segment}: no samples on {timeline} for {missing}")
                out[segment] = tuple(found[segment] for found in per_path)
    return out


def chunk_starts(streams: Sequence[StreamIndex], chunk_ns: int) -> Int64[ndarray, "n_bounds n_streams"]:
    """Chunk ``k`` of stream ``s`` is its samples ``[starts[k, s], starts[k + 1, s])``.

    Chunk ``k`` covers the time grid ``[t0 + k * chunk_ns, t0 + (k + 1) * chunk_ns)``, moved back per stream to the
    keyframe at or before each edge, so every chunk of a stream starts on a keyframe and the chunks partition it. The
    first chunk starts at sample 0 whatever it is; a chunk with no keyframe in its span is empty and the GOP stays
    whole in an earlier chunk, so a stream's GOP length bounds its chunks from below.

    Args:
        streams: The streams' indexes.
        chunk_ns: Grid step.

    Returns:
        ``n_chunks + 1`` rows: row 0 is all zeros, the last row each stream's sample count.

    Raises:
        ValueError: If a stream has no keyframe: nothing of it decodes, and it would be one chunk of the whole session.
    """
    t0: int = min(int(stream.t_ns[0]) for stream in streams)
    t_end: int = max(int(stream.t_ns[-1]) for stream in streams)
    n_chunks: int = max(1, -(-(t_end - t0 + 1) // chunk_ns))
    edges: Int64[ndarray, " n_inner"] = t0 + chunk_ns * np.arange(1, n_chunks, dtype=np.int64)
    columns: list[Int64[ndarray, " n_bounds"]] = []
    for stream in streams:
        keyframe_at: Int64[ndarray, " n_keyframes"] = np.flatnonzero(stream.keyframes).astype(np.int64)
        if not len(keyframe_at):
            raise ValueError(f"{stream.entity}: the stream has no keyframe, so none of it decodes")
        # Sample 0 for edges before the first keyframe; no running maximum needed, keyframe positions increase.
        position: Int64[ndarray, " n_inner"] = np.searchsorted(stream.t_ns[keyframe_at], edges, side="right") - 1
        inner: Int64[ndarray, " n_inner"] = np.where(position >= 0, keyframe_at[np.maximum(position, 0)], 0)
        columns.append(np.concatenate([[0], inner, [len(stream.t_ns)]]).astype(np.int64))
    return np.stack(columns, axis=1)


class CatalogVideoReader:
    """Memory is a few chunks, whatever the segment's length. :meth:`packets` and :meth:`fetch` are thread-safe."""

    def __init__(
        self,
        dataset: DatasetEntry,
        segment_id: str,
        streams: Sequence[StreamIndex],
        timeline: str,
        *,
        chunk_s: float = CHUNK_S,
        cache_bytes: int = CACHE_BYTES,
        timeline_type: pa.DataType | None = None,
    ) -> None:
        """Plan the chunks; nothing is fetched until a chunk is asked for.

        Args:
            dataset: Dataset holding the segment.
            segment_id: Segment to read.
            streams: From :func:`read_video_index`; chunks list the streams in this order.
            timeline: A temporal or a sequence timeline.
            chunk_s: Seconds of every stream per chunk.
            cache_bytes: What :meth:`packets` keeps; the most recent chunk is kept even when larger.
            timeline_type: The timeline column's Arrow type, when known (e.g. the index's ``times`` dtype was read once per
                dataset); None asks the server for this segment's schema.
        """
        if not streams:
            raise ValueError("a reader needs at least one stream")
        self.segment_id: str = segment_id
        self.streams: tuple[StreamIndex, ...] = tuple(streams)
        self.timeline: str = timeline
        self.cache_bytes: int = cache_bytes
        # The dataset, not a DataFrame built from it: a DataFrame that outlives its client's session fails to plan.
        self._dataset: DatasetEntry = dataset
        self.timeline_type: pa.DataType = timeline_type if timeline_type is not None else self._query().schema().field(timeline).type
        units: float = _units_per_second(timeline, self.timeline_type)
        self.starts: Int64[ndarray, "n_bounds n_streams"] = chunk_starts(self.streams, max(1, int(chunk_s * units)))
        self._cache: OrderedDict[int, VideoChunk] = OrderedDict()
        self._inflight: dict[int, Future[VideoChunk]] = {}
        self._cached_bytes: int = 0
        self._lock: threading.Lock = threading.Lock()
        self.fetched_bytes: int = 0
        """Refetches of evicted chunks included."""
        self.fetch_count: int = 0

    def _query(self) -> DataFrame:
        return self._dataset.filter_segments(self.segment_id).filter_contents([stream.entity for stream in self.streams]).reader(index=self.timeline)

    @property
    def num_chunks(self) -> int:
        """The same for every stream; a stream's chunk may be empty."""
        return len(self.starts) - 1

    def chunk_of(self, stream: int, sample: int) -> int:
        """The chunk holding a stream's sample index."""
        return int(np.searchsorted(self.starts[:, stream], sample, side="right")) - 1

    def fetch(self, chunk: int) -> VideoChunk:
        """One chunk of every stream in one query, not cached.

        Raises:
            ValueError: If a stream's fetched timestamps are not the ones its index lists for the chunk.
        """
        bounds: list[tuple[int, int]] = [(int(self.starts[chunk, s]), int(self.starts[chunk + 1, s])) for s in range(len(self.streams))]
        spans: list[tuple[int, int]] = [
            (int(stream.t_ns[first]), int(stream.t_ns[stop - 1])) for stream, (first, stop) in zip(self.streams, bounds, strict=True) if stop > first
        ]
        if not spans:
            return VideoChunk(index=chunk, streams=tuple(StreamPackets(first=first, samples=[], keyframes=[]) for first, _ in bounds), nbytes=0)
        columns: list[str] = [f"{stream.entity}:VideoStream:sample" for stream in self.streams]
        window: Expr = time_window(self.timeline, self.timeline_type, min(span[0] for span in spans), max(span[1] for span in spans))
        table: pa.Table = self._query().filter(window).select(self.timeline, *columns).to_arrow_table()
        times_ns: Int64[ndarray, " n_rows"] = table[self.timeline].combine_chunks().to_numpy(zero_copy_only=False).view(np.int64)
        packets: list[StreamPackets] = []
        for stream, (first, stop), column in zip(self.streams, bounds, columns, strict=True):
            samples: pa.ChunkedArray = table[column]
            valid: Bool[ndarray, " n_rows"] = samples.is_valid().to_numpy(zero_copy_only=False)
            own_ns: Int64[ndarray, " n_own"] = times_ns[valid]
            # The query spans every stream's chunk, so a stream's rows reach into its neighbouring chunks.
            lo: int = int(np.searchsorted(own_ns, stream.t_ns[first], side="left")) if stop > first else 0
            hi: int = lo + (stop - first)
            if not np.array_equal(own_ns[lo:hi], stream.t_ns[first:stop]):
                raise ValueError(
                    f"{self.segment_id} {stream.entity}: chunk {chunk} returned other samples than the index lists for [{first}, {stop})"
                )
            views: list[UInt8[ndarray, " n_bytes"]] = packet_views(samples)[lo:hi] if stop > first else []
            packets.append(StreamPackets(first=first, samples=views, keyframes=stream.keyframes[first:stop].tolist()))
        fetched: VideoChunk = VideoChunk(index=chunk, streams=tuple(packets), nbytes=table.nbytes)
        with self._lock:
            self.fetched_bytes += fetched.nbytes
            self.fetch_count += 1
        return fetched

    def packets(self, chunk: int) -> VideoChunk:
        """:meth:`fetch` through the byte-bounded cache, for random access; threads that miss one chunk at once share its fetch."""
        with self._lock:
            if chunk in self._cache:
                self._cache.move_to_end(chunk)
                return self._cache[chunk]
            owner: bool = chunk not in self._inflight
            if owner:
                self._inflight[chunk] = Future()
            pending: Future[VideoChunk] = self._inflight[chunk]
        if not owner:
            return pending.result()
        try:
            fetched: VideoChunk = self.fetch(chunk)
        except BaseException as error:
            with self._lock:
                del self._inflight[chunk]
            pending.set_exception(error)
            raise
        with self._lock:
            del self._inflight[chunk]
            self._cache[chunk] = fetched
            self._cached_bytes += fetched.nbytes
            while self._cached_bytes > self.cache_bytes and len(self._cache) > 1:
                _, evicted = self._cache.popitem(last=False)
                self._cached_bytes -= evicted.nbytes
        pending.set_result(fetched)
        return fetched


def iter_chunks(reader: CatalogVideoReader, chunks: Sequence[int]) -> Iterator[VideoChunk]:
    """The chunks in order, the next one fetched on a thread while the caller works on this one.

    Holds at most two fetched chunks besides the caller's; bypasses the reader's cache.
    """
    if not chunks:
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-read-ahead") as pool:
        pending: Future[VideoChunk] = pool.submit(reader.fetch, chunks[0])
        for following in chunks[1:]:
            current: VideoChunk = pending.result()
            pending = pool.submit(reader.fetch, following)
            yield current
        yield pending.result()


class SharedChunks:
    """Each stream walks its chunks at its own pace from one read-ahead (:func:`iter_chunks`) of every stream.

    A chunk is held until every stream has taken its part, so memory is the chunks between the slowest and the fastest
    stream, bounded by ``max_held``. Not thread-safe.
    """

    def __init__(self, reader: CatalogVideoReader, chunks: Sequence[int], *, max_held: int = 4) -> None:
        """Start the read-ahead.

        Args:
            reader: Where the chunks come from.
            chunks: Increasing.
            max_held: How far a stream may run ahead of the slowest one; further raises rather than hold the session.
        """
        self._chunks: list[int] = list(chunks)
        self._max_held: int = max_held
        self._source: Iterator[VideoChunk] = iter_chunks(reader, self._chunks)
        self._streams: int = len(reader.streams)
        self._held: dict[int, tuple[VideoChunk, set[int]]] = {}

    @property
    def held(self) -> int:
        """Fetched chunks that some stream has not taken yet."""
        return len(self._held)

    def _take(self, chunk: int, stream: int) -> StreamPackets:
        while chunk not in self._held:
            if len(self._held) >= self._max_held:
                raise ValueError(f"stream {stream} is {self._max_held} chunks ahead of the slowest stream; walk the streams together")
            fetched: VideoChunk = next(self._source)
            self._held[fetched.index] = (fetched, set())
        held: tuple[VideoChunk, set[int]] = self._held[chunk]
        held[1].add(stream)
        if len(held[1]) == self._streams:
            del self._held[chunk]
        return held[0].streams[stream]

    def stream(self, stream: int) -> Iterator[StreamPackets]:
        """One stream's packets of each chunk, in order."""
        for chunk in self._chunks:
            yield self._take(chunk, stream)


def _samples_from(reader: CatalogVideoReader, stream: int, keyframe: int) -> list[UInt8[ndarray, " n_bytes"]]:
    """A stream's samples from ``keyframe`` to the end of its chunk."""
    packets: StreamPackets = reader.packets(reader.chunk_of(stream, keyframe)).streams[stream]
    return packets.samples[keyframe - packets.first :]


class ChunkedVideoDecoder:
    """One stream's frames by sample index, decoded from the chunks that hold them (``packet_decode.StreamFrames``, spans =
    chunks).

    The same frames as one decoder over the whole stream, because every chunk starts on a keyframe. One packet window
    stays open between calls: a request that goes on forward (in sample order, no whole GOP skipped) continues it, so
    single reads in sample order decode each sample once; any other request opens a window on the keyframe before it.
    """

    def __init__(self, reader: CatalogVideoReader, stream: int, device: torch.device) -> None:
        """Nothing is fetched until frames are asked for.

        Args:
            reader: Share one between a rig's decoders: one query then serves every stream's chunk.
            stream: Position of the stream in the reader.
            device: ``cuda`` decodes on NVDEC (a pixel format NVDEC cannot decode raises).
        """
        self.reader: CatalogVideoReader = reader
        self.stream: int = stream
        self.device: torch.device = device
        # Quoted: an attribute annotation is evaluated, and the CPU lanes import this module without torchcodec.
        self._frames: "StreamFrames | None" = None
        """This decoder reads one stream of one segment, a single run (built on first use)."""

    @property
    def index(self) -> StreamIndex:
        """The stream's sample times and flags; sample ``i`` is ``index.times[i]``."""
        return self.reader.streams[self.stream]

    def __len__(self) -> int:
        return len(self.index.times)

    def get_frames_at(self, indices: Sequence[int]) -> UInt8[Tensor, "n 3 h w"]:
        """In the order asked, repeats allowed.

        Raises:
            IndexError: If an index is outside the stream.
            ValueError: If ``device`` is CUDA and NVDEC cannot decode the stream's pixel format.
        """
        from simplecv.packet_decode import StreamFrames

        wanted: Int64[ndarray, " n"] = np.asarray(indices, dtype=np.int64)
        count: int = len(self.index.t_ns)
        if wanted.size and (wanted.min() < 0 or wanted.max() >= count):
            raise IndexError(f"{self.index.entity}: sample indices must be in [0, {count})")
        if self._frames is None:
            # Bound to the reader and the stream, not to this decoder: a lookup that holds the decoder makes a cycle.
            self._frames = StreamFrames(
                self.index.codec,
                self.device,
                self.index.keyframes,
                partial(self.reader.chunk_of, self.stream),
                partial(_samples_from, self.reader, self.stream),
                self.index.entity,
            )
        unique: Int64[ndarray, " u"] = np.unique(wanted)
        frames: list[UInt8[Tensor, "3 h w"]] = self._frames.rgb_at(unique.tolist())
        if not frames:
            return torch.empty((0, 3, 0, 0), dtype=torch.uint8, device=self.device)
        stacked: UInt8[Tensor, "u 3 h w"] = torch.stack(frames)
        if np.array_equal(unique, wanted):
            return stacked
        return stacked[torch.from_numpy(np.searchsorted(unique, wanted)).to(stacked.device)]

    def get_frame_at(self, index: int) -> UInt8[Tensor, "3 h w"]:
        """One frame; a run of single reads in sample order decodes each sample once."""
        return self.get_frames_at([index])[0]

    def close(self) -> None:
        """Close the open window and let go of the packet decoder; call it on the thread that decodes."""
        if self._frames is not None:
            self._frames.close()


def open_decoders(
    dataset: DatasetEntry,
    segment_id: str,
    entities: Sequence[str],
    timeline: str,
    device: torch.device,
    *,
    chunk_s: float = CHUNK_S,
    streams: Sequence[StreamIndex] | None = None,
) -> tuple[ChunkedVideoDecoder, ...]:
    """Index the streams and open one decoder each over a shared reader, so one query serves every stream's chunk.

    ``streams`` (from :func:`read_video_indexes`, replacing ``entities``) skips the index queries and the reader's schema query: the
    timeline type is the index times' own.
    """
    timeline_type: pa.DataType | None = None
    if streams is None:
        streams = read_video_index(dataset, segment_id, entities, timeline)
    else:
        timeline_type = pa.from_numpy_dtype(streams[0].times.dtype)
    reader: CatalogVideoReader = CatalogVideoReader(dataset, segment_id, streams, timeline, chunk_s=chunk_s, timeline_type=timeline_type)
    return tuple(ChunkedVideoDecoder(reader, position, device) for position in range(len(reader.streams)))


def relay_video(reader: CatalogVideoReader, targets: Sequence[str], first: int, last: int, *, recording: rr.RecordingStream | None = None) -> int:
    """Re-log each stream's stored samples at its target over ``[first, last]``, never decoded, a chunk at a time.

    Each stream's window opens on its keyframe at or before ``first`` (the stream's first keyframe when none is): a
    decoder cannot start mid-GOP. Index values keep the timeline's kind (duration, timestamp or sequence).

    Returns:
        Samples logged, over every stream.
    """
    ranges: list[tuple[int, int]] = []
    for target, stream in zip(targets, reader.streams, strict=True):
        keyframe_at: Int64[ndarray, " k"] = np.flatnonzero(stream.keyframes)
        anchors: Int64[ndarray, " a"] = keyframe_at[stream.t_ns[keyframe_at] <= first]
        ranges.append((int(anchors[-1]) if len(anchors) else int(keyframe_at[0]), int(np.searchsorted(stream.t_ns, last, side="right"))))
        rr.log(target, rr.VideoStream(codec=video_codec(stream.codec)), static=True, recording=recording)
    wanted: list[int] = [position for position, (start, stop) in enumerate(ranges) if stop > start]
    if not wanted:
        return 0
    chunks: range = range(
        min(reader.chunk_of(position, ranges[position][0]) for position in wanted),
        max(reader.chunk_of(position, ranges[position][1] - 1) for position in wanted) + 1,
    )
    kind: str = (
        "duration" if pa.types.is_duration(reader.timeline_type) else "timestamp" if pa.types.is_timestamp(reader.timeline_type) else "sequence"
    )
    logged: int = 0
    for chunk in iter_chunks(reader, chunks):
        for target, stream, packets, (start, stop) in zip(targets, reader.streams, chunk.streams, ranges, strict=True):
            lo: int = max(start, packets.first) - packets.first
            hi: int = min(stop, packets.first + len(packets.samples)) - packets.first
            if hi <= lo:
                continue
            times: Shaped[ndarray, " m"] = stream.times[packets.first + lo : packets.first + hi]
            rr.send_columns(
                target,
                indexes=[rr.TimeColumn(reader.timeline, **{kind: times})],
                columns=rr.VideoStream.columns(sample=packets.samples[lo:hi], is_keyframe=packets.keyframes[lo:hi]),
                recording=recording,
            )
            logged += hi - lo
    return logged


__all__ = (
    "CatalogVideoReader",
    "ChunkedVideoDecoder",
    "SharedChunks",
    "StreamIndex",
    "StreamPackets",
    "VideoChunk",
    "chunk_starts",
    "iter_chunks",
    "open_decoders",
    "read_video_index",
    "read_video_indexes",
    "relay_video",
    "select_decode_device",
    "time_window",
)
