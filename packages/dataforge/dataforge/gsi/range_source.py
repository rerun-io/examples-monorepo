"""GSI RoboCap-10k by ranged reads: only the chunks the converter reads, into a sparse file the unchanged converter opens.

An episode rrd ends with a 32-byte trailer (footer offset and length, a crc, ``RRF2FOOT``, version 1). The footer is protobuf;
each store's manifest in it is an (LZ4-block) Arrow IPC table that lists every chunk with its entity path, whether it is static,
and its byte offset and size. ``fetch_sparse`` reads the tail, takes the footer from it, and fetches the head up to the first
chunk plus every chunk ``source.fetched`` keeps, joining ranges closer than ``GAP_BYTES``: about 2.3 % of the bytes in 2.3 GETs.
The file gets its full size with holes where the videos are, so the converter's footer-indexed reads find every chunk they
read at its own offset. The rule and the converter's filters live together in ``dataforge.gsi.source``.

The footer walk is hand-made: rerun-sdk 0.46 shows no chunk byte offsets in Python. GSI's release is frozen (rerun-sdk 0.38
files), so its footer layout cannot change under this run; the trailer, the compression and the manifest's columns are all
checked, and anything else fails the episode loudly.

``RangeDownload`` is ``dataforge-ingest``'s ``EpisodeDownload`` on these reads (the Modal release job): ``streams`` keep-alive
sessions, one ETag per episode (``If-Match`` on every range after the first), and full-jitter backoff on throttling.
"""

import os
import random
import struct
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import requests

from dataforge.datasets.gsi_robocap_source import DownloadedEpisode, ManifestRow
from dataforge.gsi.source import fetched

TRAILER_BYTES: int = 32
"""``<footer offset u64> <footer length u64> <crc u32> RRF2FOOT <version u32>``, little-endian."""
TRAILER_MAGIC: bytes = b"RRF2FOOT"
TRAILER_VERSION: int = 1
TAIL_BYTES: int = 512 * 1024
"""The first read: the trailer and, for all but the largest episodes, the whole footer."""
GAP_BYTES: int = 256 * 1024
"""Ranges closer than this are fetched as one: a request costs ~120 ms, 256 KiB ~5 ms on the bucket's plateau."""
LZ4: int = 1
"""The manifest's compression code for an LZ4 block (0 is none)."""
MANIFEST_COLUMNS: tuple[str, ...] = ("chunk_entity_path", "chunk_is_static", "chunk_byte_offset", "chunk_byte_size")

ATTEMPTS: int = 8
"""Tries per range before the episode fails."""
BACKOFF_BASE_S: float = 0.5
BACKOFF_CAP_S: float = 30.0
TIMEOUT_S: tuple[float, float] = (5.0, 15.0)
"""Connect and read timeouts: a stalled request has no status code, so it is cut and retried."""
FINAL: frozenset[int] = frozenset({403, 404, 410, 412})
"""Answers a retry cannot change: gone, forbidden, or (412) the object changed under its ETag."""


class SourceChanged(RuntimeError):
    """The object's ETag or size differs between two reads of one episode, or from its manifest row."""


@dataclass(frozen=True, slots=True)
class ChunkSpan:
    """One chunk as the footer lists it."""

    entity_path: str
    is_static: bool
    offset: int
    size: int


@dataclass(frozen=True, slots=True)
class SparseEpisode:
    """One episode fetched by ranges into a sparse file."""

    rrd: Path
    etag: str
    """The object's ETag: every range was read from this version."""
    fetched_bytes: int
    requests: int
    retries: int
    throttled: int
    """Answers 429 or 503 among the retries."""


@dataclass
class Counters:
    """Requests of one episode, counted as they happen."""

    requests: int = 0
    retries: int = 0
    throttled: int = 0


def varint(data: bytes, at: int) -> tuple[int, int]:
    """A protobuf varint at ``at``: its value and the offset after it."""
    value: int = 0
    shift: int = 0
    while True:
        byte: int = data[at]
        at += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return value, at


def proto_fields(data: bytes) -> Iterator[tuple[int, int | bytes]]:
    """A protobuf message's fields in order: ``(number, value)``, a varint as int and the rest as bytes."""
    at: int = 0
    while at < len(data):
        key, at = varint(data, at)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, at = varint(data, at)
            yield number, value
        elif wire == 2:
            length, at = varint(data, at)
            yield number, data[at : at + length]
            at += length
        elif wire in (1, 5):
            width: int = 8 if wire == 1 else 4
            yield number, data[at : at + width]
            at += width
        else:
            raise ValueError(f"rrd footer: protobuf wire type {wire} is not one rerun writes")


def footer_location(tail: bytes, size: int) -> tuple[int, int]:
    """The footer's offset and length from the file's last bytes.

    Raises:
        ValueError: No ``RRF2FOOT`` version 1 trailer, or a footer outside the file.
    """
    trailer: bytes = tail[-TRAILER_BYTES:]
    offset, length, _crc = struct.unpack("<QQI", trailer[:20])
    version: int = struct.unpack("<I", trailer[28:])[0]
    if len(trailer) != TRAILER_BYTES or trailer[20:28] != TRAILER_MAGIC or version != TRAILER_VERSION:
        raise ValueError(f"no {TRAILER_MAGIC.decode()} v{TRAILER_VERSION} trailer (found {trailer[20:28]!r} v{version})")
    if offset + length > size - TRAILER_BYTES:
        raise ValueError(f"the footer ({offset}+{length}) does not fit a file of {size} bytes")
    return offset, length


def footer_chunks(footer: bytes) -> list[ChunkSpan]:
    """Every chunk of every store the footer lists (an episode has its recording and its blueprint).

    Raises:
        ValueError: A manifest with another compression or without the chunk columns.
    """
    chunks: list[ChunkSpan] = []
    for _, manifest in proto_fields(footer):
        assert isinstance(manifest, bytes)
        data: dict[int, int | bytes] = dict(proto_fields(dict(proto_fields(manifest))[4]))  # pyrefly: ignore[bad-argument-type]
        compression: int | bytes = data.get(1, 0)
        payload: int | bytes = data[2]
        assert isinstance(payload, bytes)
        if compression == LZ4:
            size: int | bytes = data[4]
            assert isinstance(size, int)
            payload = pa.decompress(payload, decompressed_size=size, codec="lz4_raw").to_pybytes()
        elif compression != 0:
            raise ValueError(f"rrd footer: manifest compression {compression} is not LZ4 or none")
        table: pa.Table = pa.ipc.open_stream(payload).read_all()
        missing: list[str] = [name for name in MANIFEST_COLUMNS if name not in table.column_names]
        if missing:
            raise ValueError(f"rrd footer: a manifest lacks {missing}")
        columns: list[list] = [table.column(name).to_pylist() for name in MANIFEST_COLUMNS]
        chunks += [ChunkSpan(path, static, offset, size) for path, static, offset, size in zip(*columns, strict=True)]
    return chunks


def fetch_ranges(chunks: list[ChunkSpan], tail_start: int) -> list[tuple[int, int]]:
    """Half-open byte ranges before ``tail_start`` (the tail is already read): the head up to the first chunk, then every
    chunk ``fetched`` keeps, joined when closer than ``GAP_BYTES`` (to each other or to the tail)."""
    wanted: list[tuple[int, int]] = [(0, min(chunk.offset for chunk in chunks))] if chunks else []
    wanted += [(chunk.offset, chunk.offset + chunk.size) for chunk in chunks if fetched(chunk.entity_path, is_static=chunk.is_static)]
    merged: list[tuple[int, int]] = []
    for start, stop in sorted(wanted):
        stop = min(stop, tail_start)
        if start >= stop:
            continue
        if merged and start - merged[-1][1] <= GAP_BYTES:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))
    if merged and tail_start - merged[-1][1] <= GAP_BYTES:
        merged[-1] = (merged[-1][0], tail_start)
    return merged


def backoff_s(attempt: int, rng: random.Random) -> float:
    """Full-jitter exponential backoff before retry ``attempt`` (0-based): uniform in [0, min(cap, base·2^attempt)]."""
    return rng.uniform(0.0, min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2**attempt))


@dataclass
class RangeReader:
    """Byte ranges of public objects over one keep-alive session per thread, retried with full-jitter backoff."""

    sleep: Callable[[float], None] = time.sleep
    rng: random.Random = field(default_factory=random.Random)
    local: threading.local = field(default_factory=threading.local)

    def session(self) -> requests.Session:
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        return self.local.session

    def read(self, url: str, start: int, stop: int, *, size: int, etag: str | None, counters: Counters) -> tuple[bytes, str]:
        """Bytes ``[start, stop)`` of ``url``, an object of ``size`` bytes, and its ETag.

        Every answer but a 206 whose ``Content-Range`` names exactly this range is retried (a zone rule can answer 200 with an
        HTML page), as are timeouts and resets, ``ATTEMPTS`` times in all; ``FINAL`` statuses are not.

        Raises:
            SourceChanged: ``If-Match`` failed (412), the answer names another ETag, or the object is not ``size`` bytes.
            RuntimeError: Every attempt failed, or a ``FINAL`` status.
        """
        headers: dict[str, str] = {"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"}
        if etag is not None:
            headers["If-Match"] = etag
        problem: str = ""
        for attempt in range(ATTEMPTS):
            if attempt:
                counters.retries += 1
                self.sleep(backoff_s(attempt - 1, self.rng))
            counters.requests += 1
            try:
                response: requests.Response = self.session().get(url, headers=headers, timeout=TIMEOUT_S)
                body: bytes = response.content
            except requests.RequestException as error:
                self.local.__dict__.pop("session", None)
                problem = f"{type(error).__name__}: {error}"
                continue
            if response.status_code == 412:
                raise SourceChanged(f"{url} changed: its ETag is no longer {etag}")
            if response.status_code in FINAL:
                raise RuntimeError(f"{url} bytes {start}-{stop - 1}: HTTP {response.status_code}")
            if response.status_code in (429, 503):
                counters.throttled += 1
            content_range: str = response.headers.get("Content-Range", "")
            answered: str = response.headers.get("ETag", "")
            if response.status_code == 206 and content_range.startswith("bytes ") and not content_range.endswith(f"/{size}"):
                raise SourceChanged(f"{url} is not {size} bytes, as its manifest row says (Content-Range {content_range!r})")
            if response.status_code == 206 and content_range == f"bytes {start}-{stop - 1}/{size}" and len(body) == stop - start:
                if etag is not None and answered and answered != etag:
                    raise SourceChanged(f"{url} changed: ETag {answered}, not {etag}")
                return body, answered
            problem = f"HTTP {response.status_code}, Content-Range {content_range!r}, {len(body)} bytes"
        raise RuntimeError(f"{url} bytes {start}-{stop - 1}: {ATTEMPTS} attempts failed, the last with {problem}")


def fetch_sparse(reader: RangeReader, url: str, size: int, dest: Path) -> SparseEpisode:
    """One episode into ``dest`` as a sparse file of ``size`` bytes holding the chunks ``fetched`` keeps.

    The file is written beside ``dest`` and renamed into place, so ``dest`` is whole or absent.

    Raises:
        SourceChanged: The object is not ``size`` bytes, has no ETag, or changed between two of its ranges.
        ValueError: The footer is not one this reader knows.
    """
    counters: Counters = Counters()
    tail_start: int = max(0, size - TAIL_BYTES)
    tail, etag = reader.read(url, tail_start, size, size=size, etag=None, counters=counters)
    if not etag:
        raise SourceChanged(f"{url} answered without an ETag: its ranges could come from two versions")
    pieces: list[tuple[int, bytes]] = [(tail_start, tail)]
    footer_offset, footer_length = footer_location(tail, size)
    if footer_offset < tail_start:
        head: bytes = reader.read(url, footer_offset, tail_start, size=size, etag=etag, counters=counters)[0]
        pieces.append((footer_offset, head))
        footer: bytes = (head + tail)[:footer_length]
        tail_start = footer_offset
    else:
        footer = tail[footer_offset - tail_start : footer_offset - tail_start + footer_length]
    for start, stop in fetch_ranges(footer_chunks(footer), tail_start):
        pieces.append((start, reader.read(url, start, stop, size=size, etag=etag, counters=counters)[0]))
    partial: Path = dest.with_name(f".{dest.name}.part")
    descriptor: int = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(descriptor, size)
        for offset, body in pieces:
            os.pwrite(descriptor, body, offset)
    finally:
        os.close(descriptor)
    os.replace(partial, dest)
    return SparseEpisode(dest, etag, sum(len(body) for _, body in pieces), counters.requests, counters.retries, counters.throttled)


ADMIT_POLL_S: float = 0.05
"""How often an episode the staging budget holds back asks again."""


@dataclass
class RangeDownload:
    """``dataforge-ingest``'s ``EpisodeDownload`` on ranged reads: each episode of ``rows`` lands in ``dest_dir`` as a sparse
    ``<episode_id>.rrd`` holding the chunks the converter reads, checked against its row's size (a sparse file has no sha256
    to check: the manifest's ETag pins the version instead). ``fetches`` keeps each landed episode's ``SparseEpisode``."""

    url: str
    """The public bucket (``GsiRobocapConfig.url``); a row's ``rrd_key`` hangs off it."""
    streams: int = 8
    """Episodes fetched at once, each on its own keep-alive session: ~3 episodes/s per stream from one host."""
    reader: RangeReader = field(default_factory=RangeReader)
    fetches: dict[str, SparseEpisode] = field(default_factory=dict)

    def __call__(
        self,
        rows: list[ManifestRow],
        dest_dir: Path,
        *,
        admit: Callable[[ManifestRow], bool],
        landed: Callable[[DownloadedEpisode], None],
        failed: Callable[[ManifestRow, Exception], None],
    ) -> None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        waiting: list[ManifestRow] = list(rows)
        running: dict[Future[SparseEpisode], ManifestRow] = {}
        with ThreadPoolExecutor(self.streams, thread_name_prefix="gsi-range") as pool:
            while waiting or running:
                while waiting and len(running) < self.streams and admit(waiting[0]):
                    row: ManifestRow = waiting.pop(0)
                    running[
                        pool.submit(fetch_sparse, self.reader, f"{self.url}/{row.rrd_key}", row.rrd_bytes, dest_dir / f"{row.episode_id}.rrd")
                    ] = row
                if not running:
                    time.sleep(ADMIT_POLL_S)
                    continue
                done, _ = wait(running, timeout=ADMIT_POLL_S if waiting else None, return_when=FIRST_COMPLETED)
                for future in done:
                    row = running.pop(future)
                    error: BaseException | None = future.exception()
                    if error is None:
                        self.fetches[row.episode_id] = future.result()
                        landed(DownloadedEpisode(dest_dir / f"{row.episode_id}.rrd", row))
                    elif isinstance(error, Exception):
                        failed(row, error)
                    else:
                        raise error
