"""Ranged reads of GSI's episodes into sparse files: the fetch rule covers every read of the converter, a hole is never read
(a converted sparse episode equals the whole one even with garbage in its holes), a missing chunk fails loudly, and the reader
retries what a retry can fix and stops on what it cannot."""

import hashlib
import random
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from test_gsi_robocap import EPISODE, episode_rrd

from dataforge.apis.compare_layers import compare_layers
from dataforge.datasets.gsi_robocap import GsiRobocapConfig, GsiRobocapDataset, episode_identity
from dataforge.datasets.gsi_robocap_source import DownloadedEpisode, ManifestRow
from dataforge.gsi import source
from dataforge.gsi.range_source import (
    ATTEMPTS,
    GAP_BYTES,
    ChunkSpan,
    Counters,
    RangeDownload,
    RangeReader,
    SourceChanged,
    fetch_ranges,
    fetch_sparse,
    footer_chunks,
    footer_location,
)

CPU_LAYERS: tuple[str, ...] = ("base", "pose", "projections", "actions")
KEY: str = f"RoboCap-10k/episodes/{EPISODE}.rrd"


@dataclass
class RangeBucket:
    """A loopback bucket that answers ranged GETs of the files under ``root`` as R2's public domain does (206, ``Content-Range``,
    ``ETag``, ``If-Match``), and first answers each request with the next of ``faults`` (``429``, ``html``: a zone page with
    status 200, ``short``: a cut body). ``ranges`` logs every range served."""

    root: Path
    etag: str = '"v1"'
    faults: list[str] = field(default_factory=list)
    ranges: list[tuple[int, int]] = field(default_factory=list)
    url: str = ""


@contextmanager
def serve_ranges(root: Path) -> Iterator[RangeBucket]:
    bucket: RangeBucket = RangeBucket(root)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def answer(self, status: int, body: bytes, headers: dict[str, str]) -> None:
            self.send_response(status)
            for name, value in {**headers, "Content-Length": str(len(body))}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path: Path = bucket.root / self.path.lstrip("/")
            if not path.is_file():
                self.answer(404, b"", {})
                return
            size: int = path.stat().st_size
            first, last = (int(value) for value in self.headers["Range"].removeprefix("bytes=").split("-"))
            fault: str | None = bucket.faults.pop(0) if bucket.faults else None
            if fault == "429":
                self.answer(429, b"slow down", {})
            elif fault == "html":
                self.answer(200, b"<html>challenge</html>", {"ETag": bucket.etag})
            elif self.headers.get("If-Match", bucket.etag) != bucket.etag:
                self.answer(412, b"", {})
            else:
                last = min(last, size - 1)
                with path.open("rb") as stream:
                    stream.seek(first)
                    body: bytes = stream.read(last + 1 - first)
                bucket.ranges.append((first, last + 1))
                if fault == "short":
                    body = body[: len(body) // 2]
                self.answer(206, body, {"Content-Range": f"bytes {first}-{last}/{size}", "ETag": bucket.etag})

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server: ThreadingHTTPServer = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    bucket.url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield bucket
    finally:
        server.shutdown()


@pytest.fixture
def range_bucket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[RangeBucket]:
    """The test episode in a bucket, with a tail and a gap small enough that the 145 KB episode keeps holes where its videos are."""
    monkeypatch.setattr("dataforge.gsi.range_source.TAIL_BYTES", 4096)
    monkeypatch.setattr("dataforge.gsi.range_source.GAP_BYTES", 64)
    (tmp_path / "bucket" / KEY).parent.mkdir(parents=True)
    (tmp_path / "bucket" / KEY).write_bytes(episode_rrd())
    with serve_ranges(tmp_path / "bucket") as bucket:
        yield bucket


def whole_episode(bucket: RangeBucket) -> bytes:
    return (bucket.root / KEY).read_bytes()


def quick_reader() -> RangeReader:
    return RangeReader(sleep=lambda _: None, rng=random.Random(0))


def test_the_fetch_rule_covers_every_read_of_the_converter() -> None:
    for entity in (*source.SHIPPED_TEMPORAL, *source.RIG_ENTITIES):
        assert source.fetched(entity.removesuffix("/**"), is_static=False), entity
        assert not entity.startswith(source.VIDEO_SUBTREE)
    assert source.fetched("/camera/left_front/image", is_static=True), "pinholes and rig_T_cam are static"
    assert not source.fetched("/camera/left_front/image", is_static=False), "video samples stay holes"
    assert not source.fetched("/camera", is_static=False), "GSI's own rig pose stays a hole"
    assert source.fetched("/cameraman", is_static=False)


def test_ranges_start_at_the_head_join_close_chunks_and_reach_the_tail() -> None:
    chunks: list[ChunkSpan] = [
        ChunkSpan("/hand/left", False, 100, 50),
        ChunkSpan("/camera/left_front/image", False, 150, 10 * GAP_BYTES),  # a video run: skipped
        ChunkSpan("/hand/right", False, 150 + 10 * GAP_BYTES, 50),
        ChunkSpan("/meta", True, 200 + 10 * GAP_BYTES, 50),
    ]
    tail: int = 300 + 20 * GAP_BYTES
    assert fetch_ranges(chunks, tail) == [(0, 150), (150 + 10 * GAP_BYTES, 250 + 10 * GAP_BYTES)]
    assert fetch_ranges(chunks, 260 + 10 * GAP_BYTES)[-1] == (150 + 10 * GAP_BYTES, 260 + 10 * GAP_BYTES), "a short gap to the tail joins it"


def test_a_file_without_the_footer_trailer_is_refused() -> None:
    data: bytes = episode_rrd()
    offset, length = footer_location(data[-32:], len(data))
    assert {chunk.entity_path for chunk in footer_chunks(data[offset : offset + length])} >= {"/hand/left/keypoints3d", "/camera/left_front/image"}
    with pytest.raises(ValueError, match="RRF2FOOT"):
        footer_location(data[:-4] + b"\x02\x00\x00\x00", len(data))
    with pytest.raises(ValueError, match="RRF2FOOT"):
        footer_location(b"\x00" * 64, 64)


def row_of(data: bytes) -> ManifestRow:
    return ManifestRow(EPISODE, KEY, len(data), hashlib.sha256(data).hexdigest(), 0.1, "Picks up a cup.", "shard-0000", 7)


def convert(rrd: Path, data: bytes, out: Path) -> dict[str, Path]:
    """The worker's conversion (``convert_layers``, the CPU layers) of one episode file."""
    dataset: GsiRobocapDataset = GsiRobocapConfig(root=rrd.parent).setup()
    targets: dict[str, Path] = {layer: out / layer / f"{EPISODE}.rrd" for layer in CPU_LAYERS}
    dataset.convert_layers(episode_identity(EPISODE), DownloadedEpisode(rrd, row_of(data)), targets)
    return targets


def fill_holes(sparse: Path, whole: bytes, fetched: list[tuple[int, int]], filler: bytes) -> None:
    """Overwrite every byte outside ``fetched`` with ``filler`` (repeated): a read of a hole then reads garbage, not zeros."""
    data: bytearray = bytearray((filler * (len(whole) // len(filler) + 1))[: len(whole)])
    for start, stop in fetched:
        data[start:stop] = whole[start:stop]
    sparse.write_bytes(bytes(data))


def test_a_sparse_episode_converts_to_the_same_layers_even_with_garbage_in_its_holes(range_bucket: RangeBucket, tmp_path: Path) -> None:
    whole: bytes = whole_episode(range_bucket)
    (tmp_path / "whole").mkdir()
    (tmp_path / "whole" / f"{EPISODE}.rrd").write_bytes(whole)
    fetched = fetch_sparse(quick_reader(), f"{range_bucket.url}/{KEY}", len(whole), tmp_path / f"{EPISODE}.rrd")
    assert fetched.etag == '"v1"' and fetched.fetched_bytes < len(whole) and fetched.requests == len(range_bucket.ranges)
    assert all(not source.fetched(chunk.entity_path, is_static=chunk.is_static) for chunk in chunks_in_holes(whole, range_bucket.ranges)), (
        "only skipped chunks are holes"
    )
    fill_holes(tmp_path / f"{EPISODE}.rrd", whole, range_bucket.ranges, bytes(random.Random(1).randbytes(4096)))
    expected: dict[str, Path] = convert(tmp_path / "whole" / f"{EPISODE}.rrd", whole, tmp_path / "out-whole")
    got: dict[str, Path] = convert(tmp_path / f"{EPISODE}.rrd", whole, tmp_path / "out-sparse")
    for layer in CPU_LAYERS:
        mismatches: list[str] = compare_layers(expected[layer], got[layer]).mismatches
        assert [mismatch for mismatch in mismatches if not mismatch.startswith(f"('/__properties/run_{layer}'")] == [], layer


def chunks_in_holes(whole: bytes, fetched: list[tuple[int, int]]) -> list[ChunkSpan]:
    offset, length = footer_location(whole[-32:], len(whole))
    return [chunk for chunk in footer_chunks(whole[offset : offset + length]) if not any(start <= chunk.offset < stop for start, stop in fetched)]


def test_a_missing_chunk_fails_the_conversion_loudly(range_bucket: RangeBucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    whole: bytes = whole_episode(range_bucket)
    monkeypatch.setattr(
        "dataforge.gsi.range_source.fetched", lambda path, *, is_static: source.fetched(path, is_static=is_static) and path != "/hand/left/mano"
    )
    fetch_sparse(quick_reader(), f"{range_bucket.url}/{KEY}", len(whole), tmp_path / f"{EPISODE}.rrd")
    with pytest.raises(Exception) as caught:  # noqa: PT011 — any error, as long as no layer comes out of a zero-filled read
        convert(tmp_path / f"{EPISODE}.rrd", whole, tmp_path / "out")
    assert not isinstance(caught.value, AssertionError)
    assert not any((tmp_path / "out" / layer / f"{EPISODE}.rrd").exists() for layer in CPU_LAYERS)


def test_throttling_a_zone_page_and_a_cut_body_are_retried_and_counted(range_bucket: RangeBucket) -> None:
    range_bucket.faults = ["429", "html", "short"]
    counters: Counters = Counters()
    body, etag = quick_reader().read(f"{range_bucket.url}/{KEY}", 0, 100, size=len(whole_episode(range_bucket)), etag=None, counters=counters)
    assert body == whole_episode(range_bucket)[:100] and etag == '"v1"'
    assert (counters.requests, counters.retries, counters.throttled) == (4, 3, 1)


def test_a_reader_gives_up_after_its_attempts(range_bucket: RangeBucket) -> None:
    range_bucket.faults = ["429"] * ATTEMPTS
    with pytest.raises(RuntimeError, match=f"{ATTEMPTS} attempts"):
        quick_reader().read(f"{range_bucket.url}/{KEY}", 0, 100, size=len(whole_episode(range_bucket)), etag=None, counters=Counters())


def test_a_changed_object_or_size_fails_the_episode(range_bucket: RangeBucket, tmp_path: Path) -> None:
    url: str = f"{range_bucket.url}/{KEY}"
    with pytest.raises(SourceChanged, match="ETag"):
        quick_reader().read(url, 0, 100, size=len(whole_episode(range_bucket)), etag='"v0"', counters=Counters())
    with pytest.raises(SourceChanged, match="manifest row"):  # one answer, no retry
        fetch_sparse(quick_reader(), url, len(whole_episode(range_bucket)) + 1, tmp_path / "x.rrd")
    with pytest.raises(RuntimeError, match="HTTP 404"):
        quick_reader().read(f"{range_bucket.url}/missing.rrd", 0, 100, size=100, etag=None, counters=Counters())
    assert not (tmp_path / "x.rrd").exists()


def test_the_range_download_lands_each_admitted_episode_and_reports_each_failure(range_bucket: RangeBucket, tmp_path: Path) -> None:
    whole: bytes = whole_episode(range_bucket)
    missing: ManifestRow = ManifestRow("ep_missing", "RoboCap-10k/episodes/ep_missing.rrd", 100, "0" * 64, 1.0, "t", "shard-0000", 8)
    asked: list[str] = []
    landed: list[DownloadedEpisode] = []
    failed: list[tuple[str, Exception]] = []

    def admit(row: ManifestRow) -> bool:
        asked.append(row.episode_id)
        return asked.count(row.episode_id) > 1  # each episode waits once for the budget

    download: RangeDownload = RangeDownload(range_bucket.url, streams=2, reader=quick_reader())
    download([row_of(whole), missing], tmp_path, admit=admit, landed=landed.append, failed=lambda row, error: failed.append((row.episode_id, error)))
    assert [episode.rrd for episode in landed] == [tmp_path / f"{EPISODE}.rrd"] and landed[0].row == row_of(whole)
    assert [episode for episode, _ in failed] == ["ep_missing"] and "404" in str(failed[0][1])
    assert download.fetches[EPISODE].etag == '"v1"' and (tmp_path / f"{EPISODE}.rrd").stat().st_size == len(whole)
