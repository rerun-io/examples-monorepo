"""Unit and network integration tests for the fast GSI RoboCap-10k downloader: range planning, keep-alive reuse,
no-HEAD verified fetches, throughput-floor retry, speculative hedging, manifest filtering/caching, and ``iter_download``."""

from __future__ import annotations

import hashlib
import threading
import time
import tracemalloc
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_gsi_robocap import EPISODE, episode_rrd  # pyrefly: ignore[missing-import]

from dataforge import transports
from dataforge.datasets import gsi_robocap, gsi_robocap_source
from dataforge.datasets.gsi_robocap import (
    DownloadedEpisode,
    GsiRobocapConfig,
    GsiRobocapDataset,
    fetch_manifest,
)
from dataforge.datasets.gsi_robocap_source import MANIFEST_COLUMNS, ManifestRow, manifest_rows
from dataforge.transports import (
    ByteRange,
    FetchFailure,
    FetchJob,
    FetchReport,
    FetchResult,
    FileIntegrity,
    IntegrityError,
    RangeFetchConfig,
    iter_verified_many,
    order_jobs,
    plan_ranges,
)


@dataclass(frozen=True, slots=True)
class RecordedRequest:
    """One HTTP request observed by the local test server."""

    method: str
    path: str
    range_header: str | None
    connection_id: int


@dataclass
class LoopbackHttpServer:
    """Loopback HTTP/1.1 keep-alive server with programmable range, ETag, trickle and stall injection."""

    base_url: str
    requests: list[RecordedRequest] = field(default_factory=list)
    connections_opened: int = 0
    etags: dict[str, str] = field(default_factory=dict)
    bodies: dict[str, bytes] = field(default_factory=dict)


@contextmanager
def run_test_server(
    bodies: dict[str, bytes],
    *,
    etags: dict[str, str] | None = None,
    honor_ranges: bool = True,
    on_get: Callable[[str, str | None, int, BaseHTTPRequestHandler, bytes], bool] | None = None,
) -> Iterator[LoopbackHttpServer]:
    """Serve ``bodies`` over HTTP/1.1 keep-alive on loopback; ``on_get`` may override a GET response and return True."""
    lock: threading.Lock = threading.Lock()
    state: LoopbackHttpServer = LoopbackHttpServer(base_url="", bodies=dict(bodies), etags=dict(etags or {}))
    get_counts: dict[tuple[str, str | None], int] = {}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        _conn_id: int = 0

        def setup(self) -> None:
            super().setup()
            with lock:
                state.connections_opened += 1
                self._conn_id = state.connections_opened

        def _record(self) -> bytes | None:
            with lock:
                state.requests.append(
                    RecordedRequest(
                        method=self.command,
                        path=self.path,
                        range_header=self.headers.get("Range"),
                        connection_id=self._conn_id,
                    )
                )
                return state.bodies.get(self.path)

        def _send_404(self) -> None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_HEAD(self) -> None:
            whole: bytes | None = self._record()
            if whole is None:
                self._send_404()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(whole)))
            if honor_ranges:
                self.send_header("Accept-Ranges", "bytes")
            with lock:
                etag: str | None = state.etags.get(self.path)
            if etag is not None:
                self.send_header("ETag", etag)
            self.end_headers()

        def do_GET(self) -> None:
            whole: bytes | None = self._record()
            if whole is None:
                self._send_404()
                return
            range_header: str | None = self.headers.get("Range")
            with lock:
                key: tuple[str, str | None] = (self.path, range_header)
                attempt_num: int = get_counts.get(key, 0) + 1
                get_counts[key] = attempt_num
                etag: str | None = state.etags.get(self.path)

            if_match: str | None = self.headers.get("If-Match")
            if if_match is not None and if_match != etag:
                self.send_response(412)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if range_header is not None and honor_ranges:
                spec: str = range_header.removeprefix("bytes=")
                start_str, end_str = spec.split("-", 1)
                start: int = int(start_str)
                end: int = int(end_str) if end_str else len(whole) - 1
                payload: bytes = whole[start : end + 1]
                is_partial: bool = True
            else:
                start = 0
                end = len(whole) - 1
                payload = whole
                is_partial = False

            if on_get is not None and on_get(self.path, range_header, attempt_num, self, payload):
                return

            self.send_response(206 if is_partial else 200)
            if is_partial:
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(whole)}")
            if etag is not None:
                self.send_header("ETag", etag)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server: ThreadingHTTPServer = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread: threading.Thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state.base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _integrity(data: bytes) -> FileIntegrity:
    return FileIntegrity(len(data), "sha256", hashlib.sha256(data).hexdigest())


def _manifest_table(entries: list[tuple[str, bytes]]) -> pa.Table:
    return pa.table(
        {
            "episode_id": [ep for ep, _ in entries],
            "rrd_key": [f"RoboCap-10k/episodes/{ep}.rrd" for ep, _ in entries],
            "rrd_bytes": [len(data) for _, data in entries],
            "rrd_sha256": [hashlib.sha256(data).hexdigest() for _, data in entries],
            "duration_s": [1.0 + i for i, _ in enumerate(entries)],
            "task": [f"Task {i}" for i, _ in enumerate(entries)],
            "hf_shard": ["shard-0000"] * len(entries),
            "hf_episode_index": list(range(len(entries))),
        }
    )


# ── Range planning and job ordering ──────────────────────────────────────────


def test_plan_ranges_splits_boundaries_and_handles_edge_sizes() -> None:
    assert plan_ranges(0, 1024) == []
    assert plan_ranges(1, 1024) == [ByteRange(0, 0)]
    assert plan_ranges(1024, 1024) == [ByteRange(0, 1023)]

    ranges: list[ByteRange] = plan_ranges(2 * 1024 + 5, 1024)
    assert ranges == [ByteRange(0, 1023), ByteRange(1024, 2047), ByteRange(2048, 2052)]
    assert [r.length for r in ranges] == [1024, 1024, 5]
    assert [r.header for r in ranges] == ["bytes=0-1023", "bytes=1024-2047", "bytes=2048-2052"]

    with pytest.raises(ValueError, match="range_bytes"):
        plan_ranges(100, 0)
    with pytest.raises(ValueError, match="size_bytes"):
        plan_ranges(-1, 1024)


def test_order_jobs_sorts_largest_first_stably(tmp_path: Path) -> None:
    jobs: list[FetchJob] = [
        FetchJob("http://x/small", tmp_path / "small", FileIntegrity(10, None, None)),
        FetchJob("http://x/big_a", tmp_path / "big_a", FileIntegrity(500, None, None)),
        FetchJob("http://x/mid", tmp_path / "mid", FileIntegrity(100, None, None)),
        FetchJob("http://x/big_b", tmp_path / "big_b", FileIntegrity(500, None, None)),
    ]
    assert [j.dest.name for j in order_jobs(jobs, largest_first=True)] == ["big_a", "big_b", "mid", "small"]
    assert [j.dest.name for j in order_jobs(jobs, largest_first=False)] == ["small", "big_a", "mid", "big_b"]


def test_range_fetch_config_validates_bounds() -> None:
    with pytest.raises(ValueError, match="positive"):
        RangeFetchConfig(range_bytes=0)
    with pytest.raises(ValueError, match="non-negative"):
        RangeFetchConfig(min_rate_bytes_per_s=-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        RangeFetchConfig(hedge_delay_s=-0.1)


def test_the_shared_defaults_are_neutral_and_gsi_downloads_with_its_bucket_tuning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Other datasets' servers get no rate floor, no hedging and the module's retry waits; GSI passes its own tuning."""
    default: RangeFetchConfig = RangeFetchConfig()
    assert (default.min_rate_bytes_per_s, default.hedge_delay_s, default.retry_backoff_s) == (0.0, 0.0, transports.RETRY_BACKOFF_S)
    seen: list[RangeFetchConfig | None] = []

    def capture(jobs: list[FetchJob], **kwargs: object) -> Iterator[FetchResult]:
        seen.append(kwargs["config"])  # pyrefly: ignore[bad-argument-type]
        yield from ()

    monkeypatch.setattr(transports, "iter_verified_many", capture)
    dataset = GsiRobocapConfig(root=tmp_path).setup()
    assert isinstance(dataset, GsiRobocapDataset)
    assert list(dataset.iter_download([], tmp_path)) == [] and seen == [gsi_robocap.BUCKET_FETCH]
    assert gsi_robocap.BUCKET_FETCH.min_rate_bytes_per_s > 0 and gsi_robocap.BUCKET_FETCH.hedge_delay_s > 0


# ── Keep-alive, no HEAD, parallel ranges, largest first, fallback & spill ────


def test_iter_verified_many_reuses_connections_skips_head_and_splits_ranges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transports, "content_digest", lambda *_: pytest.fail("staged file was read back to hash"))
    big: bytes = bytes(i % 251 for i in range(64 * 1024 + 13))
    med: bytes = bytes((i * 3) % 251 for i in range(10 * 1024))
    small_a: bytes = b"alpha" * 500
    small_b: bytes = b"beta" * 500
    bodies: dict[str, bytes] = {"/small_a.bin": small_a, "/big.bin": big, "/small_b.bin": small_b, "/med.bin": med}

    report: FetchReport = FetchReport()
    cfg: RangeFetchConfig = RangeFetchConfig(range_bytes=16 * 1024, hedge_delay_s=0.0, min_rate_bytes_per_s=0.0)
    with run_test_server(bodies) as server:
        jobs: list[FetchJob] = [FetchJob(f"{server.base_url}{path}", tmp_path / path[1:], _integrity(data)) for path, data in bodies.items()]
        results: list[FetchResult] = list(iter_verified_many(jobs, workers=2, report=report, timeout_s=5.0, config=cfg))

    assert len(results) == 4 and all(r.fetched for r in results)
    assert (report.fetched, report.skipped, report.fetched_bytes) == (4, 0, sum(len(b) for b in bodies.values()))
    assert not any(req.method == "HEAD" for req in server.requests), "known-size verified downloads must never issue HEAD"
    assert "/big.bin" in [req.path for req in server.requests[:2]], "largest file must start first (on one of the 2 workers)"

    big_ranges: list[str | None] = [req.range_header for req in server.requests if req.path == "/big.bin"]
    assert len(big_ranges) == 5 and all(r is not None for r in big_ranges), "big file splits into 5 parallel Range GETs"
    used_connections: set[int] = {req.connection_id for req in server.requests}
    assert len(server.requests) == 8 and server.connections_opened <= 2 and len(used_connections) <= 2, "keep-alive sessions reuse connections across requests"

    for path, data in bodies.items():
        landed: Path = tmp_path / path[1:]
        assert landed.read_bytes() == data
        assert (landed.stat().st_mode & 0o777) == 0o644
    assert not list(tmp_path.glob("*.part"))


def test_iter_verified_many_falls_back_when_server_ignores_ranges(tmp_path: Path) -> None:
    big: bytes = bytes(i % 239 for i in range(50 * 1024))
    cfg: RangeFetchConfig = RangeFetchConfig(range_bytes=16 * 1024, hedge_delay_s=0.0, min_rate_bytes_per_s=0.0)
    with run_test_server({"/big.bin": big}, honor_ranges=False) as server:
        jobs: list[FetchJob] = [FetchJob(f"{server.base_url}/big.bin", tmp_path / "big.bin", _integrity(big))]
        results: list[FetchResult] = list(iter_verified_many(jobs, workers=3, timeout_s=5.0, config=cfg))
    assert len(results) == 1 and results[0].fetched
    assert (tmp_path / "big.bin").read_bytes() == big


def test_a_server_that_answers_200_to_range_streams_the_file_to_disk_in_bounded_memory(tmp_path: Path) -> None:
    """The fallback is one plain GET streamed in blocks (``stream_to``), never the whole body in a list: memory stays far
    below the file size. The first plain GET breaks off half way; the retry still delivers the exact bytes."""
    big: bytes = bytes((i * 13) % 251 for i in range(24 * 1024 * 1024))
    broke: list[bool] = []

    def break_first_plain_get(path: str, range_header: str | None, attempt: int, handler: BaseHTTPRequestHandler, payload: bytes) -> bool:
        if broke:
            return False
        broke.append(True)
        handler.send_response(200)
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(memoryview(payload)[: len(payload) // 2])  # no copy: tracemalloc sees this process, server included
        handler.wfile.flush()
        handler.close_connection = True
        return True

    cfg: RangeFetchConfig = RangeFetchConfig(range_bytes=1024 * 1024, retry_backoff_s=(0.0,))
    with run_test_server({"/big.bin": big}, honor_ranges=False, on_get=break_first_plain_get) as server:
        jobs: list[FetchJob] = [FetchJob(f"{server.base_url}/big.bin", tmp_path / "big.bin", _integrity(big))]
        tracemalloc.start()
        try:
            results: list[FetchResult] = list(iter_verified_many(jobs, workers=4, timeout_s=5.0, config=cfg))
            peak: int = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert len(results) == 1 and (tmp_path / "big.bin").read_bytes() == big
    assert peak < len(big) // 3, f"the fallback held {peak / 1e6:.1f} MB for a {len(big) / 1e6:.1f} MB file"
    assert not list(tmp_path.glob("*.part*"))


def test_fetch_verified_many_resumes_a_large_partial_file_on_one_stream(tmp_path: Path) -> None:
    """EuRoC's and TUM VI's archives: a ``.part`` an earlier run left is resumed with one ``Range: bytes=<have>-`` GET."""
    data: bytes = bytes((i * 17) % 251 for i in range(3 * 1024 * 1024 + 5))
    dest: Path = tmp_path / "archive.zip"
    dest.with_name("archive.zip.part").write_bytes(data[: 2 * 1024 * 1024])
    report: FetchReport = FetchReport()
    with run_test_server({"/archive.zip": data}) as server:
        transports.fetch_verified_many([FetchJob(f"{server.base_url}/archive.zip", dest, _integrity(data))], workers=4, report=report)
    assert dest.read_bytes() == data and (report.fetched, report.skipped) == (1, 0)
    assert [request.range_header for request in server.requests if request.method == "GET"] == [f"bytes={2 * 1024 * 1024}-"]


def test_iter_verified_many_handles_hash_buffer_spill_cleanly(tmp_path: Path) -> None:
    big: bytes = bytes((i * 7) % 251 for i in range(64 * 1024))
    cfg: RangeFetchConfig = RangeFetchConfig(range_bytes=16 * 1024, hedge_delay_s=0.0, min_rate_bytes_per_s=0.0, max_hash_buffer_bytes=0)
    with run_test_server({"/big.bin": big}) as server:
        jobs: list[FetchJob] = [FetchJob(f"{server.base_url}/big.bin", tmp_path / "big.bin", _integrity(big))]
        results: list[FetchResult] = list(iter_verified_many(jobs, workers=4, timeout_s=5.0, config=cfg))
    assert len(results) == 1 and (tmp_path / "big.bin").read_bytes() == big


# ── Throughput-floor cancellation/retry and speculative hedging ──────────────


def test_slow_stream_below_rate_floor_is_cancelled_and_retried(tmp_path: Path) -> None:
    data: bytes = bytes(i % 251 for i in range(32 * 1024))
    trickle_aborted: threading.Event = threading.Event()

    def trickle_first(path: str, range_header: str | None, attempt: int, handler: BaseHTTPRequestHandler, payload: bytes) -> bool:
        if path == "/ep.bin" and range_header == "bytes=0-16383" and attempt == 1:
            handler.send_response(206)
            handler.send_header("Content-Range", f"bytes 0-16383/{len(data)}")
            handler.send_header("Content-Length", str(len(payload)))
            handler.end_headers()
            try:
                for pos in range(0, len(payload), 256):
                    handler.wfile.write(payload[pos : pos + 256])
                    handler.wfile.flush()
                    time.sleep(0.05)  # ~5 KB/s << 200 KB/s floor
            except (BrokenPipeError, ConnectionResetError, OSError):
                trickle_aborted.set()
            return True
        return False

    cfg: RangeFetchConfig = RangeFetchConfig(
        range_bytes=16 * 1024,
        stall_timeout_s=5.0,
        min_rate_bytes_per_s=200_000.0,
        min_rate_grace_s=0.1,
        min_rate_window_s=0.1,
        hedge_delay_s=0.0,
        retry_backoff_s=(0.0,),
        read_bytes=1024,
    )
    started: float = time.perf_counter()
    with run_test_server({"/ep.bin": data}, on_get=trickle_first) as server:
        jobs: list[FetchJob] = [FetchJob(f"{server.base_url}/ep.bin", tmp_path / "ep.bin", _integrity(data))]
        results: list[FetchResult] = list(iter_verified_many(jobs, workers=2, timeout_s=5.0, config=cfg))
    elapsed: float = time.perf_counter() - started

    assert len(results) == 1 and (tmp_path / "ep.bin").read_bytes() == data
    assert elapsed < 2.0, f"slow range should be aborted and retried quickly, took {elapsed:.2f} s"
    range0_reqs: list[RecordedRequest] = [r for r in server.requests if r.range_header == "bytes=0-16383"]
    assert len(range0_reqs) == 2


def test_a_range_that_trickles_on_every_attempt_still_delivers_the_file(tmp_path: Path) -> None:
    """A slow bucket for every stream: rate-floor aborts are not failures (attempts=1 would otherwise fail the file at once),
    and after two of them the range runs without the floor and lands."""
    data: bytes = bytes(i % 251 for i in range(32 * 1024))

    def trickle_range0(path: str, range_header: str | None, attempt: int, handler: BaseHTTPRequestHandler, payload: bytes) -> bool:
        if range_header != "bytes=0-16383":
            return False
        handler.send_response(206)
        handler.send_header("Content-Range", f"bytes 0-16383/{len(data)}")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        try:
            for pos in range(0, len(payload), 1024):
                handler.wfile.write(payload[pos : pos + 1024])
                handler.wfile.flush()
                time.sleep(0.05)  # ~20 KB/s << 200 KB/s floor, on every attempt
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        return True

    cfg: RangeFetchConfig = RangeFetchConfig(
        range_bytes=16 * 1024, stall_timeout_s=5.0, min_rate_bytes_per_s=200_000.0, min_rate_grace_s=0.1, min_rate_window_s=0.1,
        attempts=1, retry_backoff_s=(0.0,), read_bytes=2048,
    )  # fmt: skip
    with run_test_server({"/ep.bin": data}, on_get=trickle_range0) as server:
        jobs: list[FetchJob] = [FetchJob(f"{server.base_url}/ep.bin", tmp_path / "ep.bin", _integrity(data))]
        results: list[FetchResult] = list(iter_verified_many(jobs, workers=2, timeout_s=5.0, config=cfg))
    assert len(results) == 1 and (tmp_path / "ep.bin").read_bytes() == data
    assert len([r for r in server.requests if r.range_header == "bytes=0-16383"]) == 1 + transports.SLOW_ABORTS_UNFLOORED


def test_a_range_that_completes_in_one_slow_read_is_kept(tmp_path: Path) -> None:
    """At the production read size a small range arrives in one read; once all its bytes are in, the floor no longer applies."""
    data: bytes = bytes(i % 251 for i in range(8 * 1024))

    def slow_whole(path: str, range_header: str | None, attempt: int, handler: BaseHTTPRequestHandler, payload: bytes) -> bool:
        handler.send_response(206)
        handler.send_header("Content-Range", f"bytes 0-{len(data) - 1}/{len(data)}")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        for pos in range(0, len(payload), 1024):
            handler.wfile.write(payload[pos : pos + 1024])
            handler.wfile.flush()
            time.sleep(0.05)
        return True

    cfg: RangeFetchConfig = RangeFetchConfig(min_rate_bytes_per_s=200_000.0, min_rate_grace_s=0.1, min_rate_window_s=0.1, attempts=1)
    with run_test_server({"/ep.bin": data}, on_get=slow_whole) as server:
        results: list[FetchResult] = list(iter_verified_many([FetchJob(f"{server.base_url}/ep.bin", tmp_path / "ep.bin", _integrity(data))], workers=1, config=cfg))
    assert len(results) == 1 and len(server.requests) == 1


def test_hedged_retry_beats_stalled_first_attempt(tmp_path: Path) -> None:
    data: bytes = bytes((i * 5) % 251 for i in range(32 * 1024))
    release_stall: threading.Event = threading.Event()

    def stall_first(path: str, range_header: str | None, attempt: int, handler: BaseHTTPRequestHandler, payload: bytes) -> bool:
        if path == "/ep.bin" and range_header == "bytes=0-16383" and attempt == 1:
            release_stall.wait(timeout=5.0)
            try:
                handler.send_response(206)
                handler.send_header("Content-Range", f"bytes 0-16383/{len(data)}")
                handler.send_header("Content-Length", str(len(payload)))
                handler.end_headers()
                handler.wfile.write(payload)
                handler.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return True
        return False

    cfg: RangeFetchConfig = RangeFetchConfig(
        range_bytes=16 * 1024,
        stall_timeout_s=6.0,
        min_rate_bytes_per_s=0.0,
        hedge_delay_s=0.15,
        max_hedges=1,
    )
    started: float = time.perf_counter()
    try:
        with run_test_server({"/ep.bin": data}, on_get=stall_first) as server:
            jobs: list[FetchJob] = [FetchJob(f"{server.base_url}/ep.bin", tmp_path / "ep.bin", _integrity(data))]
            results: list[FetchResult] = list(iter_verified_many(jobs, workers=2, timeout_s=6.0, config=cfg))
            elapsed: float = time.perf_counter() - started
            release_stall.set()
    finally:
        release_stall.set()

    assert len(results) == 1 and (tmp_path / "ep.bin").read_bytes() == data
    assert elapsed < 1.5, f"hedged attempt should finish far before the 5 s stall, took {elapsed:.2f} s"
    range0_reqs: list[RecordedRequest] = [r for r in server.requests if r.range_header == "bytes=0-16383"]
    assert len(range0_reqs) == 2


def test_corrupt_range_is_quarantined_and_never_published(tmp_path: Path) -> None:
    good: bytes = bytes(i % 251 for i in range(40 * 1024))
    bad: bytes = good[:-1] + bytes([good[-1] ^ 0xFF])
    cfg: RangeFetchConfig = RangeFetchConfig(range_bytes=16 * 1024, hedge_delay_s=0.0, min_rate_bytes_per_s=0.0)
    with run_test_server({"/ep.bin": bad}) as server, pytest.raises(IntegrityError, match="sha256"):
        list(iter_verified_many([FetchJob(f"{server.base_url}/ep.bin", tmp_path / "ep.bin", _integrity(good))], workers=2, timeout_s=5.0, config=cfg))
    assert not (tmp_path / "ep.bin").exists()
    assert [p.name for p in tmp_path.iterdir()] == ["ep.bin.part.corrupt-0"]


def test_with_on_failure_a_file_that_fails_fails_alone_and_the_others_land(tmp_path: Path) -> None:
    """A digest mismatch and a URL that never answers are each handed to ``on_failure``; the good files still publish."""
    good: bytes = bytes(i % 251 for i in range(40 * 1024))
    bodies: dict[str, bytes] = {"/good.bin": good, "/also.bin": good[:5000], "/corrupt.bin": good[:-1] + bytes([good[-1] ^ 0xFF])}
    cfg: RangeFetchConfig = RangeFetchConfig(range_bytes=16 * 1024, hedge_delay_s=0.0, min_rate_bytes_per_s=0.0, attempts=2, retry_backoff_s=(0.0,))
    failures: list[FetchFailure] = []
    with run_test_server(bodies) as server:
        jobs: list[FetchJob] = [
            FetchJob(f"{server.base_url}/good.bin", tmp_path / "good.bin", _integrity(good)),
            FetchJob(f"{server.base_url}/corrupt.bin", tmp_path / "corrupt.bin", _integrity(good)),
            FetchJob(f"{server.base_url}/missing.bin", tmp_path / "missing.bin", _integrity(good)),
            FetchJob(f"{server.base_url}/also.bin", tmp_path / "also.bin", _integrity(good[:5000])),
        ]
        landed: list[FetchResult] = list(iter_verified_many(jobs, workers=3, timeout_s=5.0, config=cfg, on_failure=failures.append))
    assert sorted(result.job.dest.name for result in landed) == ["also.bin", "good.bin"]
    assert (tmp_path / "good.bin").read_bytes() == good
    errors: dict[str, Exception] = {failure.job.dest.name: failure.error for failure in failures}
    assert sorted(errors) == ["corrupt.bin", "missing.bin"]
    assert isinstance(errors["corrupt.bin"], IntegrityError) and "2 attempts" in str(errors["missing.bin"])
    assert not (tmp_path / "corrupt.bin").exists() and not (tmp_path / "missing.bin").exists()


def test_admit_holds_files_back_without_blocking_the_started_ones(tmp_path: Path) -> None:
    """``admit`` lets one file run at a time (a one-file budget); the started file's ranges go on, the next waits for it."""
    bodies: dict[str, bytes] = {f"/f{i}.bin": bytes((i + j) % 251 for j in range((3 - i) * 20_000)) for i in range(3)}
    cfg: RangeFetchConfig = RangeFetchConfig(range_bytes=8 * 1024, hedge_delay_s=0.0, min_rate_bytes_per_s=0.0)
    lock: threading.Lock = threading.Lock()
    running: list[str] = []
    admitted: list[str] = []
    refused: list[str] = []

    def admit(job: FetchJob) -> bool:
        with lock:
            if running:
                refused.append(job.dest.name)
                return False
            running.append(job.dest.name)
            admitted.append(job.dest.name)
            return True

    landed: list[str] = []
    with run_test_server(bodies) as server:
        jobs: list[FetchJob] = [FetchJob(f"{server.base_url}{path}", tmp_path / path[1:], _integrity(body)) for path, body in bodies.items()]
        for result in iter_verified_many(jobs, workers=4, timeout_s=5.0, config=cfg, admit=admit):
            with lock:
                assert running == [result.job.dest.name], "only the admitted file runs"
                running.clear()
            landed.append(result.job.dest.name)
    assert admitted == landed == ["f0.bin", "f1.bin", "f2.bin"], "largest first, one at a time"
    assert refused, "the next file was asked while the first one ran"


def test_iter_verified_many_early_break_cancels_cleanly(tmp_path: Path) -> None:
    bodies: dict[str, bytes] = {f"/f{i}.bin": bytes((i + j) % 251 for j in range(4096)) for i in range(6)}
    with run_test_server(bodies) as server:
        jobs: list[FetchJob] = [FetchJob(f"{server.base_url}{p}", tmp_path / p[1:], _integrity(b)) for p, b in bodies.items()]
        with closing(iter_verified_many(jobs, workers=2, timeout_s=5.0)) as gen:
            first: FetchResult = next(gen)
    assert first.fetched and first.job.dest.is_file()


# ── Manifest filtering, row-group pruning, ranged fetch and ETag cache ───


def test_manifest_rows_filters_and_prunes_row_groups_and_extra_columns(tmp_path: Path) -> None:
    manifest: Path = tmp_path / "manifest.parquet"
    schema: pa.Schema = pa.schema(
        [
            ("episode_id", pa.string()),
            ("rrd_key", pa.string()),
            ("rrd_bytes", pa.int64()),
            ("rrd_sha256", pa.string()),
            ("duration_s", pa.float64()),
            ("task", pa.string()),
            ("hf_shard", pa.string()),
            ("hf_episode_index", pa.int64()),
            ("extra_unused", pa.string()),
        ]
    )
    rg0: pa.Table = pa.table(
        {
            "episode_id": ["ep_0001", "ep_0002"],
            "rrd_key": ["k/1.rrd", "k/2.rrd"],
            "rrd_bytes": [100, 200],
            "rrd_sha256": ["a" * 64, "b" * 64],
            "duration_s": [1.0, 2.0],
            "task": ["t1", "t2"],
            "hf_shard": ["s0", "s0"],
            "hf_episode_index": [0, 1],
            "extra_unused": ["ignore", "ignore"],
        },
        schema=schema,
    )
    rg1: pa.Table = pa.table(
        {
            "episode_id": ["ep_0003", "ep_0004"],
            "rrd_key": ["k/3.rrd", "k/4.rrd"],
            "rrd_bytes": [None, 400],  # invalid row in unrequested row group
            "rrd_sha256": ["bad", "d" * 64],
            "duration_s": [3.0, 4.0],
            "task": ["t3", "t4"],
            "hf_shard": ["s1", "s1"],
            "hf_episode_index": [2, 3],
            "extra_unused": ["ignore", "ignore"],
        },
        schema=schema,
    )
    rg2: pa.Table = pa.table(
        {
            "episode_id": ["ep_0005", "ep_0006"],
            "rrd_key": ["k/5.rrd", "k/6.rrd"],
            "rrd_bytes": [500, 600],
            "rrd_sha256": ["e" * 64, "f" * 64],
            "duration_s": [5.0, 6.0],
            "task": ["t5", "t6"],
            "hf_shard": ["s2", "s2"],
            "hf_episode_index": [4, 5],
            "extra_unused": ["ignore", "ignore"],
        },
        schema=schema,
    )
    with pq.ParquetWriter(manifest, schema) as writer:
        writer.write_table(rg0)
        writer.write_table(rg1)
        writer.write_table(rg2)

    assert set(MANIFEST_COLUMNS) < set(schema.names)
    assert manifest_rows(manifest, []) == []
    selected: list[ManifestRow] = manifest_rows(manifest, ["ep_0002", "ep_0005", "ep_0002"])
    assert [row.episode_id for row in selected] == ["ep_0002", "ep_0005"]
    assert selected[0].rrd_bytes == 200 and selected[1].rrd_bytes == 500


def test_fetch_manifest_uses_parallel_ranges_and_an_etag_cache(tmp_path: Path) -> None:
    manifest_v1: Path = tmp_path / "src_v1.parquet"
    manifest_v2: Path = tmp_path / "src_v2.parquet"
    entries_v1: list[tuple[str, bytes]] = [(f"ep_{i:04d}", f"payload-{i}".encode() * 20) for i in range(200)]
    entries_v2: list[tuple[str, bytes]] = [*entries_v1, ("ep_9999", b"new-episode")]
    pq.write_table(_manifest_table(entries_v1), manifest_v1)
    pq.write_table(_manifest_table(entries_v2), manifest_v2)
    bytes_v1: bytes = manifest_v1.read_bytes()
    bytes_v2: bytes = manifest_v2.read_bytes()
    assert len(bytes_v1) > 4096

    cache_dir: Path = tmp_path / "cache"
    cfg: RangeFetchConfig = RangeFetchConfig(range_bytes=max(1024, len(bytes_v1) // 3), hedge_delay_s=0.0, min_rate_bytes_per_s=0.0)
    key: str = f"/{gsi_robocap.MANIFEST_KEY}"

    def gets() -> int:
        return sum(1 for r in server.requests if r.method == "GET")

    with run_test_server({key: bytes_v1}, etags={key: '"etag-v1"'}) as server:
        first: Path = fetch_manifest(server.base_url, tmp_path / "r1/manifest.parquet", cache_dir=cache_dir, workers=4, range_config=cfg)
        assert first.parent == cache_dir and first.read_bytes() == bytes_v1 and (first.stat().st_mode & 0o777) == 0o644
        gets_after_first: int = gets()
        assert gets_after_first >= 3, "cold manifest fetch should split across parallel byte ranges"
        assert not (tmp_path / "r1").exists(), "the cache's copy serves; nothing lands at dest"

        # A second fetch hits the local ETag cache: HEAD only, zero GETs.
        assert fetch_manifest(server.base_url, tmp_path / "r2/manifest.parquet", cache_dir=cache_dir, workers=4, range_config=cfg) == first
        assert gets() == gets_after_first

        # Without a cache the bytes land at dest.
        direct: Path = fetch_manifest(server.base_url, tmp_path / "r3/manifest.parquet", workers=4, range_config=cfg)
        assert direct == tmp_path / "r3/manifest.parquet" and direct.read_bytes() == bytes_v1 and (direct.stat().st_mode & 0o777) == 0o644
        assert sorted(path.name for path in direct.parent.iterdir()) == ["manifest.parquet"], "no temp file is left"

        # Rotating the remote ETag fetches v2 into a new cache entry.
        server.bodies[key] = bytes_v2
        server.etags[key] = '"etag-v2"'
        second: Path = fetch_manifest(server.base_url, tmp_path / "r4/manifest.parquet", cache_dir=cache_dir, workers=4, range_config=cfg)
        assert second != first and "ep_9999" in {row.episode_id for row in manifest_rows(second, None)}


def test_ranges_that_answer_other_offsets_are_never_assembled(tmp_path: Path) -> None:
    """A server that answers every range with bytes 0-3 (and the same four bytes) must not publish ``abcdabcd``."""
    body: bytes = b"abcdefgh"

    def always_first(path: str, range_header: str | None, attempt: int, handler: BaseHTTPRequestHandler, payload: bytes) -> bool:
        handler.send_response(206)
        handler.send_header("Content-Range", f"bytes 0-3/{len(body)}")
        handler.send_header("Content-Length", "4")
        handler.end_headers()
        handler.wfile.write(body[:4])
        return True

    cfg: RangeFetchConfig = RangeFetchConfig(range_bytes=4, attempts=2, retry_backoff_s=(0.0,))
    with (
        run_test_server({"/m.parquet": body}, etags={"/m.parquet": '"v1"'}, on_get=always_first) as server,
        pytest.raises(RuntimeError, match="answered Content-Range bytes 0-3/8 to Range bytes=4-7"),
    ):
        transports.http_fetch_parallel(f"{server.base_url}/m.parquet", dest=tmp_path / "m.parquet", workers=2, config=cfg)
    assert not (tmp_path / "m.parquet").exists()


def test_a_manifest_that_changes_between_its_ranges_is_fetched_again_whole_from_the_new_version(tmp_path: Path) -> None:
    """Every range carries ``If-Match`` with the HEAD's ETag: a new release midway fails the old fetch (412), and the manifest
    is fetched again from a fresh HEAD, so the cache holds v2's bytes under v2's ETag (never a mix under v1's)."""
    key: str = f"/{gsi_robocap.MANIFEST_KEY}"
    v1, v2 = bytes(range(256)) * 64, bytes(reversed(range(256))) * 64

    def release_v2_after_first_range(path: str, range_header: str | None, attempt: int, handler: BaseHTTPRequestHandler, payload: bytes) -> bool:
        if server.etags[key] == '"v1"':  # this range is still served from v1; every later one asks for v1 and gets 412
            server.bodies[key], server.etags[key] = v2, '"v2"'
        return False

    cfg: RangeFetchConfig = RangeFetchConfig(range_bytes=4096, hedge_delay_s=0.0)
    with run_test_server({key: v1}, etags={key: '"v1"'}, on_get=release_v2_after_first_range) as server:
        fetched: Path = fetch_manifest(server.base_url, tmp_path / "manifest.parquet", cache_dir=tmp_path / "cache", workers=2, range_config=cfg)
    assert fetched.read_bytes() == v2 and "v2" in fetched.name
    assert [path.name for path in (tmp_path / "cache").iterdir()] == [fetched.name], "no partial or older copy is left"


def test_load_manifest_keeps_the_file_in_the_raw_root_only_when_asked(tmp_path: Path) -> None:
    entries: list[tuple[str, bytes]] = [("ep_0001", b"one"), ("ep_0002", b"two")]
    pq.write_table(_manifest_table(entries), tmp_path / "src.parquet")
    key: str = f"/{gsi_robocap.MANIFEST_KEY}"
    with run_test_server({key: (tmp_path / "src.parquet").read_bytes()}) as server:  # no ETag: nothing to cache by
        dataset = GsiRobocapConfig(root=tmp_path / "raw", url=server.base_url, manifest_cache_dir=tmp_path / "cache").setup()
        assert isinstance(dataset, GsiRobocapDataset)
        assert list(dataset.load_manifest(["ep_0002"], keep=False)) == ["ep_0002"]
        assert not dataset.manifest_path.exists(), "rows only: the fetched copy is gone"
        assert set(dataset.load_manifest(None)) == {"ep_0001", "ep_0002"} and dataset.manifest_path.is_file()
        assert list(dataset.load_manifest(["ep_0001"], keep=False)) == ["ep_0001"]
        assert dataset.manifest_path.is_file(), "a manifest that was there stays"


# ── Per-episode pipeline API (iter_download + convert manifest reuse) ────────


def test_iter_download_pluggable_dest_budget_and_convert_manifest_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ep_bytes: bytes = episode_rrd()
    extra_a: bytes = b"A" * 12_000
    extra_b: bytes = b"B" * 24_000
    entries: list[tuple[str, bytes]] = [(EPISODE, ep_bytes), ("ep_small_a", extra_a), ("ep_large_b", extra_b)]
    manifest_tmp: Path = tmp_path / "src_manifest.parquet"
    pq.write_table(_manifest_table(entries), manifest_tmp)
    manifest_bytes: bytes = manifest_tmp.read_bytes()

    bodies: dict[str, bytes] = {
        f"/{gsi_robocap.MANIFEST_KEY}": manifest_bytes,
        **{f"/RoboCap-10k/episodes/{ep}.rrd": data for ep, data in entries},
    }
    nas_root: Path = tmp_path / "nas_raw"
    staging_dir: Path = tmp_path / "tmpfs_staging"
    cache_dir: Path = tmp_path / "manifest_cache"
    out_dir: Path = tmp_path / "out"
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(out_dir))

    with run_test_server(bodies, etags={f"/{gsi_robocap.MANIFEST_KEY}": '"pipe-v1"'}) as server:
        config: GsiRobocapConfig = GsiRobocapConfig(root=nas_root, url=server.base_url, download_jobs=4, manifest_cache_dir=cache_dir)
        dataset = config.setup()
        assert isinstance(dataset, GsiRobocapDataset)
        rows: list[ManifestRow] = list(dataset.load_manifest([EPISODE, "ep_small_a", "ep_large_b"], keep=False).values())

        started_ids: list[str] = []
        report: FetchReport = FetchReport()
        yielded: list[DownloadedEpisode] = list(
            dataset.iter_download(rows, staging_dir, report=report, admit=lambda row: started_ids.append(row.episode_id) is None)
        )

        assert not nas_root.exists(), "rows from the manifest cache and staging into dest_dir never touch the raw root"
        assert {ep.episode_id for ep in yielded} == {EPISODE, "ep_small_a", "ep_large_b"}
        assert set(started_ids) == {EPISODE, "ep_small_a", "ep_large_b"}
        assert (report.fetched, report.skipped) == (3, 0)
        for ep in yielded:
            assert ep.rrd == staging_dir / f"{ep.episode_id}.rrd"
            assert (ep.rrd.stat().st_mode & 0o777) == 0o644
            assert ep.rrd.stat().st_size == ep.row.rrd_bytes

        # Re-running iter_download into the same dest_dir skips every verified episode.
        gets_before: int = sum(1 for r in server.requests if r.method == "GET")
        started_ids.clear()
        report_again: FetchReport = FetchReport()
        list(dataset.iter_download(rows, staging_dir, report=report_again, admit=lambda row: started_ids.append(row.episode_id) is None))
        assert (report_again.fetched, report_again.skipped) == (0, 3)
        assert started_ids == [] and sum(1 for r in server.requests if r.method == "GET") == gets_before

        # Convert reuses the yielded ManifestRow directly without ever opening manifest.parquet.
        ep_item: DownloadedEpisode = next(ep for ep in yielded if ep.episode_id == EPISODE)
        monkeypatch.setattr(gsi_robocap, "manifest_rows", lambda *_: pytest.fail("convert should reuse ManifestRow without reading parquet"))
        monkeypatch.setattr(gsi_robocap_source, "manifest_rows", lambda *_: pytest.fail("convert should reuse ManifestRow without reading parquet"))
        worker_dataset = GsiRobocapConfig(root=nas_root, sequences=(EPISODE,)).setup()
        assert isinstance(worker_dataset, GsiRobocapDataset)
        base_path: Path = worker_dataset.convert(worker_dataset.identity(EPISODE), ep_item, force=False)
        assert base_path.is_file()


# ── Real network integration test (3 smallest RoboCap-10k episodes) ──────────


SMALL_REAL_EPISODES: tuple[str, ...] = (
    "ep_3f53fad503ec2d1fbe05c478",  # 6.96 MB
    "ep_78729dfef685a2baa05395a8",  # 7.63 MB
    "ep_2088b358a41f291d971cc0e7",  # 7.75 MB
)


@pytest.mark.integration
def test_real_public_bucket_downloads_small_episodes_and_reuses_manifest_cache(tmp_path: Path) -> None:
    staging: Path = tmp_path / "episodes"
    cache_dir: Path = tmp_path / "manifest_cache"
    dataset = GsiRobocapConfig(root=tmp_path / "raw", download_jobs=8, manifest_cache_dir=cache_dir).setup()
    assert isinstance(dataset, GsiRobocapDataset)
    rows: list[ManifestRow] = list(dataset.load_manifest(SMALL_REAL_EPISODES, keep=False).values())

    report: FetchReport = FetchReport()
    downloaded: list[DownloadedEpisode] = list(dataset.iter_download(rows, staging, report=report))
    assert {ep.episode_id for ep in downloaded} == set(SMALL_REAL_EPISODES)
    assert (report.fetched, report.skipped) == (3, 0)
    for ep in downloaded:
        assert ep.rrd.is_file()
        assert (ep.rrd.stat().st_mode & 0o777) == 0o644
        assert ep.rrd.stat().st_size == ep.row.rrd_bytes
        assert transports.content_digest(ep.rrd, "sha256") == ep.row.rrd_sha256
    assert not list(staging.glob("*.part"))
    assert list(cache_dir.glob("manifest-*.parquet")), "local manifest cache should be populated"

    # Second run skips all 3 verified episodes and reuses the cached manifest.
    report_second: FetchReport = FetchReport()
    list(dataset.iter_download(list(dataset.load_manifest(SMALL_REAL_EPISODES, keep=False).values()), staging, report=report_second))
    assert (report_second.fetched, report_second.skipped) == (0, 3)
