"""Download transports: ``local_verify`` for corpora already on disk (robocap's download
verb is verify-only), ``hf_fetch`` for HuggingFace snapshots (msd), ``hf_fetch_verified``
for single LFS archives checked against the Hub's sha256 (hocap), and the resuming
``http_fetch`` plus ``http_text`` and its Apache index reader (lamaria, umetrack).

Every dataset download shares the integrity toolkit: ``FileIntegrity`` (size plus sha256, sha1
or git blob sha1) with ``content_digest`` / ``matches_file`` / ``verify_file``, one
``publish_verified`` (stage, verify, atomic replace), the ``hf_file_info`` adapter and one
``FetchReport`` for the summary line. ``hf_zip`` and ``extract_zip_members`` read chosen members out of a
pinned zip on the Hub without fetching the whole archive (assembly101, tartanair). Listing, skip rules, what happens to a rejected file and
whether a partial resumes stay with each dataset.
"""

from __future__ import annotations

import functools
import hashlib
import os
import queue
import re
import shutil
import statistics
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import IO, Literal, NamedTuple, Protocol, cast, overload, runtime_checkable
from urllib.parse import urljoin, urlparse
from zipfile import ZipFile, ZipInfo

import httpx
import requests
import urllib3
from huggingface_hub import HfApi, HfFileSystem, get_token, hf_hub_download, snapshot_download
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.hf_api import RepoFile
from requests.adapters import HTTPAdapter

# Beartype runs only under pytest (pytest-beartype imports it); its violations must escape broad handlers then.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()

HfRepoType = Literal["dataset", "model"]
"""Hub repo kinds dataforge fetches from: release datasets, and model repos for body models."""

CHUNK_BYTES: int = 1 << 20
"""Streaming block size: 1 MiB, small enough to resume cheaply, big enough to saturate a link."""

IDENTITY: dict[str, str] = {"Accept-Encoding": "identity"}
"""Ask for the bytes as stored: a gzip transfer encoding (raw.githubusercontent.com sends one by default)
makes ``Content-Length`` and ``Range`` count compressed bytes while the body arrives decoded."""

ATTEMPTS: int = 4
"""How many times a transport tries one URL before giving up."""

RETRY_BACKOFF_S: tuple[float, ...] = (5.0, 15.0, 45.0)
"""Waits before each retry: four attempts spread over about a minute, which is
what a stalled transfer or a moment of packet loss needs. A longer outage — the
LaMAria archive was down for hours during development — is not something to wait
out in-process: the run gives up, keeps the bytes, and the next one resumes for
free. The last wait repeats if a caller asks for more attempts than there are
entries."""


class IndexEntry(NamedTuple):
    """One row of a remote directory listing."""

    name: str
    """File name, exactly as the page links it."""
    display_bytes: int
    """The size the page *displays*, rounded to three significant digits (``897M``
    → 940 572 672). Good for a budget, a progress line or a summary, and useless
    for verification: only the server's ``Content-Length`` says what to expect."""


class StaleLocalFile(ValueError):
    """The file on disk cannot be reconciled with the remote one, so no retry helps."""


class TransferCancelled(RuntimeError):
    """The caller cancelled a transfer (``stream_to``'s ``cancel``); never retried."""


APACHE_ROW_RE: re.Pattern[str] = re.compile(
    r'<a href="(?P<href>[^"]+)">(?P<name>[^<]*)</a>\s*</td>\s*<td[^>]*>[^<]*</td>\s*<td[^>]*>\s*(?P<size>[0-9.]+[KMGT]?|-)\s*</td>'
)
"""One Apache ``IndexOptions FancyIndexing`` table row: the link, its mtime cell, its size cell."""

SIZE_SUFFIX_BYTES: dict[str, int] = {"K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}
"""Apache abbreviates with binary multiples, so ``897M`` means 897 MiB."""


def local_verify(root: Path, *, required: Iterable[str]) -> list[str]:
    """Return the ``required`` glob patterns (relative to ``root``) with no match."""
    return [pattern for pattern in required if not any(root.glob(pattern))]


def hf_fetch(
    repo_id: str,
    *,
    allow_patterns: Sequence[str],
    local_dir: Path,
    repo_type: str = "dataset",
    revision: str,
) -> Path:
    """Fetch a subset of a HuggingFace repo into a plain directory tree.

    ``local_dir`` mode on purpose: files land at ``local_dir/<path-in-repo>``
    rather than in the symlinked hub cache, so a converter globs the raw tree
    exactly as it would a locally recorded corpus, and a partial fetch of a
    multi-hundred-GB dataset costs one copy of what it asked for. Transfer
    acceleration is not set here but is a launch-environment knob
    (``HF_XET_HIGH_PERFORMANCE=1``), which the dataforge pixi feature sets in
    ``[feature.dataforge.activation.env]``.

    Args:
        repo_id: Hub repo, e.g. ``"collabora/monado-slam-datasets"``.
        allow_patterns: Glob patterns of repo-relative paths to fetch; an empty
            sequence fetches nothing (``snapshot_download``'s own semantics).
        local_dir: Destination directory; created by ``snapshot_download``.
        repo_type: ``"dataset"`` (default), ``"model"``, or ``"space"``.
        revision: Full lowercase 40-character commit SHA.

    Returns:
        ``local_dir``, so callers can chain the fetch into a glob.
    """
    require_commit_sha(revision)
    snapshot_download(
        repo_id,
        repo_type=repo_type,
        allow_patterns=list(allow_patterns),
        local_dir=str(local_dir),
        revision=revision,
    )
    return local_dir


def require_commit_sha(revision: str) -> str:
    """Reject floating Hub revisions before any network call."""
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError(f"{revision!r}: pin a full commit sha, not a branch/tag/short sha")
    return revision


def hf_fetch_files(
    repo_id: str, paths: Sequence[str], *, local_dir: Path, revision: str, workers: int = 16, repo_type: HfRepoType = "dataset"
) -> Path:
    """Fetch pinned paths concurrently; cancel pending work on the first lasting failure.

    A connection-level failure (``httpx.TransportError``: a stalled TLS handshake, a reset, a read timeout) is
    retried with the shared backoff; an HTTP error status is not. One handshake timeout used to fail a whole
    SHOW3D sequence on the DGX Spark.
    """
    require_commit_sha(revision)
    if workers < 1:
        raise ValueError("workers must be positive")
    if not paths:
        return local_dir

    def fetch(path: str) -> None:
        for attempt in attempts_of(path, ATTEMPTS):
            try:
                hf_hub_download(repo_id, path, repo_type=repo_type, local_dir=str(local_dir), revision=revision)
                return
            except httpx.TransportError as error:
                if attempt == ATTEMPTS:
                    raise
                print(f"  warning: attempt {attempt}/{ATTEMPTS} at {path}: {type(error).__name__}: {error}", file=sys.stderr)

    with ThreadPoolExecutor(max_workers=min(workers, len(paths))) as executor:
        futures: list[Future[None]] = [executor.submit(fetch, path) for path in paths]
        try:
            for future in as_completed(futures):
                future.result()
        finally:
            for future in futures:
                future.cancel()
    return local_dir


STAGING_DIR: str = ".dataforge-staging"
"""Subdirectory of ``local_dir`` where ``hf_fetch_verified`` lands and checks a file before publishing it."""

DigestAlgorithm = Literal["sha256", "sha1", "git-sha1", "md5"]
"""How a source hashes its files: plain sha256 (LFS objects), plain sha1 (HOT3D's CDN), git's blob sha1 (files stored in git) or
md5 (the ETH research collection, TUM's servers)."""


class IntegrityError(ValueError):
    """A file's size or content hash differs from what its source lists."""


@dataclass(frozen=True, slots=True)
class FileIntegrity:
    """What a source promises about one file: its exact size and, when it ships one, its content hash."""

    size_bytes: int
    """Exact size in bytes."""
    algorithm: DigestAlgorithm | None
    """Hash the source ships; ``None`` checks the size only (a zip member's CRC-32 is checked on read)."""
    digest: str | None
    """Hex digest under ``algorithm``; ``None`` exactly when ``algorithm`` is."""

    def __post_init__(self) -> None:
        if (self.algorithm is None) != (self.digest is None):
            raise ValueError(f"a digest needs its algorithm and an algorithm its digest, got {self.algorithm!r} {self.digest!r}")


@runtime_checkable
class Hasher(Protocol):
    """What ``hashlib`` returns: fed in order, read once at the end."""

    def update(self, data: bytes | bytearray | memoryview, /) -> None: ...

    def hexdigest(self) -> str: ...


def new_hasher(algorithm: DigestAlgorithm, size_bytes: int) -> Hasher:
    """An empty hasher for ``algorithm``; git's blob sha1 hashes a header that holds the file's size."""
    match algorithm:
        case "sha256":
            return hashlib.sha256()
        case "sha1":
            return hashlib.sha1()
        case "git-sha1":
            return hashlib.sha1(f"blob {size_bytes}\0".encode())
        case "md5":
            return hashlib.md5(usedforsecurity=False)


def feed(hasher: Hasher, path: Path, start: int, stop: int) -> None:
    """Hash bytes ``[start, stop)`` of ``path`` in ``CHUNK_BYTES`` blocks."""
    with path.open("rb") as source:
        source.seek(start)
        left: int = stop - start
        while left > 0 and (block := source.read(min(CHUNK_BYTES, left))):
            hasher.update(block)
            left -= len(block)


def content_digest(path: Path, algorithm: DigestAlgorithm) -> str:
    """Hex digest of ``path`` under ``algorithm``, streamed in ``CHUNK_BYTES`` blocks."""
    size: int = path.stat().st_size
    hasher: Hasher = new_hasher(algorithm, size)
    feed(hasher, path, 0, size)
    return hasher.hexdigest()


def verify_file(path: Path, expected: FileIntegrity) -> None:
    """Raise ``IntegrityError`` naming the first difference, size before one sequential hash pass."""
    size: int = path.stat().st_size
    if size != expected.size_bytes:
        raise IntegrityError(f"{path} holds {size} bytes, the source lists {expected.size_bytes}")
    if expected.algorithm is not None:
        found: str = content_digest(path, expected.algorithm)
        if found != expected.digest:
            raise IntegrityError(f"{path}: {expected.algorithm} {found} differs from the source's {expected.digest}")


def matches_file(path: Path, expected: FileIntegrity) -> bool:
    """Whether ``path`` is a file holding exactly the bytes ``expected`` describes."""
    if not path.is_file():
        return False
    try:
        verify_file(path, expected)
    except IntegrityError:
        return False
    return True


def publish_verified(staged: Path, dest: Path, expected: FileIntegrity, *, set_aside_replaced: bool = False) -> None:
    """Rename ``staged`` onto ``dest`` once it matches ``expected``, so ``dest`` only ever holds verified bytes.

    A mismatch raises ``IntegrityError`` and touches neither file: whether the rejected copy is deleted,
    quarantined or kept to resume is the caller's policy. ``set_aside_replaced`` keeps an existing ``dest`` as
    ``<name>.stale-<n>`` instead of replacing it; if the rename onto ``dest`` then fails, the old file moves back.
    """
    verify_file(staged, expected)
    staged.chmod(0o644)  # a file without its own mode in an NFS ACL directory can later read as mode 000
    dest.parent.mkdir(parents=True, exist_ok=True)
    kept: Path | None = set_aside(dest, "stale") if set_aside_replaced and dest.exists() else None
    try:
        os.replace(staged, dest)
    except OSError:
        if kept is not None:
            kept.rename(dest)
        raise


@dataclass(frozen=True, slots=True)
class FetchJob:
    """One file to fetch over HTTP and publish once it matches its source's promise."""

    url: str
    dest: Path
    expected: FileIntegrity
    etag: str | None = None
    """A strong ``ETag`` every ranged GET is bound to (``If-Match``), so the ranges of one file come from one version of it."""
    resolve_url: Callable[[requests.Session], str] | None = None
    """Optional lazy URL resolver (e.g. a signed Hub CDN redirect): called once admitted and missing on disk, and again on HTTP 403."""


class RemoteChanged(RuntimeError):
    """The remote object is not the version the transfer started on (``If-Match`` failed, or its size or ``ETag`` moved)."""


def publish_fetched(staged: Path, job: FetchJob, size: int, digest: str | None) -> None:
    """Rename the fetched ``staged`` onto ``job.dest`` once the size and digest measured on the way in match ``job.expected``.

    Raises:
        IntegrityError: They differ; the bytes are kept as ``<staged>.corrupt-<n>`` and a rerun fetches afresh.
    """
    expected: FileIntegrity = job.expected
    if size != expected.size_bytes or digest != expected.digest:
        kept: Path = set_aside(staged, "corrupt")
        raise IntegrityError(f"{job.url}: {size} bytes, {expected.algorithm} {digest}; the source lists {expected.size_bytes}, {expected.digest} (kept as {kept})")
    os.replace(staged, job.dest)


DEFAULT_RANGE_BYTES: int = 32 * 1024 * 1024
"""Default HTTP byte-range size (32 MiB) for splitting large files across parallel streams."""


@dataclass(frozen=True, slots=True)
class ByteRange:
    """One inclusive HTTP byte range ``[start, end]``."""

    start: int
    """First byte offset (inclusive)."""
    end: int
    """Last byte offset (inclusive)."""

    @property
    def length(self) -> int:
        """Number of bytes covered by this range."""
        return self.end - self.start + 1

    @property
    def header(self) -> str:
        """HTTP ``Range`` header value."""
        return f"bytes={self.start}-{self.end}"


def plan_ranges(size_bytes: int, range_bytes: int = DEFAULT_RANGE_BYTES) -> list[ByteRange]:
    """Split ``size_bytes`` into consecutive inclusive ``ByteRange`` spans of at most ``range_bytes``.

    Raises:
        ValueError: ``range_bytes`` is not positive or ``size_bytes`` is negative.
    """
    if range_bytes < 1:
        raise ValueError(f"range_bytes must be positive, got {range_bytes}")
    if size_bytes < 0:
        raise ValueError(f"size_bytes must be non-negative, got {size_bytes}")
    if size_bytes == 0:
        return []
    return [ByteRange(start, min(start + range_bytes - 1, size_bytes - 1)) for start in range(0, size_bytes, range_bytes)]


def order_jobs(jobs: Sequence[FetchJob], *, largest_first: bool = True) -> list[FetchJob]:
    """Order ``jobs`` largest first (stable on ties) so big files start at t=0 and small ones finish the tail."""
    if not largest_first:
        return list(jobs)
    return sorted(jobs, key=lambda job: job.expected.size_bytes, reverse=True)


@dataclass(frozen=True, slots=True)
class RangeFetchConfig:
    """Tuning parameters for keep-alive, ranged, hedged HTTP transfers. The defaults suit any server: no throughput floor, no
    hedging, and the module's retry waits (``RETRY_BACKOFF_S``); a dataset tunes them for its own bucket (GSI RoboCap-10k's
    ``HEDGED``)."""

    range_bytes: int = DEFAULT_RANGE_BYTES
    """Files larger than this are split into parallel ``Range`` GETs (default 32 MiB)."""
    stall_timeout_s: float = 60.0
    """Per-request connect/read timeout (seconds), clamped to the caller's ``timeout_s``."""
    min_rate_bytes_per_s: float = 0.0
    """Throughput floor (bytes/s); a stream below this over ``min_rate_window_s`` after ``min_rate_grace_s`` is cancelled and retried (0 disables)."""
    min_rate_grace_s: float = 2.0
    """Seconds from request start before ``min_rate_bytes_per_s`` is enforced."""
    min_rate_window_s: float = 2.0
    """Sliding window (seconds) over which ``min_rate_bytes_per_s`` is measured."""
    hedge_delay_s: float = 0.0
    """Launch a racing backup GET on a free worker once an in-flight range has run this long (0 disables)."""
    max_hedges: int = 2
    """Maximum extra hedged attempts launched for one range."""
    attempts: int = ATTEMPTS
    """Maximum failed rounds per range (a hedge race is one round) before failing the download; a rate-floor abort is not one."""
    retry_backoff_s: tuple[float, ...] = RETRY_BACKOFF_S
    """Waits (seconds) before retrying a failed range."""
    max_hash_buffer_bytes: int = 1024 * 1024 * 1024
    """Cap on out-of-order range bytes held in memory for read-back-free hashing (1 GiB); excess ranges spill cleanly to disk."""
    read_bytes: int = CHUNK_BYTES
    """One socket read: the rate floor is checked between reads. 1 MiB keeps the GIL quiet at ~600 MB/s."""

    def __post_init__(self) -> None:
        if self.range_bytes < 1 or self.stall_timeout_s <= 0 or self.attempts < 1 or self.read_bytes < 1:
            raise ValueError("range_bytes, stall_timeout_s, attempts and read_bytes must be positive")
        if self.min_rate_bytes_per_s < 0 or self.min_rate_grace_s < 0 or self.min_rate_window_s <= 0:
            raise ValueError("rate-floor settings must be non-negative (window positive)")
        if self.hedge_delay_s < 0 or self.max_hedges < 0 or self.max_hash_buffer_bytes < 0:
            raise ValueError("hedge and buffer settings must be non-negative")


HEDGED: RangeFetchConfig = RangeFetchConfig(
    stall_timeout_s=10.0,
    min_rate_bytes_per_s=2.0 * 1024 * 1024,
    min_rate_grace_s=2.0,
    hedge_delay_s=2.5,
    retry_backoff_s=(0.2, 0.5, 1.5),
)
"""Tuning for a server that caps each connection (TUM 14 MB/s, the ETH research collection 12 MB/s, the Hub's CDN 17 MB/s per
stream) or has slow streams (GSI's bucket): a range below 2 MB/s for 2 s of its body is cancelled and tried again (not a failure;
after two such aborts it runs without the floor, as when the shared uplink is slow for every stream), one still running after
2.5 s gets a racing request, and retries wait 0.2-1.5 s, so one slow stream never holds the run (docs/gsi-robocap.md)."""


@dataclass(frozen=True, slots=True)
class FetchResult:
    """One verified file produced by ``iter_verified_many``."""

    job: FetchJob
    """The completed job."""
    fetched: bool
    """True when bytes were transferred; False when ``job.dest`` already matched ``job.expected``."""
    elapsed_s: float
    """Wall time spent fetching and publishing this file (0.0 when skipped)."""


@dataclass(frozen=True, slots=True)
class FetchFailure:
    """One file ``iter_verified_many`` gave up on, when the caller keeps the batch going (``on_failure``)."""

    job: FetchJob
    """The failed job; a ``.part`` (or ``.part.corrupt-<n>``) file may be left beside ``job.dest``."""
    error: Exception
    """Why: attempts exhausted, a size or digest mismatch, or a local write error."""


ADMIT_POLL_S: float = 0.05
"""How often an idle download worker asks ``admit`` again about a file it held back."""


@dataclass(frozen=True, slots=True)
class RemoteFileMeta:
    """Metadata returned by a single HTTP ``HEAD``."""

    size_bytes: int | None
    """``Content-Length`` in bytes, or ``None`` if omitted."""
    etag: str | None
    """Raw ``ETag`` header, or ``None`` if omitted."""
    accept_ranges: bool
    """Whether the server advertises byte-range support (``Accept-Ranges: bytes``)."""


class _SlowStreamError(RuntimeError):
    """A stream dropped below ``RangeFetchConfig.min_rate_bytes_per_s`` and was aborted."""


class _TruncatedRangeError(RuntimeError):
    """A ranged or full GET ended with fewer bytes than promised."""


class _RangeUnsupported(RuntimeError):
    """The server answered 200 to a ``Range`` request."""


SLOW_ABORTS_UNFLOORED: int = 2
"""Rate-floor aborts of one range after which it runs without the floor: when the shared uplink is slow for every stream,
reconnecting cannot help, and ``stall_timeout_s`` still ends a dead stream."""


class _RateFloor:
    """``RangeFetchConfig``'s throughput floor over one GET, from its first body byte on (the connection and the first byte are
    not the stream's rate): ``observe`` raises ``_SlowStreamError`` once the stream moved less than ``min_rate_bytes_per_s`` over
    a ``min_rate_window_s`` window, after ``min_rate_grace_s``."""

    def __init__(self, config: RangeFetchConfig, what: str) -> None:
        self.config: RangeFetchConfig = config
        self.what: str = what
        """The stream, as errors name it."""
        self.started: float | None = None
        self.window_t: float = 0.0
        self.window_bytes: int = 0

    def observe(self, nbytes: int) -> None:
        """Count ``nbytes`` more received bytes."""
        floor: float = self.config.min_rate_bytes_per_s
        if floor <= 0.0:
            return
        now: float = time.monotonic()
        if self.started is None:  # the first read: the clock starts with the body
            self.started = self.window_t = now
            return
        self.window_bytes += nbytes
        if now - self.started >= self.config.min_rate_grace_s and now - self.window_t >= self.config.min_rate_window_s:
            rate: float = self.window_bytes / (now - self.window_t)
            if rate < floor:
                raise _SlowStreamError(f"{self.what}: {rate / 1e6:.2f} MB/s < floor {floor / 1e6:.2f} MB/s")
            self.window_t, self.window_bytes = now, 0


HF_HOST: str = "huggingface.co"
"""The Hub host: the only host the pool sends the local Hub token to."""


def _hub_token(request: requests.PreparedRequest) -> requests.PreparedRequest:
    """Add the local Hub token to a request for the Hub itself (a gated repo's small git file is served there, not on the CDN)."""
    if urlparse(request.url or "").hostname == HF_HOST and (token := get_token()) is not None:
        request.headers["Authorization"] = f"Bearer {token}"
    return request


def _make_session(pool_maxsize: int = 4) -> requests.Session:
    """One keep-alive ``requests.Session`` for a single worker thread; requests to the Hub carry the local token."""
    session: requests.Session = requests.Session()
    session.auth = _hub_token
    adapter: HTTPAdapter = HTTPAdapter(pool_connections=4, pool_maxsize=pool_maxsize)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def _close_response_discard(response: requests.Response) -> None:
    """Close an aborted response and its underlying socket so retries open a fresh TCP connection."""
    if response.raw is not None:
        with suppress(OSError):
            response.raw.close()
    response.close()


def _pwrite_chunks(fd: int, chunks: Sequence[bytes], offset: int) -> None:
    """Write ``chunks`` sequentially to ``fd`` starting at ``offset`` via ``os.pwritev`` with zero concatenation copy."""
    pos: int = offset
    idx: int = 0
    chunk_off: int = 0
    total_chunks: int = len(chunks)
    while idx < total_chunks:
        buffers: list[memoryview] = []
        if chunk_off > 0:
            buffers.append(memoryview(chunks[idx])[chunk_off:])
            start_next: int = idx + 1
        else:
            start_next = idx
        # Linux UIO_MAXIOV is 1024; cap each pwritev batch well below it.
        end_idx: int = min(total_chunks, start_next + 512)
        for i in range(start_next, end_idx):
            buffers.append(memoryview(chunks[i]))
        written: int = os.pwritev(fd, buffers, pos)
        if written <= 0:
            raise OSError(f"short pwritev at offset {pos}")
        pos += written
        left: int = written
        while left > 0 and idx < total_chunks:
            avail: int = len(chunks[idx]) - chunk_off
            if left >= avail:
                left -= avail
                idx += 1
                chunk_off = 0
            else:
                chunk_off += left
                left = 0


def _iter_response_chunks(response: requests.Response, chunk_size: int) -> Iterator[bytes]:
    """Read up to ``chunk_size`` bytes per iteration directly from urllib3, without a copy into ``requests``' buffers."""
    raw: urllib3.HTTPResponse | None = response.raw
    if raw is not None and not raw.chunked and not response.headers.get("Content-Encoding"):
        try:
            while chunk := raw.read(chunk_size, decode_content=False):
                yield chunk
        except urllib3.exceptions.HTTPError as error:
            raise requests.ConnectionError(error) from error
    else:
        yield from response.iter_content(chunk_size=chunk_size)


def _download_range_once(
    job: FetchJob,
    byte_range: ByteRange,
    *,
    session: requests.Session,
    timeout_s: float,
    config: RangeFetchConfig,
    cancel_event: threading.Event,
    done_event: threading.Event,
    floor: bool,
    url: str,
) -> list[bytes] | None:
    """Fetch one byte range of ``job`` as a list of byte chunks (zero copy), held in memory: a range is at most ``range_bytes``.
    The answer must name the range asked for, of an object of ``job``'s size, and of ``job.etag`` when it has one.

    Returns ``None`` if ``cancel_event`` or ``done_event`` fires before completion. ``floor`` applies the rate floor.
    Raises ``RemoteChanged``, ``_SlowStreamError``, ``_TruncatedRangeError``, ``_RangeUnsupported`` or
    ``requests.RequestException`` on failure; aborted streams always close their socket so retries get a fresh flow.
    """
    where: str = url.split("?", 1)[0]  # messages leave out the query: a CDN signature does not belong in a log
    headers: dict[str, str] = {**IDENTITY, "Range": byte_range.header, **({} if job.etag is None else {"If-Match": job.etag})}
    req_timeout: float = min(timeout_s, config.stall_timeout_s)
    rate_floor: _RateFloor | None = _RateFloor(config, f"{where} ({byte_range.header})") if floor else None
    response: requests.Response = session.get(url, headers=headers, stream=True, timeout=(req_timeout, req_timeout))
    aborted: bool = True
    try:
        if response.status_code == 412:
            raise RemoteChanged(f"{where} is no longer the version {job.etag} (If-Match failed)")
        response.raise_for_status()
        if response.status_code == 200:
            raise _RangeUnsupported(f"{where} answered 200 to Range {byte_range.header}")
        if response.status_code != 206:
            raise _TruncatedRangeError(f"{where} answered HTTP {response.status_code} to Range {byte_range.header}")
        answered: str | None = response.headers.get("Content-Range")
        if answered != f"bytes {byte_range.start}-{byte_range.end}/{job.expected.size_bytes}":
            if answered is not None and not answered.endswith(f"/{job.expected.size_bytes}"):
                raise RemoteChanged(f"{where}: Content-Range {answered}, but the object was {job.expected.size_bytes} bytes")
            raise _TruncatedRangeError(f"{where} answered Content-Range {answered} to Range {byte_range.header}")
        if job.etag is not None and response.headers.get("ETag", job.etag) != job.etag:
            raise RemoteChanged(f"{where}: ETag {response.headers['ETag']}, not {job.etag}")

        expected_len: int = byte_range.length
        announced_header: str | None = response.headers.get("Content-Length")
        announced_len: int | None = int(announced_header) if announced_header is not None else None
        chunks: list[bytes] = []
        received: int = 0
        for chunk in _iter_response_chunks(response, config.read_bytes):
            if cancel_event.is_set() or done_event.is_set():
                return None
            chunks.append(chunk)
            received += len(chunk)
            if rate_floor is not None and received < expected_len:  # a range that is all here is never slow
                rate_floor.observe(len(chunk))

        if cancel_event.is_set() or done_event.is_set():
            return None
        if announced_len is not None and received < announced_len:
            raise _TruncatedRangeError(f"{where} ({byte_range.header}): received {received} of {announced_len} bytes")
        if received != expected_len:
            raise _TruncatedRangeError(f"{where} ({byte_range.header}): received {received} of {expected_len} bytes")
        aborted = False
        return chunks
    finally:
        if aborted:
            _close_response_discard(response)
        else:
            response.close()


class _FileState:
    """Per-file assembly, in-flight sequential hashing, and publication state for ``iter_verified_many``."""

    def __init__(self, job: FetchJob, *, dest_exists_hint: bool) -> None:
        self.job: FetchJob = job
        self.resolved_url: str = job.url
        self.staged: Path = job.dest.with_name(job.dest.name + ".part")
        self.dest_exists_hint: bool = dest_exists_hint
        self.started_s: float = 0.0
        self.lock: threading.Lock = threading.Lock()
        self.url_lock: threading.Lock = threading.Lock()
        self.writes_cond: threading.Condition = threading.Condition(self.lock)
        self.hash_lock: threading.Lock = threading.Lock()
        self.fd: int | None = None
        self.active_writes: int = 0
        self.generation: int = 0
        self.ranges: list[ByteRange] = []
        self.tasks: list[_RangeTask] = []
        self.claimed: set[int] = set()
        self.written_ranges: int = 0
        self.written_bytes: int = 0
        self.next_hash_idx: int = 0
        self.pending_hash: dict[int, tuple[list[bytes], int] | None] = {}
        self.hasher: Hasher | None = None
        self.done: bool = False

    def current_url(self) -> str:
        """Latest resolved transfer URL for this file."""
        with self.lock:
            return self.resolved_url

    def refresh_url(self, session: requests.Session, failed_url: str | None) -> str:
        """Resolve or refresh ``resolved_url`` via ``job.resolve_url``, coalescing concurrent 403 refreshes."""
        resolver: Callable[[requests.Session], str] | None = self.job.resolve_url
        if resolver is None:
            return self.job.url
        with self.url_lock:
            with self.lock:
                if failed_url is not None and self.resolved_url != failed_url:
                    return self.resolved_url
            fresh: str = resolver(session)
            with self.lock:
                self.resolved_url = fresh
                return self.resolved_url

    def reset_for_ranges(self, ranges: list[ByteRange]) -> None:
        """Initialize range assembly state."""
        self.ranges = ranges
        self.claimed.clear()
        self.written_ranges = 0
        self.written_bytes = 0
        self.next_hash_idx = 0
        self.pending_hash.clear()
        algorithm: DigestAlgorithm | None = self.job.expected.algorithm
        self.hasher = None if algorithm is None else new_hasher(algorithm, self.job.expected.size_bytes)

    def close_fd(self, *, mark_done: bool = False) -> None:
        """Close the staged file descriptor if open, waiting for any in-progress pwrite to finish."""
        with self.writes_cond:
            if mark_done:
                self.done = True
            while self.active_writes > 0:
                self.writes_cond.wait()
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None

    def _drain_hash(self, scheduler: _RangeScheduler) -> None:
        """Feed every contiguous ready range into ``self.hasher`` in offset order."""
        if self.hasher is None:
            return
        with self.hash_lock:
            while True:
                with self.lock:
                    if self.next_hash_idx not in self.pending_hash:
                        return
                    idx: int = self.next_hash_idx
                    entry: tuple[list[bytes], int] | None = self.pending_hash.pop(idx)
                    self.next_hash_idx += 1
                    byte_range: ByteRange = self.ranges[idx]
                    fd: int | None = self.fd
                if entry is not None:
                    chunks, nbytes = entry
                    scheduler.release_hash_buffer(nbytes)
                    for chunk in chunks:
                        self.hasher.update(chunk)
                else:
                    if fd is None:
                        raise RuntimeError(f"{self.staged}: closed before reading spilled range {idx}")
                    feed(self.hasher, self.staged, byte_range.start, byte_range.end + 1)

    def on_range_data(
        self,
        index: int,
        byte_range: ByteRange,
        generation: int,
        chunks: list[bytes],
        config: RangeFetchConfig,
        scheduler: _RangeScheduler,
    ) -> FetchResult | None:
        """Commit one completed range; return ``FetchResult`` when this was the file's final range."""
        with self.lock:
            if self.done or generation != self.generation or index in self.claimed:
                return None
            self.claimed.add(index)
            if self.fd is None:
                self.fd = os.open(self.staged, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
            fd: int = self.fd
            self.active_writes += 1

        try:
            _pwrite_chunks(fd, chunks, byte_range.start)
        finally:
            with self.writes_cond:
                self.active_writes -= 1
                if self.active_writes == 0:
                    self.writes_cond.notify_all()

        nbytes: int = sum(len(chunk) for chunk in chunks)
        with self.lock:
            if self.done or generation != self.generation:
                return None
            if self.hasher is not None:
                keep_in_ram: bool = index == self.next_hash_idx or scheduler.try_reserve_hash_buffer(nbytes, config.max_hash_buffer_bytes)
                if keep_in_ram and index == self.next_hash_idx:
                    scheduler.reserve_hash_buffer(nbytes)
                self.pending_hash[index] = (chunks, nbytes) if keep_in_ram else None
            self.written_ranges += 1
            self.written_bytes += nbytes
            is_last: bool = self.written_ranges == len(self.ranges)

        self._drain_hash(scheduler)
        if not is_last:
            return None
        digest: str | None = None if self.hasher is None else self.hasher.hexdigest()
        with self.writes_cond:
            while self.active_writes > 0:
                self.writes_cond.wait()
            if self.fd is not None:
                os.fchmod(self.fd, 0o644)
                os.close(self.fd)
                self.fd = None
            self.done = True

        publish_fetched(self.staged, self.job, self.written_bytes, digest)
        return FetchResult(job=self.job, fetched=True, elapsed_s=time.perf_counter() - self.started_s)


class _RangeTask:
    """One scheduled byte range (or whole-file GET) inside ``_RangeScheduler``."""

    __slots__ = (
        "file_state",
        "index",
        "byte_range",
        "generation",
        "done",
        "last_launched_s",
        "active_attempts",
        "hedges_launched",
        "failures",
        "slow_aborts",
        "last_error",
    )

    def __init__(self, file_state: _FileState, index: int, byte_range: ByteRange, *, generation: int) -> None:
        self.file_state: _FileState = file_state
        self.index: int = index
        self.byte_range: ByteRange = byte_range
        self.generation: int = generation
        self.done: threading.Event = threading.Event()
        self.last_launched_s: float = 0.0
        self.active_attempts: int = 0
        self.hedges_launched: int = 0
        self.failures: int = 0
        """Failed rounds (a hedge race is one round)."""
        self.slow_aborts: int = 0
        """Rate-floor aborts: a hedge signal, not a failure; after ``SLOW_ABORTS_UNFLOORED`` the range runs without the floor."""
        self.last_error: str = ""


class _RangeScheduler:
    """Shared priority scheduler and tail/outlier hedger for ``iter_verified_many``."""

    def __init__(
        self,
        files: Sequence[_FileState],
        *,
        workers: int,
        config: RangeFetchConfig,
        admit: Callable[[FetchJob], bool] | None = None,
        isolate_failures: bool = False,
    ) -> None:
        self.workers: int = workers
        self.config: RangeFetchConfig = config
        self.admit: Callable[[FetchJob], bool] | None = admit
        """Asked (under the scheduler lock, never blocking) before the next file starts; False holds it back for now. A file
        already on disk under its name is not asked: it is checked, and only transferred when it does not match."""
        self.isolate_failures: bool = isolate_failures
        """A file that fails is reported alone (``FetchFailure``) and the others go on; otherwise it fails the batch."""
        self.reported: set[Path] = set()
        """Destinations already completed or failed."""
        self.lock: threading.Lock = threading.Lock()
        self.cond: threading.Condition = threading.Condition(self.lock)
        self.pending_files: deque[_FileState] = deque(files)
        self.preparing_file: bool = False
        self.ready_ranges: deque[_RangeTask] = deque()
        self.in_flight: list[_RangeTask] = []
        self.remaining_files: int = len(files)
        self.cancel_event: threading.Event = threading.Event()
        self.completed: queue.Queue[FetchResult | FetchFailure | BaseException | None] = queue.Queue()
        self.error: BaseException | None = None
        self.range_durations_s: deque[float] = deque(maxlen=64)
        self._hash_buf_lock: threading.Lock = threading.Lock()
        self.hash_buffer_bytes: int = 0

    def reserve_hash_buffer(self, nbytes: int) -> None:
        with self._hash_buf_lock:
            self.hash_buffer_bytes += nbytes

    def try_reserve_hash_buffer(self, nbytes: int, cap: int) -> bool:
        with self._hash_buf_lock:
            if self.hash_buffer_bytes + nbytes <= cap:
                self.hash_buffer_bytes += nbytes
                return True
            return False

    def release_hash_buffer(self, nbytes: int) -> None:
        with self._hash_buf_lock:
            self.hash_buffer_bytes = max(0, self.hash_buffer_bytes - nbytes)

    def _hedge_threshold_s(self, has_queued_work: bool) -> float:
        base: float = self.config.hedge_delay_s
        if not has_queued_work or len(self.range_durations_s) < 4:
            return base
        return max(base, 2.5 * statistics.median(self.range_durations_s))

    def _pick_hedge_locked(self, now: float, has_queued_work: bool) -> tuple[_RangeTask | None, float | None]:
        """Pick an overdue in-flight range to hedge, or return seconds until the next one becomes eligible."""
        if self.config.hedge_delay_s <= 0.0 or self.config.max_hedges <= 0:
            return None, None
        if has_queued_work:
            active_hedges: int = sum(1 for task in self.in_flight if task.active_attempts > 1)
            if active_hedges >= max(1, self.workers // 4):
                return None, None
        threshold: float = self._hedge_threshold_s(has_queued_work)
        next_wait: float | None = None
        for task in self.in_flight:
            if task.done.is_set() or task.hedges_launched >= self.config.max_hedges or task.generation != task.file_state.generation:
                continue
            elapsed: float = now - task.last_launched_s
            if elapsed >= threshold:
                task.active_attempts += 1
                task.hedges_launched += 1
                task.last_launched_s = now
                return task, None
            remaining: float = threshold - elapsed
            if next_wait is None or remaining < next_wait:
                next_wait = remaining
        return None, next_wait

    def next_task(self) -> _FileState | _RangeTask | None:
        """Pop the next unit of work for a worker thread, blocking until work, a hedge window, or shutdown."""
        with self.cond:
            while True:
                if self.cancel_event.is_set():
                    return None
                has_queued: bool = bool(self.ready_ranges or self.pending_files)
                now: float = time.monotonic()
                hedged, next_hedge_wait = self._pick_hedge_locked(now, has_queued)
                if hedged is not None:
                    return hedged
                while self.ready_ranges:
                    task: _RangeTask = self.ready_ranges.popleft()
                    if task.done.is_set() or task.generation != task.file_state.generation:
                        continue
                    task.last_launched_s = now
                    task.active_attempts += 1
                    self.in_flight.append(task)
                    return task
                held_back: bool = False
                if self.pending_files and not self.preparing_file:
                    head: _FileState = self.pending_files[0]
                    if self.admit is None or head.dest_exists_hint or self.admit(head.job):
                        self.preparing_file = True
                        return self.pending_files.popleft()
                    held_back = True
                if self.remaining_files == 0:
                    return None
                idle_s: float = ADMIT_POLL_S if held_back else 0.5
                self.cond.wait(timeout=min(next_hedge_wait, idle_s) if next_hedge_wait is not None else idle_s)

    def finish_prepare(self) -> None:
        """Release the prepare gate when a file returns early or fails before enqueueing ranges."""
        with self.cond:
            self.preparing_file = False
            self.cond.notify_all()

    def enqueue_file_ranges(self, file_state: _FileState, tasks: list[_RangeTask]) -> _RangeTask:
        """Queue ranges 1..k-1 for sibling workers, release the prepare gate, and return range 0 claimed in-flight."""
        now: float = time.monotonic()
        first: _RangeTask = tasks[0]
        first.last_launched_s = now
        first.active_attempts = 1
        with self.cond:
            self.preparing_file = False
            self.in_flight.append(first)
            if len(tasks) > 1:
                self.ready_ranges.extend(tasks[1:])
            self.cond.notify_all()
        return first

    def finish_range_success(self, task: _RangeTask, elapsed_s: float) -> None:
        with self.cond:
            task.active_attempts = max(0, task.active_attempts - 1)
            if task in self.in_flight:
                self.in_flight.remove(task)
            self.range_durations_s.append(elapsed_s)
            self.cond.notify_all()

    def finish_range_aborted(self, task: _RangeTask) -> None:
        with self.cond:
            task.active_attempts = max(0, task.active_attempts - 1)
            if task.active_attempts == 0 and task in self.in_flight:
                self.in_flight.remove(task)
            self.cond.notify_all()

    def handle_range_failure(self, task: _RangeTask, failure: Exception) -> tuple[bool, float, Exception | None]:
        """Record a failed range attempt; return ``(should_requeue, backoff_s, exhausted)``: ``exhausted`` is the error to fail
        the file with (``file_failed``) once its attempts ran out."""
        with self.cond:
            task.active_attempts = max(0, task.active_attempts - 1)
            if task.done.is_set() or self.cancel_event.is_set() or task.generation != task.file_state.generation:
                if task.active_attempts == 0 and task in self.in_flight:
                    self.in_flight.remove(task)
                self.cond.notify_all()
                return False, 0.0, None
            task.last_error = f"{type(failure).__name__}: {failure}"
            if task.active_attempts > 0:  # a losing hedge: the round goes on with its other attempt
                return False, 0.0, None
            if task in self.in_flight:
                self.in_flight.remove(task)
            if isinstance(failure, _SlowStreamError):
                task.slow_aborts += 1
            else:
                task.failures += 1
            if task.failures >= self.config.attempts:
                exhausted: RuntimeError = RuntimeError(
                    f"{self.config.attempts} attempts at {task.file_state.job.url} ({task.byte_range.header}) all failed, last: {task.last_error}"
                )
                return False, 0.0, exhausted
            backoff: tuple[float, ...] = self.config.retry_backoff_s
            return True, backoff[min(task.failures + task.slow_aborts - 1, len(backoff) - 1)], None

    def requeue_range(self, task: _RangeTask) -> None:
        with self.cond:
            if not self.cancel_event.is_set() and not task.done.is_set() and task.generation == task.file_state.generation:
                task.last_launched_s = 0.0
                self.ready_ranges.appendleft(task)
                self.cond.notify()

    def abandon(self, file_state: _FileState) -> bool:
        """Stop every range of ``file_state`` (its in-flight GETs drop out at their next chunk, their bytes are never written),
        give back its hash buffer and close its file once no write runs. Returns whether this call abandoned it: the caller
        then owns the file alone (fails it, or fetches it again on one stream)."""
        with self.cond:
            with file_state.lock:
                if file_state.done:
                    return False
                file_state.done = True
                file_state.generation += 1
                for task in file_state.tasks:
                    task.done.set()
                for item in file_state.pending_hash.values():
                    if item is not None:
                        self.release_hash_buffer(item[1])
                file_state.pending_hash.clear()
            self.in_flight = [task for task in self.in_flight if task.file_state is not file_state]
            self.ready_ranges = deque(task for task in self.ready_ranges if task.file_state is not file_state)
        file_state.close_fd()
        return True

    def complete_file(self, result: FetchResult) -> None:
        with self.cond:
            self.reported.add(result.job.dest)
            self.remaining_files -= 1
            self.completed.put(result)
            if self.remaining_files == 0:
                self.completed.put(None)
                self.cond.notify_all()

    def fail_locked(self, exc: BaseException) -> None:
        if self.error is None:
            self.error = exc
            self.cancel_event.set()
            self.completed.put(exc)
            self.cond.notify_all()

    def fail(self, exc: BaseException) -> None:
        with self.cond:
            self.fail_locked(exc)

    def file_failed(self, file_state: _FileState, exc: Exception) -> None:
        """One file failed for good: alone (``isolate_failures``, a beartype violation excepted) or with the whole batch."""
        if not self.isolate_failures or (BeartypeException and isinstance(exc, BeartypeException)):
            self.fail(exc)
            return
        with self.cond:
            if file_state.job.dest in self.reported:
                return
            self.reported.add(file_state.job.dest)
            with suppress(ValueError):
                self.pending_files.remove(file_state)
        self.abandon(file_state)
        with self.cond:
            self.remaining_files -= 1
            self.completed.put(FetchFailure(file_state.job, exc))
            if self.remaining_files == 0:
                self.completed.put(None)
            self.cond.notify_all()


def _run_batch(
    jobs: Sequence[FetchJob],
    *,
    workers: int,
    timeout_s: float,
    largest_first: bool,
    config: RangeFetchConfig,
    admit: Callable[[FetchJob], bool] | None,
    on_failure: Callable[[FetchFailure], None] | None,
) -> Iterator[FetchResult]:
    """Core keep-alive, ranged, hedged batch downloader yielding each ``FetchResult`` as its file finishes; with ``on_failure``,
    a failed file is handed to it (on the iterating thread) and the others go on."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if not jobs:
        return

    ordered: list[FetchJob] = order_jobs(jobs, largest_first=largest_first)
    existing_names: dict[Path, set[str]] = {}
    for parent in {job.dest.parent for job in ordered}:
        parent.mkdir(parents=True, exist_ok=True)
        existing_names[parent] = {entry.name for entry in os.scandir(parent)}

    files: list[_FileState] = [
        _FileState(job, dest_exists_hint=job.dest.name in existing_names[job.dest.parent])
        for job in ordered
    ]

    max_ranges: int = sum(max(1, len(plan_ranges(f.job.expected.size_bytes, config.range_bytes))) for f in files)
    n_workers: int = max(1, min(workers, max_ranges))
    scheduler: _RangeScheduler = _RangeScheduler(files, workers=n_workers, config=config, admit=admit, isolate_failures=on_failure is not None)

    def execute_range(task: _RangeTask, session: requests.Session) -> None:
        attempt_started: float = time.monotonic()
        used_url: str = task.file_state.current_url()
        try:
            chunks: list[bytes] | None = _download_range_once(
                task.file_state.job,
                task.byte_range,
                session=session,
                timeout_s=timeout_s,
                config=config,
                cancel_event=scheduler.cancel_event,
                done_event=task.done,
                floor=task.slow_aborts < SLOW_ABORTS_UNFLOORED,
                url=used_url,
            )
        except RemoteChanged as changed:  # no retry brings back the version the other ranges came from
            scheduler.finish_range_aborted(task)
            scheduler.file_failed(task.file_state, changed)
            return
        except _RangeUnsupported:
            scheduler.finish_range_aborted(task)
            if scheduler.abandon(task.file_state):  # this worker alone now owns the file: one plain GET, streamed to disk
                stream_whole(task.file_state, session)
            return
        except (requests.RequestException, _SlowStreamError, _TruncatedRangeError) as failure:
            if (
                isinstance(failure, requests.HTTPError)
                and failure.response is not None
                and failure.response.status_code == 403
                and task.file_state.job.resolve_url is not None
            ):
                try:
                    task.file_state.refresh_url(session, used_url)
                except (requests.RequestException, RuntimeError) as refresh_err:
                    failure = refresh_err
            should_requeue, delay_s, exhausted = scheduler.handle_range_failure(task, failure)
            if exhausted is not None:
                scheduler.file_failed(task.file_state, exhausted)
                return
            if should_requeue:
                print(
                    f"  warning: range {task.byte_range.header} of {used_url.split('?', 1)[0]} failed ({type(failure).__name__}: {failure}); "
                    f"retrying ({task.failures}/{config.attempts} failures, {task.slow_aborts} slow aborts)",
                    file=sys.stderr,
                )
                if delay_s <= 0.0 or not scheduler.cancel_event.wait(delay_s):
                    scheduler.requeue_range(task)
            return

        if chunks is None:
            scheduler.finish_range_aborted(task)
            return
        task.done.set()
        scheduler.finish_range_success(task, time.monotonic() - attempt_started)
        result: FetchResult | None = task.file_state.on_range_data(
            task.index, task.byte_range, task.generation, chunks, config, scheduler
        )
        if result is not None:
            scheduler.complete_file(result)

    def stream_whole(file_state: _FileState, session: requests.Session) -> None:
        """The file on one plain GET streamed to disk (``stream_to``), for a server that answered 200 to ``Range``: memory
        stays at one block however large the file."""
        job: FetchJob = file_state.job
        try:
            used_url: str = file_state.current_url()
            digest: str | None = None
            for attempt in range(2):
                file_state.staged.unlink(missing_ok=True)  # the ranges written so far are not a prefix to resume
                try:
                    digest = stream_to(
                        used_url, file_state.staged, timeout_s=min(timeout_s, config.stall_timeout_s), attempts=config.attempts, label=None,
                        algorithm=job.expected.algorithm, size_bytes=job.expected.size_bytes, head=False, session=session,
                        backoff=config.retry_backoff_s, cancel=scheduler.cancel_event,
                    )  # fmt: skip
                    break
                except requests.HTTPError as error:
                    if attempt == 1 or error.response is None or error.response.status_code != 403 or job.resolve_url is None:
                        raise
                    used_url = file_state.refresh_url(session, used_url)
            file_state.staged.chmod(0o644)
            publish_fetched(file_state.staged, job, file_state.staged.stat().st_size, digest)
        except Exception as error:  # noqa: BLE001 — file_failed fails the batch (always for a beartype violation) unless the caller isolates failures
            scheduler.file_failed(file_state, error)
            return
        scheduler.complete_file(FetchResult(job=job, fetched=True, elapsed_s=time.perf_counter() - file_state.started_s))

    def prepare_file(file_state: _FileState, session: requests.Session) -> None:
        first: _RangeTask | None = None
        try:
            job: FetchJob = file_state.job
            if file_state.dest_exists_hint and matches_file(job.dest, job.expected):
                file_state.done = True
                scheduler.complete_file(FetchResult(job=job, fetched=False, elapsed_s=0.0))
                return
            if scheduler.cancel_event.is_set():
                return
            file_state.started_s = time.perf_counter()
            if job.expected.size_bytes == 0:
                algorithm: DigestAlgorithm | None = job.expected.algorithm
                digest: str | None = None if algorithm is None else new_hasher(algorithm, 0).hexdigest()
                fd: int = os.open(file_state.staged, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
                try:
                    os.fchmod(fd, 0o644)
                finally:
                    os.close(fd)
                publish_fetched(file_state.staged, job, 0, digest)
                file_state.done = True
                scheduler.complete_file(FetchResult(job=job, fetched=True, elapsed_s=time.perf_counter() - file_state.started_s))
                return

            if job.resolve_url is not None:
                file_state.refresh_url(session, None)
            ranges: list[ByteRange] = plan_ranges(job.expected.size_bytes, config.range_bytes)
            with file_state.lock:
                file_state.reset_for_ranges(ranges)
                tasks: list[_RangeTask] = [_RangeTask(file_state, idx, byte_range, generation=file_state.generation) for idx, byte_range in enumerate(ranges)]
                file_state.tasks = tasks
            first = scheduler.enqueue_file_ranges(file_state, tasks)
        finally:
            if first is None:
                scheduler.finish_prepare()
        execute_range(first, session)

    def worker_loop() -> None:
        session: requests.Session = _make_session()
        try:
            while True:
                item: _FileState | _RangeTask | None = scheduler.next_task()
                if item is None:
                    return
                try:
                    if isinstance(item, _FileState):
                        prepare_file(item, session)
                    else:
                        execute_range(item, session)
                except Exception as exc:  # noqa: BLE001 — file_failed fails the batch unless the caller isolates failures
                    scheduler.file_failed(item if isinstance(item, _FileState) else item.file_state, exc)
        except BaseException as exc:  # noqa: BLE001 — propagate every worker failure (including BeartypeException) to the caller
            scheduler.fail(exc)
        finally:
            session.close()

    threads: list[threading.Thread] = [
        threading.Thread(target=worker_loop, name=f"dataforge-fetch-{i}", daemon=True) for i in range(n_workers)
    ]
    for thread in threads:
        thread.start()

    finished: bool = False
    try:
        while True:
            event: FetchResult | FetchFailure | BaseException | None = scheduler.completed.get()
            if event is None:
                finished = True
                break
            if isinstance(event, BaseException):
                raise event
            if isinstance(event, FetchFailure):
                assert on_failure is not None  # only an isolating scheduler reports one
                on_failure(event)
                continue
            yield event
    finally:
        scheduler.cancel_event.set()
        with scheduler.cond:
            scheduler.cond.notify_all()
        for file_state in files:
            file_state.close_fd(mark_done=True)
        # Every file done: join briefly; a worker still blocked inside a dead losing-hedge socket cannot touch any closed file
        # and exits on its own once stall_timeout_s fires. Stopped early (an error, a caller that stopped): wait for every
        # worker, so no transfer still writes (a single-stream fallback writes through its own file) once this returns.
        deadline: float | None = time.monotonic() + 0.25 if finished else None
        for thread in threads:
            thread.join(timeout=None if deadline is None else max(0.0, deadline - time.monotonic()))


def iter_verified_many(
    jobs: Sequence[FetchJob],
    *,
    workers: int,
    report: FetchReport | None = None,
    timeout_s: float = 60.0,
    largest_first: bool = True,
    config: RangeFetchConfig | None = None,
    admit: Callable[[FetchJob], bool] | None = None,
    on_failure: Callable[[FetchFailure], None] | None = None,
) -> Generator[FetchResult, None, None]:
    """Fetch ``jobs`` over keep-alive connections with parallel byte ranges and hedged retries, yielding each verified file as it lands.

    Large files are split into ``config.range_bytes`` ranges fetched across the shared ``workers`` pool (one HTTP
    ``Session`` per worker thread, no ``HEAD`` before ``GET``), scheduled largest first so big files start at t=0.
    Each file is hashed on the way in, given mode 644 via ``fchmod``, and atomically renamed to ``job.dest`` only
    once its size and digest match ``job.expected``. A caller that breaks out early cancels remaining transfers cleanly.

    ``admit(job)`` is asked, without blocking and in schedule order, before each file not on disk starts; False holds that file (and the
    ones after it) back while the started files' ranges go on, and it is asked again every ``ADMIT_POLL_S`` (back-pressure
    for a byte budget). Without ``on_failure`` the first lasting failure cancels the batch and raises; with it, the failed
    file goes to ``on_failure`` (on the iterating thread) and the other files go on.
    """
    cfg: RangeFetchConfig = config if config is not None else RangeFetchConfig()
    for result in _run_batch(jobs, workers=workers, timeout_s=timeout_s, largest_first=largest_first, config=cfg, admit=admit, on_failure=on_failure):
        if report is not None:
            report.count(result.fetched, result.job.expected.size_bytes)
        yield result


def http_head(url: str, *, session: requests.Session | None = None, timeout_s: float = 30.0, attempts: int = ATTEMPTS) -> RemoteFileMeta:
    """Issue one retrying HTTP ``HEAD`` and return ``Content-Length``, ``ETag`` and ``Accept-Ranges``."""
    last_failure: str = ""
    own_session: requests.Session | None = None if session is not None else _make_session()
    active_session: requests.Session = session if session is not None else own_session  # type: ignore[assignment]
    try:
        for attempt in attempts_of(url, attempts):
            try:
                response: requests.Response = active_session.head(url, headers=IDENTITY, timeout=timeout_s, allow_redirects=True)
                response.raise_for_status()
                announced: str | None = response.headers.get("Content-Length")
                size_bytes: int | None = int(announced) if announced is not None else None
                etag: str | None = response.headers.get("ETag")
                accept_ranges: bool = response.headers.get("Accept-Ranges", "").lower() == "bytes"
                return RemoteFileMeta(size_bytes=size_bytes, etag=etag, accept_ranges=accept_ranges)
            except requests.RequestException as failure:
                last_failure = f"{type(failure).__name__}: {failure}"
                print(f"  warning: HEAD attempt {attempt}/{attempts} at {url} failed ({last_failure})", file=sys.stderr)
    finally:
        if own_session is not None:
            own_session.close()
    raise RuntimeError(f"{attempts} HEAD attempts at {url} all failed, last: {last_failure}")


@overload
def http_head_many(urls: Sequence[str], *, workers: int = ..., missing_ok: Literal[False] = ...) -> list[RemoteFileMeta]: ...
@overload
def http_head_many(urls: Sequence[str], *, workers: int = ..., missing_ok: Literal[True]) -> list[RemoteFileMeta | None]: ...
def http_head_many(urls: Sequence[str], *, workers: int = 32, missing_ok: bool = False) -> list[RemoteFileMeta] | list[RemoteFileMeta | None]:
    """:func:`http_head` for many URLs on ``workers`` threads, each reusing one keep-alive session; results in ``urls`` order.

    ``missing_ok`` gives None for a URL whose ``HEAD`` still fails after the retries, instead of raising.
    """
    local: threading.local = threading.local()
    sessions: list[requests.Session] = []
    sessions_lock: threading.Lock = threading.Lock()

    def head(url: str) -> RemoteFileMeta | None:
        session: requests.Session | None = getattr(local, "session", None)
        if session is None:
            session = local.session = _make_session()
            with sessions_lock:
                sessions.append(session)
        try:
            return http_head(url, session=session)
        except RuntimeError:  # unavailable after the retries
            if missing_ok:
                return None
            raise

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(head, urls))  # pyrefly: ignore[bad-return]
    finally:
        for session in sessions:
            session.close()


def http_fetch_parallel(
    url: str,
    *,
    dest: Path,
    workers: int = 8,
    timeout_s: float = 60.0,
    meta: RemoteFileMeta | None = None,
    config: RangeFetchConfig | None = None,
) -> None:
    """Fetch one remote file into ``dest`` (mode 644, atomic replace) using parallel ``Range`` GETs when supported.

    Every range is bound to the ``HEAD``'s strong ``ETag`` (``If-Match``), so the file is one version of the object; a version
    change midway raises ``RemoteChanged``. One coherent stream (``stream_to``) fetches it instead when the server omits
    ``Content-Length``, does not advertise ``Accept-Ranges: bytes`` or names no strong ``ETag``.
    """
    cfg: RangeFetchConfig = config if config is not None else RangeFetchConfig()
    remote: RemoteFileMeta = meta if meta is not None else http_head(url, timeout_s=min(timeout_s, 30.0), attempts=cfg.attempts)
    strong: bool = remote.etag is not None and not remote.etag.startswith("W/")
    if remote.size_bytes is not None and remote.size_bytes > 0 and remote.accept_ranges and strong:
        job: FetchJob = FetchJob(url=url, dest=dest, expected=FileIntegrity(remote.size_bytes, None, None), etag=remote.etag)
        try:
            for _ in _run_batch([job], workers=workers, timeout_s=timeout_s, largest_first=False, config=cfg, admit=None, on_failure=None):
                pass
        except BaseException:
            dest.with_name(dest.name + ".part").unlink(missing_ok=True)  # ranges of a version that is gone, or of a failed fetch
            raise
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    staged: Path = dest.with_name(dest.name + ".part")
    stream_to(url, staged, timeout_s=timeout_s, attempts=cfg.attempts, label=None, algorithm=None, size_bytes=0)
    staged.chmod(0o644)
    os.replace(staged, dest)


HF_ZIP_BLOCK_BYTES: int = 16 * 1024 * 1024
"""Range-read block of ``hf_zip``. Every block is one Hub ``resolve`` call (rate-limited, 3,000 per 5 min per IP) that
redirects to the CDN, so blocks this size keep a read near one call per 10 MB: measured on TartanAir, 4 calls for
one trajectory's 1.3 MB of IMU (22 members) and 10 for its 95 MB of one camera (153 members, 5.6 s)."""


def hf_zip(filesystem: HfFileSystem, repo_id: str, revision: str, path: str) -> ZipFile:
    """Range-read a zip of a dataset repo at a pinned revision; only the central directory and the members read move.

    ``HfFileSystem`` retries a failed or rate-limited (429) block a bounded number of times.
    """
    handle: object = filesystem.open(f"datasets/{repo_id}@{revision}/{path}", "rb", block_size=HF_ZIP_BLOCK_BYTES)
    return ZipFile(cast(IO[bytes], handle))


def extract_zip_members(archive: ZipFile, members: Iterable[ZipInfo], root: Path, report: FetchReport) -> None:
    """Write each member to ``root/<member name>`` in archive order through a ``.part`` file.

    A member already on disk at its uncompressed size is skipped, so an interrupted run restarts where it stopped; a
    partial member restarts from zero. ``zipfile`` checks each member's CRC-32 on the full read.

    Raises:
        ValueError: A member name leaves ``root``, or a written file's size is not the member's (the file is deleted).
        zipfile.BadZipFile: A member's CRC does not match.
    """
    for info in sorted(members, key=lambda info: info.header_offset):
        name: PurePosixPath = PurePosixPath(info.filename)
        if ".." in name.parts or name.is_absolute():
            raise ValueError(f"zip member {info.filename!r} would land outside {root}")
        target: Path = root / info.filename
        integrity: FileIntegrity = FileIntegrity(info.file_size, None, None)
        if matches_file(target, integrity):
            report.count(False, info.file_size)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path = target.with_name(f"{target.name}.part")
        with archive.open(info) as source, temporary.open("wb") as output:
            shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
        try:
            publish_verified(temporary, target, integrity)
        except IntegrityError as error:
            temporary.unlink()
            raise ValueError(f"{error}; deleted") from None
        report.count(True, info.file_size)


def transfer_error(where: str, error: HfHubHTTPError | httpx.HTTPError) -> RuntimeError:
    """Name the file and the status only: the Hub's own message carries the signed CDN URL of the redirect."""
    # No annotation: huggingface_hub types the response as httpx or httpx2 depending on its version.
    response = error.response if isinstance(error, HfHubHTTPError | httpx.HTTPStatusError) else None
    status: str = f"HTTP {response.status_code}" if response is not None else "no response"
    return RuntimeError(f"{where}: {type(error).__name__} ({status})")


@dataclass(frozen=True, slots=True)
class HfFileInfo:
    """One file of a pinned Hub listing, with both hashes the Hub reports."""

    path: str
    """Repo-relative path, also the ``local_dir``-relative destination."""
    size_bytes: int
    """Exact size in bytes."""
    lfs_sha256: str | None
    """LFS content hash; ``None`` for files stored in git."""
    blob_id: str
    """Git blob sha1: the content hash of a file stored in git (of its pointer for an LFS file)."""

    @property
    def integrity(self) -> FileIntegrity:
        """The content hash the Hub ships: the LFS sha256, else the git blob sha1."""
        if self.lfs_sha256 is not None:
            return FileIntegrity(self.size_bytes, "sha256", self.lfs_sha256)
        return FileIntegrity(self.size_bytes, "git-sha1", self.blob_id)


def hf_file_info(entry: RepoFile) -> HfFileInfo:
    """Adapt one ``RepoFile`` of a Hub listing."""
    return HfFileInfo(entry.path, entry.size, entry.lfs.sha256 if entry.lfs is not None else None, entry.blob_id)


def hf_list_files(repo_id: str, revision: str, path_in_repo: str | None = None) -> list[HfFileInfo]:
    """Every dataset file under ``path_in_repo`` at a pinned revision, in one recursive listing call. A commit's listing never
    changes, so this process lists it once (a tier run lists the repo to pick its rows, then again for their files)."""
    if re.fullmatch(r"[0-9a-f]{40}", revision) is not None:
        return list(_commit_listing(repo_id, revision, path_in_repo))
    entries = HfApi().list_repo_tree(repo_id, repo_type="dataset", revision=revision, path_in_repo=path_in_repo, recursive=True)
    return [hf_file_info(entry) for entry in entries if isinstance(entry, RepoFile)]


@functools.cache
def _commit_listing(repo_id: str, revision: str, path_in_repo: str | None) -> tuple[HfFileInfo, ...]:
    """``hf_list_files`` at a commit, once per process."""
    entries = HfApi().list_repo_tree(repo_id, repo_type="dataset", revision=revision, path_in_repo=path_in_repo, recursive=True)
    return tuple(hf_file_info(entry) for entry in entries if isinstance(entry, RepoFile))


def hf_lfs_files(repo_id: str, names: Sequence[str], *, revision: str, repo_type: HfRepoType = "dataset") -> list[HfFileInfo]:
    """The named files at ``revision``, in the order given; each must be an LFS file."""
    require_commit_sha(revision)
    found: dict[str, HfFileInfo] = {}
    for info in HfApi().get_paths_info(repo_id, list(names), repo_type=repo_type, revision=revision):
        if isinstance(info, RepoFile) and info.lfs is not None:
            found[info.path] = hf_file_info(info)
    missing: list[str] = [name for name in names if name not in found]
    if missing:
        raise FileNotFoundError(f"{repo_id}@{revision} has no LFS file {missing}")
    return [found[name] for name in names]


def set_aside(path: Path, reason: str) -> Path:
    """Rename ``path`` to the first free ``<name>.<reason>-<n>``; nothing is deleted or overwritten."""
    n: int = 0
    while (kept := path.with_name(f"{path.name}.{reason}-{n}")).exists():
        n += 1
    path.rename(kept)
    return kept


def hf_fetch_verified(repo_id: str, file: HfFileInfo, *, local_dir: Path, revision: str, repo_type: HfRepoType = "dataset") -> bool:
    """Fetch one file unless ``local_dir`` already holds its exact bytes; return whether bytes were fetched.

    The file lands under ``local_dir/.dataforge-staging`` and is published by ``publish_verified`` only after
    its size and hash match, so the destination only ever holds verified bytes. A destination that does not
    match is kept as ``<name>.stale-<n>`` until the replacement is ready; a staged file that fails its check is
    kept as ``<name>.<algorithm>-mismatch-<n>`` (``sha256`` for an LFS file) and the call raises, so the next
    run fetches again.

    huggingface_hub (1.28) does not resume: an interrupted transfer restarts from zero. hf_xet's chunk cache
    (``HF_XET_CACHE``, default ``~/.cache/huggingface/xet``, outside ``local_dir``) can make a quick retry cheap.
    """
    require_commit_sha(revision)
    dest: Path = local_dir / file.path
    if matches_file(dest, file.integrity):
        return False
    staged: Path = local_dir / STAGING_DIR / file.path
    if not matches_file(staged, file.integrity):
        hf_fetch_files(repo_id, [file.path], local_dir=local_dir / STAGING_DIR, revision=revision, repo_type=repo_type)
    try:
        publish_verified(staged, dest, file.integrity, set_aside_replaced=True)
    except IntegrityError:
        algorithm: str | None = file.integrity.algorithm
        kept: Path = set_aside(staged, f"{algorithm}-mismatch")
        raise ValueError(f"{repo_id}@{revision} {file.path}: fetched bytes differ from the shipped size/{algorithm}; kept as {kept}, rerun") from None
    return True


def _hf_resolve_url(repo_id: str, revision: str, path: str) -> str:
    """Hub ``resolve`` URL for ``path`` at ``revision`` in dataset ``repo_id``."""
    return f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{path}"


class _Pacer:
    """At most ``limit`` calls in any ``window_s``: a caller past the limit sleeps until the oldest call leaves the window."""

    def __init__(self, limit: int, window_s: float) -> None:
        self.limit: int = limit
        self.window_s: float = window_s
        self.calls: deque[float] = deque()
        self.lock: threading.Lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now: float = time.monotonic()
            while self.calls and now - self.calls[0] >= self.window_s:
                self.calls.popleft()
            if len(self.calls) >= self.limit:
                time.sleep(self.calls[0] + self.window_s - now)
                self.calls.popleft()
            self.calls.append(time.monotonic())


HF_RESOLVES: _Pacer = _Pacer(2_700, 300.0)
"""The Hub allows about 3,000 ``resolve`` calls per 5 min per IP; every signing in this process shares one pace below it."""


def hf_cdn_url(session: requests.Session, repo_id: str, revision: str, path: str) -> tuple[str, int]:
    """The signed CDN URL a dataset file of a pinned Hub repo redirects to, and its size.

    A ``HEAD`` on the Hub's ``resolve`` URL answers 302 to the CDN (paced by ``HF_RESOLVES``; the CDN, which serves ranged
    ``GET``s at about 17 MB/s per stream, has no such limit). A ``session`` from ``_make_session`` carries the local Hub token,
    when there is one, so a gated repo the account may read signs like a public one.

    Raises:
        RuntimeError: The Hub answers anything but a redirect with a size, or every attempt fails.
    """
    resolve_url: str = _hf_resolve_url(repo_id, revision, path)
    label: str = f"{repo_id}@{revision[:8]}/{path}"
    for _ in attempts_of(label, ATTEMPTS):
        HF_RESOLVES.wait()
        try:
            response: requests.Response = session.head(resolve_url, allow_redirects=False, timeout=30)
        except requests.RequestException:
            continue
        if response.is_redirect and "Location" in response.headers:
            size: str | None = response.headers.get("X-Linked-Size") or response.headers.get("Content-Length")
            if size is not None:
                return urljoin(resolve_url, response.headers["Location"]), int(size)
        if response.status_code == 200 and "Content-Length" in response.headers:  # a small git (non-LFS) file is served in place
            return resolve_url, int(response.headers["Content-Length"])
        if response.status_code < 500 and response.status_code != 429:
            raise RuntimeError(f"{label}: resolve answered HTTP {response.status_code}, not a redirect to the CDN")
    raise RuntimeError(f"{label}: {ATTEMPTS} resolve attempts failed")


HF_STREAMS: int = 32
"""Parallel range GETs for whole Hub files: 17 MB/s per CDN stream, so 32 fill a 10 GbE link with room for slow streams."""


def hf_job(repo_id: str, path: str, dest: Path, integrity: FileIntegrity, *, revision: str) -> FetchJob:
    """A ``FetchJob`` for one Hub file at ``dest``. It signs its CDN URL lazily (``hf_cdn_url``): when the pool starts it, and
    again on HTTP 403, so a file held back by a raw budget never starts on an expired signature."""
    require_commit_sha(revision)
    return FetchJob(
        _hf_resolve_url(repo_id, revision, path), dest, integrity, resolve_url=lambda session: hf_cdn_url(session, repo_id, revision, path)[0]
    )


def hf_jobs(repo_id: str, files: Sequence[HfFileInfo], *, local_dir: Path, revision: str) -> list[FetchJob]:
    """One :func:`hf_job` per Hub file, into ``local_dir`` under its repo path."""
    return [hf_job(repo_id, file.path, local_dir / file.path, file.integrity, revision=revision) for file in files]


def hf_fetch_verified_many(
    repo_id: str, files: Sequence[HfFileInfo], *, local_dir: Path, revision: str, report: FetchReport, streams: int = HF_STREAMS
) -> None:
    """Fetch every file of ``files`` that ``local_dir`` does not already hold, as parallel hedged byte ranges from the Hub's CDN."""
    for _ in iter_verified_many(hf_jobs(repo_id, files, local_dir=local_dir, revision=revision), workers=streams, report=report, config=HEDGED):
        pass


@dataclass(frozen=True, slots=True)
class RemoteFiles:
    """What a dataset's selected rows fetch, for ``dataforge-tier``'s streaming engine: each row's files by row key (a row lands
    once all of its files have), and the pool to fetch them with."""

    rows: dict[str, list[FetchJob]]
    """``RemoteSequence.key`` -> the files only that row needs; files the rows share are fetched before ``remote_files`` returns."""
    streams: int = HF_STREAMS
    """Parallel range GETs across every file."""
    config: RangeFetchConfig = HEDGED
    """Range, floor and hedge tuning for the server."""
    unpack: Callable[[str], list[Path]] | None = None
    """Run on a row once all its files have landed, before it converts: extracts what ``discover`` reads from the row's archives
    and returns the files or folders it wrote, which belong to the row like its fetched files (raw goes after it converts)."""


@dataclass
class FetchReport:
    """What one download run moved; every dataset's summary line ends with ``summary()``."""

    fetched: int = 0
    """Files transferred."""
    skipped: int = 0
    """Files already complete on disk."""
    fetched_bytes: int = 0
    """Bytes transferred, as the source lists them."""
    started_s: float = field(default_factory=time.perf_counter)
    """``perf_counter`` when the run started."""

    def count(self, fetched: bool, size_bytes: int) -> None:
        """Count one file: transferred (``size_bytes`` of it) or already complete on disk."""
        if fetched:
            self.fetched += 1
            self.fetched_bytes += size_bytes
        else:
            self.skipped += 1

    def summary(self) -> str:
        """``fetched <n> file(s), <GB> in <s> (<MB/s>); <n> already complete``."""
        seconds: float = time.perf_counter() - self.started_s
        return (
            f"fetched {self.fetched} file(s), {self.fetched_bytes / 1e9:.2f} GB in {seconds:.0f} s "
            f"({self.fetched_bytes / 1e6 / max(seconds, 1e-9):.1f} MB/s); {self.skipped} already complete"
        )


def attempts_of(url: str, attempts: int, *, backoff: Sequence[float] = RETRY_BACKOFF_S, cancel: threading.Event | None = None) -> Iterator[int]:
    """Yield attempt numbers ``1..attempts``, waiting ``backoff`` (the last wait repeats) before each retry.

    ``url`` is only for the waiting line it prints, to stderr so a caller's stdout stays machine-readable;
    pass a label in its place to keep a signed URL out of logs. A set ``cancel`` ends the waiting with ``TransferCancelled``.
    """
    for attempt in range(1, attempts + 1):
        if attempt > 1:
            delay_s: float = backoff[min(attempt - 2, len(backoff) - 1)]
            print(f"  waiting {delay_s:g} s before attempt {attempt}/{attempts} at {url}", file=sys.stderr)
            if cancel is None:
                time.sleep(delay_s)
            elif cancel.wait(delay_s):
                raise TransferCancelled(url)
        yield attempt


def http_fetch(url: str, *, dest: Path, timeout_s: float = 60.0, attempts: int = ATTEMPTS, label: str | None = None) -> Path:
    """Fetch one URL to one path over plain HTTP, resuming and retrying a partial file.

    Written for archives that are big and servers that are flaky (LaMAria's
    multi-GB VRS files behind an Apache index whose TLS handshakes stall for
    hours), so the transport is built to be re-run:

    * A ``dest`` that already holds the server's full ``Content-Length`` is
      returned untouched — no body is transferred.
    * A shorter ``dest`` is resumed with a ``Range`` header and appended to. A
      server that ignores the range (answering 200 instead of 206) restarts the
      file rather than corrupting it by appending a second copy of the head.
    * Nothing is ever deleted: a stalled transfer **leaves the bytes on disk**,
      so the next attempt — this call's own, or the next run's — resumes.

    ``dest`` is returned so a caller can chain the fetch into a read; its parent
    directories are created, and ``timeout_s`` bounds each request so a stalled
    read raises instead of hanging forever. ``label`` replaces the URL in every
    message, and then failures report only their type and HTTP status: a signed
    URL (HOT3D's CDN links) is a secret, and ``requests`` errors quote the URL.

    Raises:
        StaleLocalFile: ``dest`` is longer than the remote file, which no retry
            can fix — delete it and refetch.
        RuntimeError: Every attempt failed; the partial file is kept.
    """
    stream_to(url, dest, timeout_s=timeout_s, attempts=attempts, label=label, algorithm=None, size_bytes=0)
    return dest


def stream_to(
    url: str,
    dest: Path,
    *,
    timeout_s: float,
    attempts: int,
    label: str | None,
    algorithm: DigestAlgorithm | None,
    size_bytes: int,
    head: bool = True,
    session: requests.Session | None = None,
    backoff: Sequence[float] = RETRY_BACKOFF_S,
    cancel: threading.Event | None = None,
) -> str | None:
    """The one single-stream transfer (``http_fetch`` and ``iter_verified_many`` for a server that ignores
    ``Range``): one GET streamed to ``dest`` in ``CHUNK_BYTES`` blocks, resuming the bytes ``dest`` holds, hashing under
    ``algorithm`` every byte that ends in ``dest`` as it is written.

    The digest costs no second read of ``dest`` (on a network share, a read-back doubles each download's traffic):
    only a prefix left by an earlier run or a torn write is read back, once. ``size_bytes`` is the expected size, for
    git's blob header; with ``head=False`` it is also the remote size, and no ``HEAD`` is sent. ``session`` keeps the
    connection alive across calls; ``backoff`` are the retry waits; a set ``cancel`` stops the transfer
    (``TransferCancelled``). Returns the hex digest of ``dest``, or ``None`` without ``algorithm``.
    """
    hasher: Hasher | None = None
    hashed: int = 0  # bytes of ``dest``, from its start, that ``hasher`` has consumed
    shown: str = url if label is None else label
    last_failure: str = ""
    client: requests.Session | ModuleType = requests if session is None else session
    for attempt in attempts_of(shown, attempts, backoff=backoff, cancel=cancel):
        try:
            total: int | None = size_bytes
            if head:
                response_head: requests.Response = client.head(url, headers=IDENTITY, timeout=timeout_s, allow_redirects=True)
                response_head.raise_for_status()
                announced: str | None = response_head.headers.get("Content-Length")
                total = None if announced is None else int(announced)

            dest.parent.mkdir(parents=True, exist_ok=True)
            have: int = dest.stat().st_size if dest.is_file() else 0
            if total is not None:
                if have == total:
                    if algorithm is None:
                        return None
                    hasher = hasher if hasher is not None else new_hasher(algorithm, size_bytes)
                    feed(hasher, dest, hashed, have)
                    return hasher.hexdigest()
                if have > total:
                    raise StaleLocalFile(f"{dest} holds {have} bytes but {shown} is only {total}; delete it and refetch")

            headers: dict[str, str] = {**IDENTITY, "Range": f"bytes={have}-"} if have else IDENTITY
            with client.get(url, headers=headers, stream=True, timeout=timeout_s) as response:
                response.raise_for_status()
                # A 200 to a Range request means the server sent the whole file again.
                resuming: bool = have > 0 and response.status_code == 206
                length: str | None = response.headers.get("Content-Length")
                received: int = 0
                if algorithm is not None:
                    if resuming:  # catch up on the prefix this call did not write (an earlier run's, or a torn write)
                        hasher = hasher if hasher is not None else new_hasher(algorithm, size_bytes)
                        feed(hasher, dest, hashed, have)
                    else:
                        hasher = new_hasher(algorithm, size_bytes)
                    hashed = have if resuming else 0
                with dest.open("ab" if resuming else "wb") as sink:
                    for block in response.iter_content(chunk_size=CHUNK_BYTES):
                        if cancel is not None and cancel.is_set():
                            raise TransferCancelled(shown)
                        sink.write(block)
                        received += len(block)
                        if hasher is not None:
                            hasher.update(block)
                            hashed += len(block)

            written: int = dest.stat().st_size
            if not head and length is not None and received == int(length):
                return None if hasher is None else hasher.hexdigest()  # a whole answer: the caller checks it against the size it expects
            if total is not None and written != total:
                raise ValueError(f"{dest} holds {written} of {total} bytes after fetching {shown}; resuming from there")
            return None if hasher is None else hasher.hexdigest()  # the resumed prefix and every written block are in it
        except StaleLocalFile:
            raise
        except (requests.RequestException, ValueError) as failure:
            if label is not None and isinstance(failure, requests.RequestException):
                status: str = "" if failure.response is None else f" (HTTP {failure.response.status_code})"
                last_failure = f"{type(failure).__name__}{status}"
            else:
                last_failure = f"{type(failure).__name__}: {failure}"
            landed: int = dest.stat().st_size if dest.is_file() else 0
            print(f"  warning: attempt {attempt}/{attempts} stalled at {landed / 1e9:.2f} GB ({last_failure}); resuming")
    raise RuntimeError(f"{attempts} attempts at {shown} all stalled, last: {last_failure}")


def http_text(url: str, *, session: requests.Session | None = None, timeout_s: float = 30.0, attempts: int = ATTEMPTS) -> str:
    """GET a small text document, retrying the way ``http_fetch`` does; a shared ``session`` keeps connections alive.

    Warnings go to stderr, so a caller's stdout stays machine-readable.

    Raises:
        RuntimeError: Every attempt failed. A server that answers 4xx/5xx is worth failing on rather than
            treating as an empty document.
    """
    last_failure: str = ""
    for attempt in attempts_of(url, attempts):
        try:
            response: requests.Response = (session or requests).get(url, timeout=timeout_s)
            response.raise_for_status()
            return response.text
        except requests.RequestException as failure:
            last_failure = f"{type(failure).__name__}: {failure}"
            print(f"  warning: attempt {attempt}/{attempts} at {url} failed ({last_failure})", file=sys.stderr)
    raise RuntimeError(f"{attempts} attempts at {url} all failed, last: {last_failure}")


def http_index(url: str, *, timeout_s: float = 30.0, attempts: int = ATTEMPTS) -> list[IndexEntry]:
    """Read one Apache fancy-index page with ``http_text``; entries come back in page order.

    ``url`` needs its trailing slash, and ``timeout_s`` is per request — a page is a few kilobytes.
    """
    return parse_apache_index(http_text(url, timeout_s=timeout_s, attempts=attempts))


def parse_apache_index(html: str) -> list[IndexEntry]:
    """List an Apache fancy-index page as ``IndexEntry`` rows, in listing order.

    Rows without a file (the ``Parent Directory`` link, the ``?C=N;O=D`` sort
    headers, subdirectories) and rows whose size cell is Apache's ``-`` are
    dropped, so every entry names something fetchable, in the page's own order.
    """
    listed: list[IndexEntry] = []
    for row in APACHE_ROW_RE.finditer(html):
        href: str = row["href"]
        size: str = row["size"]
        if size == "-" or href.startswith(("?", "/")) or href.endswith("/"):
            continue
        multiple: int = SIZE_SUFFIX_BYTES.get(size[-1], 1)
        digits: str = size[:-1] if size[-1] in SIZE_SUFFIX_BYTES else size
        listed.append(IndexEntry(name=row["name"], display_bytes=int(float(digits) * multiple)))
    return listed
