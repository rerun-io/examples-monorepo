"""Chosen members of zips on the Hugging Face Hub, fetched as parallel byte ranges from the CDN.

Each zip is resolved once: a ``HEAD`` on the Hub's ``resolve`` URL answers 302 with a signed CDN URL, and every ranged
``GET`` goes there (the Hub allows about 3,000 ``resolve`` calls per 5 min per IP; the CDN has no such limit). A ``403``
means the signature expired, so the zip is resolved again. One stream gets about 17 MB/s from the CDN; 16 or more fill
a fast link, so the byte spans of every chosen member of every zip go through one pool of ``streams`` workers.

The bytes land in a sparse file per zip, at their offsets in the zip, and ``zipfile`` reads the members from there:
``transports.extract_zip_members`` writes them through ``.part`` files and checks each one's CRC-32.
"""

from __future__ import annotations

import bisect
import os
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import IO, cast
from urllib.parse import urljoin
from zipfile import ZipFile, ZipInfo

import requests

from dataforge import transports
from dataforge.transports import ATTEMPTS, STAGING_DIR, FetchReport, FileIntegrity, attempts_of, extract_zip_members, matches_file

STREAMS: int = 32
"""Parallel range GETs across every zip of one call. A trajectory's members are interleaved with other trajectories', so
most GETs are one ~1 MB member and latency, not the 17 MB/s per stream, bounds each (measured 2026-12-07)."""
SPAN_GAP_BYTES: int = 256 * 1024
"""Spans of chosen members closer than this are fetched as one, gap included: a GET costs more than 256 KB moves."""
PIECE_BYTES: int = 16 * 1024 * 1024
"""Longest single GET; a longer span is split so the pool shares it."""
DIRECTORY_READ_BYTES: int = 1024 * 1024
"""Least a read outside the fetched spans asks for; the first read, of the end record, takes this much of the zip's tail."""


@dataclass(frozen=True, slots=True)
class Span:
    """Bytes ``[start, stop)`` of one zip."""

    start: int
    """First byte."""
    stop: int
    """One past the last byte."""


def member_spans(members: Sequence[ZipInfo], every_offset: Sequence[int], directory_start: int, *, gap: int = SPAN_GAP_BYTES) -> list[Span]:
    """The byte spans that hold ``members``, merged when they touch or lie closer than ``gap``.

    A member occupies its local header, name, extra field, data and data descriptor: from its ``header_offset`` to the
    next member's, or to the central directory for the last member of the zip.

    Args:
        members: The chosen members.
        every_offset: ``header_offset`` of every member of the zip, sorted.
        directory_start: Offset of the central directory (``ZipFile.start_dir``).
        gap: Largest hole between two spans that is fetched rather than split on.
    """
    spans: list[Span] = []
    for info in sorted(members, key=lambda info: info.header_offset):
        index: int = bisect.bisect_right(every_offset, info.header_offset)
        stop: int = every_offset[index] if index < len(every_offset) else directory_start
        if spans and info.header_offset - spans[-1].stop <= gap:
            spans[-1] = Span(spans[-1].start, max(spans[-1].stop, stop))
        else:
            spans.append(Span(info.header_offset, stop))
    return spans


def split_spans(spans: Sequence[Span], piece: int = PIECE_BYTES) -> list[Span]:
    """``spans`` cut into pieces of at most ``piece`` bytes."""
    return [Span(start, min(start + piece, span.stop)) for span in spans for start in range(span.start, span.stop, piece)]


class HubZip:
    """One zip of a pinned Hub repo behind its signed CDN URL, read through a sparse local file.

    ``zipfile`` reads it like a file: a read inside the fetched spans comes from disk, any other read (the directory)
    fetches at least ``DIRECTORY_READ_BYTES`` first. ``fetch`` writes spans from many threads at once.
    """

    def __init__(self, session_of: Callable[[], requests.Session], repo_id: str, revision: str, path: str, cache: Path) -> None:
        self.session_of: Callable[[], requests.Session] = session_of
        """The calling thread's session: ``requests.Session`` is not safe to share between threads."""
        self.label: str = f"{repo_id}@{revision[:8]}/{path}"
        """Names the zip in errors and retry lines; the signed URL stays out of logs."""
        self.resolve_url: str = f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{path}"
        self.lock: threading.Lock = threading.Lock()
        self.url, self.size = self.resolve()
        cache.parent.mkdir(parents=True, exist_ok=True)
        self.cache: Path = cache
        self.fd: int = os.open(cache, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        self.have: list[Span] = []
        """Fetched spans, sorted by start, disjoint and not touching; read and extended on the reading thread only."""
        self.starts: list[int] = []
        """``start`` of each span of ``have``, for bisection."""
        self.position: int = 0

    def resolve(self) -> tuple[str, int]:
        """The CDN URL the Hub redirects to, and the zip's size."""
        for _ in attempts_of(self.label, ATTEMPTS):
            try:
                response: requests.Response = self.session_of().head(self.resolve_url, allow_redirects=False, timeout=30)
            except requests.RequestException:
                continue
            if response.is_redirect and "Location" in response.headers:
                size: str | None = response.headers.get("X-Linked-Size") or response.headers.get("Content-Length")
                if size is not None:
                    return urljoin(self.resolve_url, response.headers["Location"]), int(size)
            if response.status_code < 500 and response.status_code != 429:
                raise RuntimeError(f"{self.label}: resolve answered HTTP {response.status_code}, not a redirect to the CDN")
        raise RuntimeError(f"{self.label}: {ATTEMPTS} resolve attempts failed")

    def get(self, span: Span) -> bytes:
        """The bytes of ``span``, resolving the zip again when the CDN refuses an expired signature.

        Raises:
            RuntimeError: Every attempt failed, or the CDN answered with other bytes than asked for.
        """
        last: str = ""
        for _ in attempts_of(self.label, ATTEMPTS):
            url: str = self.url
            try:
                response: requests.Response = self.session_of().get(url, headers={"Range": f"bytes={span.start}-{span.stop - 1}"}, timeout=60)
                if response.status_code == 206 and len(response.content) == span.stop - span.start:
                    return response.content
                last = f"HTTP {response.status_code}, {len(response.content)} bytes for {span.stop - span.start}"
                if response.status_code in (401, 403):
                    with self.lock:
                        if self.url == url:
                            self.url, _ = self.resolve()
            except requests.RequestException as error:
                last = type(error).__name__
        raise RuntimeError(f"{self.label}: bytes {span.start}-{span.stop - 1}: {ATTEMPTS} attempts failed, last: {last}")

    def fetch(self, span: Span) -> None:
        """Write ``span`` into the sparse file; call ``mark`` once every span has landed."""
        os.pwrite(self.fd, self.get(span), span.start)

    def mark(self, spans: Sequence[Span]) -> None:
        """Record ``spans`` as on disk, joined with the spans they overlap or touch."""
        merged: list[Span] = []
        for span in sorted([*self.have, *spans], key=lambda span: span.start):
            if merged and span.start <= merged[-1].stop:
                merged[-1] = Span(merged[-1].start, max(merged[-1].stop, span.stop))
            else:
                merged.append(span)
        self.have = merged
        self.starts = [span.start for span in merged]

    def covered(self, start: int, stop: int) -> bool:
        """Whether the fetched spans hold ``[start, stop)``."""
        index: int = bisect.bisect_right(self.starts, start) - 1
        return index >= 0 and self.have[index].stop >= stop

    def read(self, size: int = -1) -> bytes:
        """``zipfile``'s file read: from disk, fetched first when outside the spans."""
        stop: int = self.size if size < 0 else min(self.size, self.position + size)
        if stop > self.position and not self.covered(self.position, stop):
            tail: int = max(0, self.size - DIRECTORY_READ_BYTES)  # a read near the end takes the whole tail: end record and directory
            span: Span = Span(min(self.position, tail) if stop > tail else self.position, min(self.size, max(stop, self.position + DIRECTORY_READ_BYTES)))
            self.fetch(span)
            self.mark([span])
        data: bytes = os.pread(self.fd, stop - self.position, self.position) if stop > self.position else b""
        self.position += len(data)
        return data

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        """``zipfile``'s file seek."""
        self.position = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.size}[whence] + offset
        return self.position

    def tell(self) -> int:
        """``zipfile``'s file tell."""
        return self.position

    def seekable(self) -> bool:
        """``zipfile`` reads members of a seekable file through shared handles."""
        return True

    def close(self) -> None:
        """Close and delete the sparse file."""
        os.close(self.fd)
        self.cache.unlink(missing_ok=True)


def extract_hub_members(
    repo_id: str, revision: str, zip_paths: Sequence[str], prefixes: Sequence[str], root: Path, report: FetchReport, *, streams: int = STREAMS
) -> None:
    """Write every file member under any of ``prefixes`` of each zip to ``root/<member name>``, fetching only their bytes.

    Members already on disk at their size are skipped and not fetched. The spans of the others, across every zip,
    go through one pool of ``streams`` range GETs, each worker thread on its own session; then each zip's members are
    extracted (CRC-32 checked, ``.part`` then rename). The sparse files live under ``root/.dataforge-staging`` and are
    deleted at the end.

    Raises:
        FileNotFoundError: A zip holds no file member under one of ``prefixes``.
        RuntimeError: A zip does not resolve or a range cannot be fetched.
    """
    if not zip_paths:
        return
    local: threading.local = threading.local()
    sessions: list[requests.Session] = []
    sessions_lock: threading.Lock = threading.Lock()

    def session_of() -> requests.Session:
        session: requests.Session | None = getattr(local, "session", None)
        if session is None:
            session = local.session = transports._make_session(pool_maxsize=streams)
            with sessions_lock:
                sessions.append(session)
        return session

    zips: list[HubZip] = []
    zips_lock: threading.Lock = threading.Lock()

    def open_zip(path: str) -> tuple[HubZip, ZipFile]:  # resolve and read the central directory: a HEAD and a GET or two, side by side
        hub_zip: HubZip = HubZip(session_of, repo_id, revision, path, root / STAGING_DIR / f"{path.replace('/', '_')}.ranges")
        with zips_lock:
            zips.append(hub_zip)
        return hub_zip, ZipFile(cast(IO[bytes], hub_zip))

    try:
        with ThreadPoolExecutor(len(zip_paths)) as pool:
            opened: list[tuple[HubZip, ZipFile]] = list(pool.map(open_zip, zip_paths))
        ordered: list[HubZip] = [hub_zip for hub_zip, _ in opened]
        archives: list[ZipFile] = [archive for _, archive in opened]
        chosen: list[list[ZipInfo]] = []
        plans: list[list[Span]] = []
        for path, archive in zip(zip_paths, archives, strict=True):
            members: list[ZipInfo] = [info for info in archive.infolist() if info.filename.startswith(tuple(prefixes)) and not info.is_dir()]
            for prefix in prefixes:
                if not any(info.filename.startswith(prefix) for info in members):
                    raise FileNotFoundError(f"{path} at {revision} holds no member under {prefix}")
            missing: list[ZipInfo] = [info for info in members if not matches_file(root / info.filename, FileIntegrity(info.file_size, None, None))]
            offsets: list[int] = sorted(info.header_offset for info in archive.infolist())
            chosen.append(members)
            plans.append(member_spans(missing, offsets, archive.start_dir) if missing else [])
        pieces: list[tuple[HubZip, Span]] = [(hub_zip, piece) for hub_zip, plan in zip(ordered, plans, strict=True) for piece in split_spans(plan)]
        pieces.sort(key=lambda job: job[1].stop - job[1].start, reverse=True)  # big pieces first, small ones fill the tail
        with ThreadPoolExecutor(streams) as pool:
            list(pool.map(lambda job: job[0].fetch(job[1]), pieces))
        for path, hub_zip, archive, members, plan in zip(zip_paths, ordered, archives, chosen, plans, strict=True):
            hub_zip.mark(plan)
            extract_zip_members(archive, members, root, report)
            print(f"{path}: {len(members)} members under {', '.join(prefixes)}, {sum(span.stop - span.start for span in plan) / 1e6:.1f} MB fetched")
    finally:
        for hub_zip in zips:
            hub_zip.close()
        for session in sessions:
            session.close()
