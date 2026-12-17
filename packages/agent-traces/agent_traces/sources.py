"""Resolved recording inputs shared by discovery, hashing, and parsing."""

import hashlib
import io
import os
import shutil
import sqlite3
import tempfile
import warnings
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TypeVar

import orjson
import zstandard
from serde import SerdeError

from agent_traces.events import Session

MISSING_INPUT: str = "missing"
"""Fingerprint marker shared by extra-input collection and incremental checks."""


DecodedRecord = TypeVar("DecodedRecord")


def open_transcript(path: Path) -> io.BufferedReader:
    """Open a transcript for line reads; Codex compresses older rollouts as `.jsonl.zst`."""
    stream: io.BufferedReader = path.open("rb")
    if path.suffix != ".zst":
        return stream
    try:
        return io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(stream, read_across_frames=True))
    except zstandard.ZstdError as error:
        stream.close()
        raise ValueError(f"{path}: invalid zstd stream ({error})") from None


def transcript_size(path: Path) -> int:
    """Decompressed byte count of a transcript, using stat for plain files."""
    if path.suffix != ".zst":
        return path.stat().st_size
    size: int = 0
    try:
        with open_transcript(path) as stream:
            while block := stream.read(1024 * 1024):
                size += len(block)
    except zstandard.ZstdError as error:
        raise ValueError(f"{path}: invalid zstd stream ({error})") from None
    return size


@contextmanager
def sqlite_snapshot(path: Path) -> Iterator[sqlite3.Connection]:
    """Query a private copy of a database and its WAL files, so a live writer never sees our locks."""
    with tempfile.TemporaryDirectory(prefix="agent-traces-") as directory:
        copy: Path = Path(directory) / path.name
        shutil.copyfile(path, copy)
        for suffix in ("-wal", "-shm"):
            source: Path = path.with_name(path.name + suffix)
            if source.is_file():
                shutil.copyfile(source, copy.with_name(copy.name + suffix))
        try:
            connection: sqlite3.Connection = sqlite3.connect(copy)
            connection.execute("PRAGMA query_only = ON")
        except sqlite3.Error as error:
            raise ValueError(f"{path}: cannot open SQLite snapshot ({error})") from None
        try:
            yield connection
        finally:
            connection.close()


def recover_suffix(line: bytes, index: int, decode: Callable[[dict[str, object], int], DecodedRecord], validate: Callable[[DecodedRecord], object] | None) -> DecodedRecord | None:  # noqa: UP047 - Runtime TypeVar annotations.
    """Find a complete trailing JSON object that passes its provider schema."""
    offset: int = line.find(b'{"', 1)
    while offset >= 0:
        try:
            suffix: object = orjson.loads(line[offset:])
            if isinstance(suffix, dict):
                candidate: DecodedRecord = decode(suffix, index)
                if validate is not None:
                    validate(candidate)
                return candidate
        except (orjson.JSONDecodeError, SerdeError, ValueError):
            pass  # A candidate suffix is not a complete provider record.
        offset = line.find(b'{"', offset + 2)
    return None


def iter_jsonl(path: Path, decode: Callable[[dict[str, object], int], DecodedRecord], *, skipped: Counter[str] | None, validate_recovered: Callable[[DecodedRecord], object] | None = None) -> Iterator[DecodedRecord]:  # noqa: UP047 - Runtime TypeVar annotations.
    """Yield decoded records; skipped=None makes provider detection silent and uncounted."""
    def warn(index: int, reason: str) -> None:
        """Keep damage counts and file-and-line diagnostics together."""
        if skipped is None:
            return
        skipped[reason] += 1
        warnings.warn(f"{path}:{index + 1}: {reason}", stacklevel=3)

    try:
        with open_transcript(path) as stream:
            for index, original in enumerate(stream):
                line: bytes = original.lstrip(b"\0")
                if line != original:
                    warn(index, "nul-padded-line")
                try:
                    raw: object = orjson.loads(line)
                except orjson.JSONDecodeError:
                    recovered: DecodedRecord | None = recover_suffix(line, index, decode, validate_recovered)
                    warn(index, "damaged-line")
                    if recovered is not None:
                        warn(index, "merged-line")
                        yield recovered
                    continue
                if not isinstance(raw, dict):
                    raise ValueError(f"{path}:{index + 1}: expected a JSON object")
                try:
                    yield decode(raw, index)
                except (SerdeError, ValueError) as error:
                    raise ValueError(f"{path}:{index + 1}: invalid record structure ({type(error).__name__})") from None
    except zstandard.ZstdError as error:
        raise ValueError(f"{path}: invalid zstd stream ({error})") from None


FOLDED_SUBAGENT: str = "folded-subagent"
"""A child included in its owner's recording."""
PARENT_SKIPPED: str = "parent-skipped"
"""A child excluded by its owner's eligibility policy."""
PARENT_FAILED: str = "parent-failed"
"""A child whose owner could not be converted."""


@dataclass(frozen=True, slots=True)
class SessionSource:
    """One recording's identity, dependencies, and provider parser."""

    session_id: str
    """Canonical recording and manifest identity."""
    main: Path
    """Resolved main transcript."""
    inputs: tuple[Path, ...]
    """Resolved files, in fingerprint order, with the main transcript first."""
    parse: Callable[[], Session]
    """Parse the inventoried files without discovering them again."""
    project: str = ""
    """Provider working directory or encoded project directory for filtering."""
    folded: tuple[Path, ...] = ()
    """Children counted as folded only after their owner produces a recording."""
    digest: str = ""
    """Content hash for sources that share one database file; empty means hash the input files."""

    def __post_init__(self) -> None:
        """Require a safe single-component session identifier so output paths cannot escape."""
        if not self.session_id or self.session_id in {".", ".."} or "/" in self.session_id or "\\" in self.session_id or "\0" in self.session_id:
            raise ValueError(f"invalid session_id: {self.session_id!r}")


@dataclass(frozen=True, slots=True)
class Discovery:
    """Sessions and path-addressed exclusions from one home."""

    sessions: list[SessionSource] = field(default_factory=list)
    """Recording owners."""
    skipped: dict[Path, str] = field(default_factory=dict)
    """Excluded paths and their policy reasons."""
    failed: dict[Path, str] = field(default_factory=dict)
    """Paths whose inventory could not be read."""


def fingerprint(inputs: tuple[Path, ...]) -> str:
    """Hash framed relative paths, sizes, and bytes from one source inventory."""
    digest = hashlib.sha256()
    for source in inputs:
        digest.update(os.path.relpath(source, inputs[0].parent).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(source.stat().st_size).encode("ascii"))
        digest.update(b"\0")
        with source.open("rb") as stream:
            hashlib.file_digest(stream, lambda: digest)
    return digest.hexdigest()


def source_fingerprint(source: SessionSource) -> str:
    """Hash one session's own content, even when its inputs are shared with other sessions."""
    return source.digest or fingerprint(source.inputs)


def input_digest(path: Path) -> str:
    """Hash a known extra input before parsing, including an absent-file marker."""
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except FileNotFoundError:
        return MISSING_INPUT


def fingerprint_with_extras(transcript_hash: str, extras: dict[str, str]) -> str:
    """Combine the pre-parse transcript hash with hashes of consumed extra inputs."""
    if not extras:
        return transcript_hash
    return hashlib.sha256(transcript_hash.encode() + orjson.dumps(sorted(extras.items()))).hexdigest()


def parse_fingerprinted(source: SessionSource, transcript_hash: str) -> Session:
    """Parse the inventoried bytes and add hashes of extra inputs actually consumed."""
    session: Session = source.parse()
    return replace(session, source_sha256=fingerprint_with_extras(transcript_hash, session.extra_inputs))
