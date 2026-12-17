"""Resolved recording inputs shared by discovery, hashing, and parsing."""

import hashlib
import io
import os
import shutil
import sqlite3
import tempfile
import warnings
import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Generic, Protocol, Self, TypeAlias, TypeVar, runtime_checkable

import orjson
import zstandard
from serde import SerdeError, serde
from serde import field as serde_field

from agent_traces.events import Scalar, Session, SessionLink

MISSING_INPUT: str = "missing"
"""Fingerprint marker shared by extra-input collection and incremental checks."""


DecodedRecord = TypeVar("DecodedRecord")
NodeId = TypeVar("NodeId")
_UNSET: Any = object()


def passthrough_field(*, default: Any = _UNSET, default_factory: Any = _UNSET) -> Any:
    """Keep a third-party pyserde field uninterpreted at the decoding boundary."""
    kwargs: dict[str, Any] = {"serializer": lambda value: value, "deserializer": lambda value: value}
    if default is not _UNSET:
        kwargs["default"] = default
    if default_factory is not _UNSET:
        kwargs["default_factory"] = default_factory
    return serde_field(**kwargs)


@dataclass(frozen=True, slots=True)
class AgentForest(Generic[NodeId]):  # noqa: UP046 - Runtime TypeVar annotations for beartype.
    """Cycle-safe parent-to-child forest traversal shared by multi-agent providers."""

    trees: dict[NodeId, tuple[NodeId, ...]]
    """Root-keyed BFS descendant tuples (root first)."""
    cycles: tuple[NodeId, ...]
    """Nodes unreachable from any root because their parent links form a cycle."""


def fold_agent_tree(  # noqa: UP047 - Runtime TypeVar annotations.
    nodes: Iterable[NodeId],
    parent_of: Callable[[NodeId], NodeId | None],
) -> AgentForest[NodeId]:
    """Group nodes into root-owned BFS trees while detecting unreachable parent cycles."""
    ordered: list[NodeId] = list(nodes)
    known: set[NodeId] = set(ordered)
    children: dict[NodeId, list[NodeId]] = {}
    roots: list[NodeId] = []
    for node in ordered:
        parent: NodeId | None = parent_of(node)
        if parent is not None and parent in known:
            children.setdefault(parent, []).append(node)
        else:
            roots.append(node)
    trees: dict[NodeId, tuple[NodeId, ...]] = {}
    covered: set[NodeId] = set()
    for root in roots:
        tree: list[NodeId] = [root]
        seen: set[NodeId] = {root}
        for current in tree:
            for child in children.get(current, []):
                if child not in seen:
                    seen.add(child)
                    tree.append(child)
        trees[root] = tuple(tree)
        covered.update(seen)
    cycles: tuple[NodeId, ...] = tuple(node for node in ordered if node not in covered)
    return AgentForest(trees, cycles)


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


def read_first_line(path: Path) -> bytes:
    """Read and strip leading NULs from a transcript's first line, wrapping zstd errors."""
    try:
        with open_transcript(path) as stream:
            return stream.readline().lstrip(b"\0")
    except zstandard.ZstdError as error:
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


SnapshotStamp: TypeAlias = tuple[tuple[int, int], tuple[int, int, bytes] | None]


def _snapshot_stamp(path: Path) -> SnapshotStamp:
    """Read DB stat and WAL header (checkpoint sequence and salts) to detect torn copies."""
    db_stat: os.stat_result = path.stat()
    wal: Path = path.with_name(path.name + "-wal")
    try:
        wal_stat: os.stat_result = wal.stat()
        with wal.open("rb") as stream:
            wal_header: bytes = stream.read(32)
    except FileNotFoundError:
        return ((db_stat.st_size, db_stat.st_mtime_ns), None)
    return ((db_stat.st_size, db_stat.st_mtime_ns), (wal_stat.st_size, wal_stat.st_mtime_ns, wal_header))


class SqliteSnapshot:
    """Lock-free private copy of a SQLite database and its WAL/SHM files with torn-copy retry."""

    __slots__ = ("connection", "_finalizer", "__weakref__")

    def __init__(self, path: Path, *, max_attempts: int = 5) -> None:
        tmpdir: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory(prefix="agent-traces-")
        try:
            copy: Path = Path(tmpdir.name) / path.name
            for _ in range(max_attempts):
                for suffix in ("", "-wal", "-shm"):
                    copy.with_name(copy.name + suffix).unlink(missing_ok=True)
                before: SnapshotStamp = _snapshot_stamp(path)
                shutil.copyfile(path, copy)
                try:
                    for suffix in ("-wal", "-shm"):
                        source: Path = path.with_name(path.name + suffix)
                        if source.is_file():
                            shutil.copyfile(source, copy.with_name(copy.name + suffix))
                except FileNotFoundError:
                    continue  # WAL/SHM vanished during a checkpoint; retry with fresh stamps.
                if _snapshot_stamp(path) == before:
                    break
            else:
                raise ValueError(f"{path}: database changed during snapshot after {max_attempts} attempts")
            try:
                connection: sqlite3.Connection = sqlite3.connect(copy)
                connection.execute("PRAGMA query_only = ON")
            except sqlite3.Error as error:
                raise ValueError(f"{path}: cannot open SQLite snapshot ({error})") from None
        except Exception:
            tmpdir.cleanup()
            raise

        def cleanup(conn: sqlite3.Connection = connection, folder: tempfile.TemporaryDirectory[str] = tmpdir) -> None:
            conn.close()
            folder.cleanup()

        self.connection: sqlite3.Connection = connection
        self._finalizer: weakref.finalize = weakref.finalize(self, cleanup)

    def close(self) -> None:
        """Close the SQLite connection and delete the temporary snapshot directory."""
        if self._finalizer.alive:
            self._finalizer()

    def __enter__(self) -> sqlite3.Connection:
        return self.connection

    def __exit__(self, *_exc: object) -> None:
        self.close()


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


@serde
@dataclass(frozen=True, slots=True)
class FirstRecord:
    """Minimal JSONL discriminator for single-file provider detection."""

    type: str = ""
    """First record tag."""
    id: str = ""
    """Legacy Codex identity."""
    timestamp: str | None = None
    """Legacy Codex timestamp."""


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
    fingerprint: Callable[[], str]
    """Lazy content digest covering every input and metadata field consumed by parse()."""
    updated_at: float
    """Session modification timestamp (Unix seconds) for `--since` filtering."""
    project: str = ""
    """Provider working directory or encoded project directory for filtering."""
    folded_count: int = 0
    """Number of folded child sessions owned by this recording."""

    def __post_init__(self) -> None:
        """Require a safe single-component session identifier so output paths cannot escape."""
        if not self.session_id or self.session_id in {".", ".."} or "/" in self.session_id or "\\" in self.session_id or "\0" in self.session_id:
            raise ValueError(f"invalid session_id: {self.session_id!r}")


@dataclass(slots=True)
class Discovery:
    """Sessions and path-addressed exclusions from one home."""

    sessions: list[SessionSource] = field(default_factory=list)
    """Recording owners."""
    skipped: dict[Path, str] = field(default_factory=dict)
    """Excluded paths and their policy reasons."""
    failed: dict[Path, str] = field(default_factory=dict)
    """Paths whose inventory could not be read."""
    _on_close: Callable[[], None] | None = field(default=None, repr=False, compare=False)
    """Optional cleanup callback (e.g. closing a shared DB snapshot)."""

    def close(self) -> None:
        """Release any resources owned by this discovery snapshot."""
        if self._on_close is not None:
            self._on_close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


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


@runtime_checkable
class SessionLinkSource(Protocol):
    """Optional resolver that attaches external cross-session lineage."""

    def lookup(self, agent: str, session_id: str) -> SessionLink | None: ...


def apply_session_link(session: Session, link: SessionLink | None) -> Session:
    """Attach optional cross-session orchestrator properties without altering unlinked recordings."""
    if link is None:
        return session
    extra: dict[str, Scalar | None] = {
        "orchestrator": link.orchestrator,
        "orchestrator_agent_id": link.orchestrator_agent_id,
    }
    if link.parent_session_id:
        extra["parent_session_id"] = link.parent_session_id
    if link.parent_orchestrator_agent_id:
        extra["parent_orchestrator_agent_id"] = link.parent_orchestrator_agent_id
    if link.parent_orchestrator_host:
        extra["parent_orchestrator_host"] = link.parent_orchestrator_host
    return replace(session, properties={**session.properties, **extra})
