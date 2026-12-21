"""Per-sequence wall times and append-only benchmark records.

Stages may overlap (base writing includes transcode); never sum them for totals.
Each dataset owns an explicit SequenceTimer; the CLI replaces it per sequence.
Converters report stages and the base frame-clock capture span on that timer.
"""

import fcntl
import json
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import TypeVar

from serde import SerdeError, serde
from serde.json import from_json, to_json


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class ConvertRecord:
    """One sequence conversion, including a no-op conversion."""

    dataset: str
    """Source dataset name."""
    recording_id: str
    """Stable sequence identity."""
    converter_version: str
    """Conversion schema version and source commit when available."""
    started_at: str
    """ISO UTC start."""
    stage_s: dict[str, float]
    """Seconds per named stage."""
    total_s: float
    """Elapsed conversion seconds."""
    capture_s: float | None
    """Base video_time span; null when absent."""
    layer_bytes: dict[str, int]
    """Bytes in each file written by this invocation."""
    host: str
    """Host name."""
    skipped: bool
    """No layer files changed in a successful conversion."""
    error: str | None = None
    """Failure description, or null after success."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class RegisterRecord:
    """One catalog registration run."""

    dataset: str
    """Catalog dataset name (``dataforge.<tier>.<name>`` unless ``--catalog-name`` overrides it)."""
    started_at: str
    """ISO UTC start."""
    layer_s: dict[str, float]
    """Registration seconds per layer, including wait."""
    blueprint_s: float
    """Seconds publishing and retiring blueprints."""
    segment_count: int
    """Number of selected base recordings."""
    total_s: float
    """Elapsed run seconds."""
    host: str
    """Host name."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class IngestRecord:
    """One episode's way through ``dataforge-ingest``: each stage's start and end on the command's clock."""

    dataset: str
    """Source dataset name."""
    recording_id: str
    """Stable sequence identity."""
    raw_bytes: int
    """Bytes of the raw episode (zero when nothing was downloaded: every layer already existed)."""
    spans_s: dict[str, tuple[float, float]]
    """``(start, end)`` of each stage the episode went through, seconds since the command started: ``download``, ``convert``
    (submit to result, the pool's queue included), ``fit`` (fit and hand_mesh write), ``publish`` (first copy to the NAS to the
    last) and ``register`` (its batch)."""
    host: str
    """Host name."""
    error: str | None = None
    """Failure description, or null after success."""
    failed_stage: str | None = None
    """The stage that failed, or null."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class IngestRunRecord:
    """One ``dataforge-ingest`` run."""

    dataset: str
    """Catalog dataset name."""
    started_at: str
    """ISO UTC start of the command's work (after the imports)."""
    wall_s: float
    """Command's work, start to the last blueprint registered."""
    head_s: dict[str, float]
    """Start-up steps, seconds since the start: when the manifest was parsed, the convert workers ready, the fitters built,
    the catalog connected."""
    stage_spans_s: dict[str, tuple[float, float]]
    """Each stage's first start and last end over every episode (``IngestRecord.spans_s``), plus ``blueprints`` (their first
    publication, after the first batch) and ``blueprints_check`` (the end's check, and publication again when needed)."""
    episodes: int
    """Episodes selected."""
    failed: list[str]
    """Recording ids that failed, any stage."""
    staging_peak_bytes: int
    """Most bytes the RAM staging budget held at once."""
    config: str
    """The command's config as tyro shows it."""
    host: str
    """Host name."""
    worker_restarts: int = 0
    """Convert and fit workers replaced after they died (each failed only the episode it ran)."""


class SequenceTimer:
    """Accumulate repeated named stages using a monotonic clock."""

    def __init__(self) -> None:
        self.started_at: str = datetime.now(UTC).isoformat()
        self.start: float = perf_counter()
        self.stage_s: dict[str, float] = {}
        self.capture_s: float | None = None
        """Capture length the converter reports: base video_time span in seconds; None when not reported."""

    @property
    def total_s(self) -> float:
        """Elapsed wall seconds."""
        return perf_counter() - self.start

    def add(self, name: str, seconds: float) -> None:
        """Accumulate seconds onto a named stage."""
        self.stage_s[name] = self.stage_s.get(name, 0.0) + seconds

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Measure a stage even when it raises."""
        start: float = perf_counter()
        try:
            yield
        finally:
            self.add(name, perf_counter() - start)


def append_record(path: Path, record: ConvertRecord | RegisterRecord | IngestRecord | IngestRunRecord) -> None:
    """Append a complete JSON line under a process lock, creating directories."""
    append_records(path, [record])


def append_records(path: Path, records: Sequence[ConvertRecord | RegisterRecord | IngestRecord | IngestRunRecord]) -> None:
    """Append complete JSON lines, in order, under one process lock (one open and lock on the NAS for the lot)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        os.fchmod(output.fileno(), 0o644)  # NFS readers and the catalog host need world-readable files
        fcntl.flock(output, fcntl.LOCK_EX)  # held until close() has flushed the lines
        output.write("".join(to_json(record) + "\n" for record in records))


RecordT = TypeVar("RecordT", ConvertRecord, RegisterRecord, IngestRecord, IngestRunRecord)


def load_records(path: Path, cls: type[RecordT]) -> list[RecordT]:  # noqa: UP047 — pyserde/beartype use the runtime TypeVar.
    """Read typed records; report the file and line of a malformed record."""
    records: list[RecordT] = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        try:
            records.append(from_json(cls, line))
        except (SerdeError, json.JSONDecodeError) as error:
            raise ValueError(f"{path}:{number}: {error}") from error
    return records
