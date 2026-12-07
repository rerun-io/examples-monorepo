"""One sequence's conversion and its timing record: ``dataforge-convert``'s per-sequence step and its worker processes, kept
apart from its command line so ``dataforge-ingest``'s workers run it without importing every dataset (``datasets.registry``)."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from socket import gethostname

from simplecv.run_record import RunStart

from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig
from dataforge.identity import SequenceIdentity
from dataforge.timing import ConvertRecord, SequenceTimer
from dataforge.writing import CONVERT_SCHEMA_VERSION

# Beartype runs only under pytest (pytest-beartype imports it); its violations must escape broad handlers then.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()


def converter_version() -> str:
    """Identify the conversion schema and the checkout containing this source."""
    try:
        commit: str = subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "--short=12", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return CONVERT_SCHEMA_VERSION
    return f"{CONVERT_SCHEMA_VERSION}+{commit}"


def file_stamps(targets: dict[str, Path]) -> dict[str, tuple[int, int]]:
    """``(mtime_ns, size)`` of each existing layer file; a changed stamp means this run wrote it."""
    stamps: dict[str, tuple[int, int]] = {}
    for layer, path in targets.items():
        if path.is_file():
            stat: os.stat_result = path.stat()
            stamps[layer] = (stat.st_mtime_ns, stat.st_size)
    return stamps


def prefetch_one(
    dataset: DataforgeDataset, identity: SequenceIdentity, source: object, *, current_source: object, force: bool, timer: SequenceTimer,
) -> None:
    """Measure background fetch on its own clock, including failures."""
    with timer.stage("prefetch"):
        dataset.prefetch_next(identity, source, current_source=current_source, force=force)


def convert_one(
    dataset: DataforgeDataset, identity: SequenceIdentity, source: object, *, force: bool, version: str,
    prefetched: Future[None] | None = None, prefetch_timer: SequenceTimer | None = None,
) -> ConvertRecord:
    """Convert one sequence and return its timing record, including an individual failure."""

    def work() -> None:
        if prefetched is not None:
            try:
                with dataset.timer.stage("prefetch_wait"):
                    prefetched.result()
            finally:
                if prefetch_timer is not None:
                    dataset.timer.add("prefetch", prefetch_timer.stage_s["prefetch"])
        target: Path = dataset.convert(identity, source, force=force)
        if not target.is_file():
            raise RuntimeError(f"convert produced no recording for {identity.sequence_key}")

    return timed_record(dataset, identity, dataset.targets(identity, force=force), version, work)


def timed_record(dataset: DataforgeDataset, identity: SequenceIdentity, targets: dict[str, Path], version: str, work: Callable[[], None]) -> ConvertRecord:
    """Run ``work``, one sequence's conversion, on a fresh ``dataset.timer``: its timing record, with the bytes of each file of
    ``targets`` it wrote, and its error (a beartype violation is raised)."""
    dataset.timer = SequenceTimer()
    timer: SequenceTimer = dataset.timer
    before: dict[str, tuple[int, int]] = file_stamps(targets)
    failure: str | None = None
    try:
        work()
        elapsed: float = timer.total_s
    except BeartypeException:
        raise
    except Exception as error:
        elapsed = timer.total_s
        failure = f"{type(error).__name__}: {error}"
    written: dict[str, int] = {layer: stamp[1] for layer, stamp in file_stamps(targets).items() if before.get(layer) != stamp}
    return ConvertRecord(
        dataset=dataset.config.name,
        recording_id=identity.recording_id,
        converter_version=version,
        started_at=timer.started_at,
        stage_s=timer.stage_s,
        total_s=elapsed,
        capture_s=timer.capture_s,
        layer_bytes=written,
        host=gethostname(),
        skipped=not written and failure is None,
        error=failure,
    )


WORKER_DATASET: list[DataforgeDataset] = []
"""The dataset of a worker process, set up once by ``start_worker``."""


def start_worker(dataset_config: DataforgeDatasetConfig, run_start: RunStart | None) -> None:
    """Set up a worker process's own dataset; its layers carry the run identity the command took before dispatching (None:
    each layer takes its own)."""
    dataset: DataforgeDataset = dataset_config.setup()
    dataset.run = run_start
    WORKER_DATASET.append(dataset)


def convert_in_worker(identity: SequenceIdentity, source: object, force: bool, version: str) -> ConvertRecord:
    """``convert_one`` in a worker process, on the dataset ``start_worker`` set up."""
    return convert_one(WORKER_DATASET[0], identity, source, force=force, version=version)
