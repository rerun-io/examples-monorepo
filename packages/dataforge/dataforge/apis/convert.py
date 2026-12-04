"""``dataforge-convert``: write the layer rrds of the selected sequences (every one by default)."""

from __future__ import annotations

import os
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path
from socket import gethostname
from threading import local

from simplecv.run_record import RunStart, start_run

from dataforge import paths
from dataforge.datasets.base import RUN_ENVIRONMENT, DataforgeDataset, DataforgeDatasetConfig
from dataforge.datasets.registry import AnnotatedDatasetUnion
from dataforge.datasets.robocap import RobocapConfig
from dataforge.identity import SequenceIdentity
from dataforge.timing import ConvertRecord, SequenceTimer, append_record
from dataforge.writing import CONVERT_SCHEMA_VERSION

# Beartype runs only under pytest (pytest-beartype imports it); its violations must escape broad handlers then.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()


@dataclass
class Config:
    """Convert discovered sequences into their base (and derived) layer recordings."""

    dataset: AnnotatedDatasetUnion = field(default_factory=RobocapConfig)
    """Dataset to convert; the raw-tree location and the selection (``<dataset> --sequences a b``) live on the dataset config."""
    force: bool = False
    """Rewrite recordings that already exist instead of skipping them."""
    jobs: int = 1
    """Sequences converted at once (no prefetch when above 1). Encoder sessions are shared through ``DATAFORGE_NVENC_SLOTS``, so
    jobs only overlap the CPU, decode and write stages of different sequences."""
    processes: int = 1
    """Sequences converted at once in spawned worker processes, one sequence each at a time. For converters whose work holds
    the GIL, where threaded ``jobs`` stall (GSI RoboCap-10k: 8 threads gave 1.55x); exclusive with ``jobs``."""
    max_sequences: int | None = None
    """Convert only the first N sequences of the dataset's selection (timing runs)."""
    keep_raw: bool = False
    """Keep the raw files a converted sequence leaves behind; by default each one goes once no other selected sequence needs it
    (``DataforgeDataset.raw_files``; datasets whose raw data stays name none). SHOW3D, Ego-Exo4D, Gen-HumanWholeBody and
    Gen-HumanEgo still fetch and delete inside their own convert; their ``<dataset> --keep-raw`` keeps those files."""

    def __post_init__(self) -> None:
        if self.jobs < 1 or self.processes < 1 or (self.max_sequences is not None and self.max_sequences < 1):
            raise ValueError("jobs, processes and max_sequences must be positive")
        if self.jobs > 1 and self.processes > 1:
            raise ValueError("jobs (threads) and processes are exclusive")


def converter_version() -> str:
    """Identify the conversion schema and the checkout containing this source."""
    try:
        commit: str = subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "--short=12", "HEAD"],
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
    dataset.timer = SequenceTimer()
    timer: SequenceTimer = dataset.timer
    targets: dict[str, Path] = dataset.targets(identity)
    before: dict[str, tuple[int, int]] = file_stamps(targets)
    failure: str | None = None
    try:
        if prefetched is not None:
            try:
                with timer.stage("prefetch_wait"):
                    prefetched.result()
            finally:
                if prefetch_timer is not None:
                    timer.add("prefetch", prefetch_timer.stage_s["prefetch"])
        target: Path = dataset.convert(identity, source, force=force)
        elapsed: float = timer.total_s
        if not target.is_file():
            raise RuntimeError(f"convert produced no recording for {identity.sequence_key}")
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
"""The dataset of a ``--processes`` worker, set up once by ``start_worker``."""


def start_worker(dataset_config: DataforgeDatasetConfig, run_start: RunStart) -> None:
    """Set up a worker process's own dataset; its layers carry the run identity the command took before dispatching."""
    dataset: DataforgeDataset = dataset_config.setup()
    dataset.run = run_start
    WORKER_DATASET.append(dataset)


def convert_in_worker(identity: SequenceIdentity, source: object, force: bool, version: str) -> ConvertRecord:
    """``convert_one`` in a worker process, on the dataset ``start_worker`` set up."""
    return convert_one(WORKER_DATASET[0], identity, source, force=force, version=version)


class RawCleanup:
    """Deletes each converted sequence's raw files, a file shared by several selected sequences after the last of them."""

    def __init__(self, dataset: DataforgeDataset, selected: list[tuple[SequenceIdentity, object]], *, keep: bool) -> None:
        self.files: dict[str, set[Path]] = {} if keep else {identity.recording_id: set(dataset.raw_files(identity, source)) for identity, source in selected}
        self.users: Counter[Path] = Counter(path for files in self.files.values() for path in files)
        self.root: Path | None = dataset.raw_root if self.users else None
        for path in self.users:  # refused before anything converts
            if self.root is None or not path.resolve().is_relative_to(self.root.resolve()):
                raise ValueError(f"raw file {path} is outside the raw root {self.root}")
        self.keep: bool = keep
        self.deleted: int = 0

    def converted(self, record: ConvertRecord) -> None:
        """Release a sequence's raw files once it converted cleanly; a failed one keeps its own and every shared one."""
        if record.error is not None or self.keep or self.root is None:
            return
        for path in self.files[record.recording_id]:
            self.users[path] -= 1
            if self.users[path] == 0:
                paths.remove_raw(path, root=self.root)
                self.deleted += 1


def main(config: Config) -> None:
    """Convert every selected sequence serially, surviving individual failures.

    One bad sequence must not throw away a batch that is hours in (a lesson from
    robocap's malformed ``s10``), so failures are reported and the run continues;
    the process still exits non-zero so a caller can tell a partial run apart
    from a clean one.
    """
    dataset_config: DataforgeDatasetConfig = config.dataset
    dataset: DataforgeDataset = dataset_config.setup()
    run_start: RunStart = start_run(config, source=Path(__file__), environment=RUN_ENVIRONMENT)
    dataset.run = run_start
    selected: list[tuple[SequenceIdentity, object]] = dataset.selected()[: config.max_sequences]
    cleanup: RawCleanup = RawCleanup(dataset, selected, keep=config.keep_raw)
    print(f"converting {len(selected)} sequence(s), {max(config.jobs, config.processes)} at once")
    failed: list[str] = []
    source_version: str = converter_version()
    root: Path = paths.output_root()
    if config.jobs > 1 or config.processes > 1:
        workers = local()  # convert_one keeps its timer on the dataset: one dataset per worker thread

        def convert_in_thread(identity: SequenceIdentity, source: object, force: bool, version: str) -> ConvertRecord:
            if not hasattr(workers, "dataset"):
                workers.dataset = dataset_config.setup()
                workers.dataset.run = run_start
            return convert_one(workers.dataset, identity, source, force=force, version=version)

        if config.processes > 1:
            # One BLAS/OpenMP thread per worker, unless the caller chose: each worker otherwise starts a pool the size of the
            # machine for small matmuls (GSI projections: 8 workers took 21x longer at a load of 42). A spawned worker
            # imports numpy while it unpickles its task, so the variables must be in the environment it starts with.
            for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ.setdefault(variable, "1")
            pool: Executor = ProcessPoolExecutor(
                config.processes, mp_context=get_context("spawn"), initializer=start_worker, initargs=(dataset_config, run_start)
            )
            task: Callable[[SequenceIdentity, object, bool, str], ConvertRecord] = convert_in_worker
        else:
            pool, task = ThreadPoolExecutor(max_workers=config.jobs), convert_in_thread
        with pool:
            futures: dict[Future[ConvertRecord], SequenceIdentity] = {
                pool.submit(task, identity, source, config.force, source_version): identity for identity, source in selected
            }
            for future in as_completed(futures):
                record: ConvertRecord = future.result()
                append_record(root / "timing/convert.jsonl", record)
                cleanup.converted(record)
                if record.error is not None:
                    print(f"FAILED {futures[future].sequence_key}: {record.error}")
                    failed.append(futures[future].sequence_key)
        print(f"deleted {cleanup.deleted} raw file(s) of the converted sequences" + (" (--keep-raw)" if config.keep_raw else ""))
        if failed:
            raise SystemExit(f"{len(failed)} of {len(selected)} sequence(s) failed: {', '.join(failed)}")
        return
    with ThreadPoolExecutor(max_workers=1) as executor:
        prefetched: Future[None] | None = None
        prefetch_timer: SequenceTimer | None = None
        for index, (identity, source) in enumerate(selected):
            upcoming_timer: SequenceTimer = SequenceTimer()
            upcoming: Future[None] | None = (
                executor.submit(
                    prefetch_one, dataset, *selected[index + 1], current_source=source, force=config.force, timer=upcoming_timer,
                ) if index + 1 < len(selected) else None
            )
            record: ConvertRecord = convert_one(
                dataset, identity, source, force=config.force, version=source_version, prefetched=prefetched, prefetch_timer=prefetch_timer,
            )
            prefetched = upcoming
            prefetch_timer = upcoming_timer
            append_record(root / "timing/convert.jsonl", record)
            cleanup.converted(record)
            if record.error is not None:
                print(f"FAILED {identity.sequence_key}: {record.error}")
                failed.append(identity.sequence_key)
    print(f"deleted {cleanup.deleted} raw file(s) of the converted sequences" + (" (--keep-raw)" if config.keep_raw else ""))
    if failed:
        raise SystemExit(f"{len(failed)} of {len(selected)} sequence(s) failed: {', '.join(failed)}")
