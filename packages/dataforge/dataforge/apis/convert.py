"""``dataforge-convert``: write the layer rrds of the selected sequences (every one by default)."""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path
from threading import local

from simplecv.run_record import RunStart, start_run

from dataforge import forkserver, paths, tiers
from dataforge.conversion import convert_in_worker, convert_one, converter_version, prefetch_one, start_worker
from dataforge.datasets.base import RUN_ENVIRONMENT, DataforgeDataset, DataforgeDatasetConfig
from dataforge.datasets.registry import AnnotatedDatasetUnion
from dataforge.datasets.robocap import RobocapConfig
from dataforge.identity import SequenceIdentity
from dataforge.timing import ConvertRecord, SequenceTimer, append_record


@dataclass
class Config:
    """Convert discovered sequences into their base (and derived) layer recordings."""

    dataset: AnnotatedDatasetUnion = field(default_factory=RobocapConfig)
    """Dataset to convert; the raw-tree location and the selection (``<dataset> --sequences a b``) live on the dataset config."""
    tier: str = "full"
    """smoke, bench, small, full, or a final-output budget ``<N>gb`` (``dataforge.tiers``): the segments to convert, the same ones
    ``dataforge-download --tier`` fetched."""
    confirm_over_1tb: bool = False
    """Start a budget selection whose estimated final output passes 1 TB (``--tier full`` is checked at download)."""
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
    (``DataforgeDataset.raw_files``; datasets whose raw data stays name none). ``dataforge-tier --keep-raw`` is the same rule."""

    def __post_init__(self) -> None:
        if self.jobs < 1 or self.processes < 1 or (self.max_sequences is not None and self.max_sequences < 1):
            raise ValueError("jobs, processes and max_sequences must be positive")
        if self.jobs > 1 and self.processes > 1:
            raise ValueError("jobs (threads) and processes are exclusive")


class RawCleanup:
    """Deletes each converted sequence's raw files, a file shared by several selected sequences after the last of them."""

    def __init__(self, dataset: DataforgeDataset, selected: list[tuple[SequenceIdentity, object]], *, keep: bool) -> None:
        self.files: dict[str, tuple[Path, ...]] = (
            {} if keep else {identity.recording_id: tuple(dict.fromkeys(dataset.raw_files(identity, source))) for identity, source in selected}
        )
        self.users: Counter[Path] = Counter(path for files in self.files.values() for path in files)
        self.root: Path | None = dataset.raw_root if self.users else None
        for path in self.users:  # refused before anything converts
            if self.root is None or not path.resolve().is_relative_to(self.root.resolve()):
                raise ValueError(f"raw file {path} is outside the raw root {self.root}")
        self.deleted: int = 0
        self.unlinked: set[Path] = set()

    def converted(self, record: ConvertRecord) -> list[Path]:
        """Unlink a sequence's raw files once it converted cleanly; a failed one keeps its own and every shared one. A folder
        whose every entry the sequence read goes whole, in one call.

        Empty parent directories are deferred until :meth:`prune` (or a caller's end-of-run ``paths.remove_raw`` sweep)
        so concurrent downloads never collide with a pruned parent directory. Returns the paths (files, or whole folders) unlinked by this call.
        """
        if record.error is not None:
            return []
        return self.remove(record.recording_id)

    def remove(self, recording_id: str) -> list[Path]:
        if self.root is None:
            return []
        finished: list[Path] = []
        for path in self.files[recording_id]:
            self.users[path] -= 1
            if self.users[path] == 0:
                finished.append(path)
        by_directory: dict[Path, set[Path]] = {}
        for path in finished:
            by_directory.setdefault(path.parent, set()).add(path)
        unlinked: list[Path] = []
        for directory, members in by_directory.items():
            # A folder convert read whole (ARKitScenes' thousands of depth PNGs) goes in one call: per-file unlinks
            # over NFS took 22-120 s a capture (2026-12-13).
            if len(members) > 1 and directory.is_dir() and set(directory.iterdir()) == members:
                unlinked.append(paths.remove_raw_tree(directory, root=self.root))
                self.deleted += len(members)
                self.unlinked.add(directory)
                continue
            for path in sorted(members):
                paths.check_confined(path, root=self.root)
                path.unlink(missing_ok=True)
                self.deleted += 1
                self.unlinked.add(path)
                unlinked.append(path)
        return unlinked

    def prune(self) -> None:
        """Prune empty parent directories left behind by :meth:`converted` without re-unlinking files."""
        if self.root is None:
            return
        for path in sorted(self.unlinked):
            paths.prune_raw_parents(path, root=self.root)
        self.unlinked.clear()


def main(config: Config) -> None:
    """Convert every selected sequence serially, surviving individual failures.

    One bad sequence must not throw away a batch that is hours in (a lesson from
    robocap's malformed ``s10``), so failures are reported and the run continues;
    the process still exits non-zero so a caller can tell a partial run apart
    from a clean one.
    """
    # full needs no listing here: the >1 TB check runs where a corpus run starts (dataforge-download, -ingest, -tier)
    tiers.require_tier_root(config.tier, paths.output_root())
    dataset_config: DataforgeDatasetConfig = config.dataset if config.tier == "full" else tiers.narrow(config.dataset, config.tier, confirm=config.confirm_over_1tb)
    dataset: DataforgeDataset = dataset_config.setup()
    run_start: RunStart = start_run(config, source=Path(__file__), environment=RUN_ENVIRONMENT)
    dataset.run = run_start
    selected: list[tuple[SequenceIdentity, object]] = dataset.selected()[: config.max_sequences]
    # A dataset with a source layer registers its raw file as that layer: it must stay.
    cleanup: RawCleanup = RawCleanup(dataset, selected, keep=config.keep_raw or dataset.gpu_reads_raw or dataset.source_layer is not None)
    if dataset.gpu_reads_raw and not config.keep_raw:
        print(f"keeping the raw: the GPU step ({dataset.gpu_step}) reads it; dataforge-tier deletes it after that step")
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
            # One BLAS/OpenMP thread per worker, unless the caller chose (``forkserver.THREAD_VARIABLES``). A spawned worker
            # imports numpy while it unpickles its task, so the variables must be in the environment it starts with.
            for variable in forkserver.THREAD_VARIABLES:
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
        cleanup.prune()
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
    cleanup.prune()
    print(f"deleted {cleanup.deleted} raw file(s) of the converted sequences" + (" (--keep-raw)" if config.keep_raw else ""))
    if failed:
        raise SystemExit(f"{len(failed)} of {len(selected)} sequence(s) failed: {', '.join(failed)}")
