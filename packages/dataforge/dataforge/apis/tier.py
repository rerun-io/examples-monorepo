"""``dataforge-tier``: download, convert and register one size tier of a dataset (``dataforge.tiers``) into a catalog.

Download and convert overlap, for every dataset: the tier's listed rows are packed into batches of about ``--batch-gb`` raw
bytes; one thread downloads batch after batch (the dataset's own ``download()``, narrowed to the batch), each segment of a
landed batch converts at once in a pool of ``--processes`` worker processes, and the batch's raw files go as soon as its
segments are converted. At most ``--ahead`` batches wait downloaded and unconverted, so the raw scratch stays near
``(ahead + 1) x batch-gb`` whatever the tier's size (a small tier of MSD or TartanAir is TBs of raw for 100 GB of layers).
Then register, preview, and register the preview and blueprints, as before.

A dataset whose download cannot fetch a selection (local corpora, sources fetched inside convert) downloads or verifies
its corpus for each batch, as ``dataforge-download`` runs it; a re-run skips what is on disk. The raw and layer roots come from ``DATAFORGE_RAW_ROOT`` and
``DATAFORGE_OUTPUT_ROOT``, as for every verb; point the output root at the tier's own folder (``dataforge-<tier>/<name>``)
and ``--catalog-url`` at a catalog of its own for a smoke run.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field, fields, replace
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

from simplecv.run_record import RunStart, start_run

from dataforge import forkserver, paths, tiers
from dataforge.apis import preview, register
from dataforge.apis.convert import RawCleanup
from dataforge.conversion import convert_one, converter_version
from dataforge.datasets.base import RUN_ENVIRONMENT, DataforgeDataset, DataforgeDatasetConfig, RemoteSequence
from dataforge.datasets.registry import AnnotatedDatasetUnion
from dataforge.datasets.robocap import RobocapConfig
from dataforge.identity import SequenceIdentity
from dataforge.timing import ConvertRecord, append_record

# Beartype runs only under pytest (pytest-beartype imports it); its violations must escape broad handlers then.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()


@dataclass
class Config:
    """Run the dataset's verbs on one tier, download and convert overlapped, and print each step's wall time."""

    catalog_url: str
    """gRPC URL of the catalog the tier is registered into; deliberately no default, so a smoke run never lands on a shared one."""
    dataset: AnnotatedDatasetUnion = field(default_factory=RobocapConfig)
    """Dataset to run; the tier selects its segments, so it takes no ``--sequences``."""
    tier: str = "smoke"
    """smoke, small, full, or a final-output budget ``<N>gb``."""
    confirm_over_1tb: bool = False
    """Start a selection whose estimated final output passes 1 TB."""
    keep_raw: bool = False
    """Keep the tier's raw files after convert (re-converting while iterating on a converter skips the download)."""
    processes: int = 4
    """Segments converted at once, each in its own worker process (one BLAS thread each)."""
    batch_gb: float = 8.0
    """Raw bytes per download batch (at least one listed row); rows sharing an archive stay in one batch when they share a group."""
    ahead: int = 2
    """Batches downloaded ahead of convert; the raw scratch holds at most ``ahead + 1`` batches."""

    def __post_init__(self) -> None:
        if self.processes < 1 or self.ahead < 0 or self.batch_gb <= 0:
            raise ValueError("processes must be positive, ahead non-negative and batch_gb positive")


def batches(rows: list[RemoteSequence], batch_bytes: float) -> list[list[RemoteSequence]]:
    """``rows`` in (group, key) order, packed greedily into batches of about ``batch_bytes`` raw (at least one row each).

    The tier's selection is already fixed, so the order is free. A source whose rows name no files of their own packs several
    rows into one archive (EuRoC's room archive holds a room's rows); its groups are then kept whole, so an archive is fetched
    and deleted by one batch, never deleted under the next batch's download.
    """
    whole_groups: bool = not any(row.files for row in rows)
    packed: list[list[RemoteSequence]] = []
    size: int = 0
    group: str | None = None
    for row in sorted(rows, key=lambda row: (row.group, row.key)):
        split: bool = not (whole_groups and row.group == group)
        if not packed or (split and size + row.size_bytes > batch_bytes):
            packed.append([])
            size = 0
        packed[-1].append(row)
        size += row.size_bytes
        group = row.group
    return packed


def defer_shared(cleanup: RawCleanup, rows: list[RemoteSequence]) -> set[Path]:
    """Narrow ``cleanup`` to the raw files under ``rows``' own files (``RemoteSequence.files``: only that row uses them) and
    return the others, shared with rows of other batches (HO-Cap's ``poses.zip``), for deletion after the last batch.

    Rows that name no files keep every raw file: ``batches`` kept their groups whole.
    """
    own: tuple[str, ...] = tuple(name for row in rows for name in row.files)
    if not own or cleanup.root is None:
        return set()
    root: Path = cleanup.root

    def mine(path: Path) -> bool:
        relative: str = path.relative_to(root).as_posix()
        return any(relative == name or relative.startswith(f"{name}/") for name in own)

    shared: set[Path] = {path for files in cleanup.files.values() for path in files if not mine(path)}
    cleanup.files = {recording: {path for path in files if mine(path)} for recording, files in cleanup.files.items()}
    cleanup.users = Counter(path for files in cleanup.files.values() for path in files)
    return shared


@dataclass
class Overlap:
    """Totals of one overlapped download + convert, for the summary line."""

    download_s: float = 0.0
    """Seconds the download thread spent inside ``download()`` (its busy time, not its wall span)."""
    raw_bytes: int = 0
    """Listed raw bytes of the batches downloaded."""
    failed: list[str] = field(default_factory=list)
    """Batches and segments that failed, by key."""


BATCH_DATASET: list[tuple[DataforgeDatasetConfig, DataforgeDataset]] = []
"""A worker's dataset for the batch it converts, with the batch config it was set up from: set up once per batch, not per segment."""


def convert_in_batch(narrowed: DataforgeDatasetConfig, run_start: RunStart, identity: SequenceIdentity, source: object, version: str) -> ConvertRecord:
    """``convert_one`` in a worker, on a dataset narrowed to the segment's batch. A dataset set up with the whole tier checks
    every selected segment's raw files, and an earlier batch's are deleted (Assembly101: 'missing or incomplete sequences')."""
    if not BATCH_DATASET or BATCH_DATASET[0][0] != narrowed:
        dataset: DataforgeDataset = narrowed.setup()
        dataset.run = run_start
        BATCH_DATASET[:] = [(narrowed, dataset)]
    return convert_one(BATCH_DATASET[0][1], identity, source, force=False, version=version)


def convert_overlapped(selected: DataforgeDatasetConfig, rows: list[RemoteSequence], config: Config, run_start: RunStart) -> Overlap:
    """Download the tier batch by batch on this thread while a process pool converts each landed batch; return the totals.

    One failed batch download or segment fails alone: it is printed and recorded, the rest go on. Raw files are deleted on this
    thread between downloads, never during one: deleting a file prunes the directories it leaves empty, and a download writing into
    one of them failed (MSD's ``MOO_others/``, FileNotFoundError).
    """
    dataset: DataforgeDataset = selected.setup()
    plan: list[list[str]] = [[row.key for row in batch] for batch in batches(rows, config.batch_gb * 1e9)] if rows else [list(selected.sequences or ())]
    overlap: Overlap = Overlap()
    in_flight: threading.Semaphore = threading.Semaphore(config.ahead + 1)
    version: str = converter_version()
    root: Path = paths.output_root()
    lock: threading.Lock = threading.Lock()
    for variable in forkserver.THREAD_VARIABLES:  # one BLAS/OpenMP thread per worker unless the caller chose
        os.environ.setdefault(variable, "1")
    pending: list[Future[ConvertRecord]] = []
    shared: set[Path] = set()
    converted_raw: queue.SimpleQueue[tuple[RawCleanup, ConvertRecord]] = queue.SimpleQueue()

    def delete_converted_raw() -> None:
        while True:
            try:
                cleanup, record = converted_raw.get_nowait()
            except queue.Empty:
                return
            cleanup.converted(record)

    with ProcessPoolExecutor(config.processes, mp_context=get_context("spawn")) as pool:
        row_by_key: dict[str, RemoteSequence] = {row.key: row for row in rows}
        for keys in plan:
            while not in_flight.acquire(timeout=1.0):
                delete_converted_raw()
            delete_converted_raw()
            narrowed: DataforgeDatasetConfig = selected.with_sequences(tuple(keys)) if keys else selected
            # A download that cannot fetch a selection fetches or verifies its whole corpus, or what its own fields name (with_sequences
            # narrows TartanAir's trajectories), as dataforge-download runs it.
            batch: DataforgeDataset = (narrowed if dataset.download_selects else replace(narrowed, sequences=None)).setup()
            started: float = perf_counter()
            try:
                batch.download()
                pairs: list[tuple[SequenceIdentity, object]] = narrowed.setup().selected()
            except BeartypeException:
                raise
            except Exception as error:
                print(f"FAILED download of batch {keys[:3]}{'...' if len(keys) > 3 else ''}: {type(error).__name__}: {error}")
                overlap.failed.extend(keys)
                in_flight.release()
                continue
            finally:
                overlap.download_s += perf_counter() - started
            batch_rows: list[RemoteSequence] = [row_by_key[key] for key in keys if key in row_by_key]
            overlap.raw_bytes += sum(row.size_bytes for row in batch_rows)
            print(f"downloaded batch of {len(keys)} row(s), {len(pairs)} segment(s) in {perf_counter() - started:.1f} s")
            cleanup: RawCleanup = RawCleanup(narrowed.setup(), pairs, keep=config.keep_raw)
            shared |= defer_shared(cleanup, batch_rows)
            left: list[int] = [len(pairs)]
            done: list[ConvertRecord] = []

            def converted(future: Future[ConvertRecord], cleanup: RawCleanup = cleanup, left: list[int] = left, done: list[ConvertRecord] = done) -> None:
                with lock:
                    try:  # a crashed worker fails its segment here; main() raises it once the pool is drained
                        record: ConvertRecord | None = None if future.exception() is not None else future.result()
                        if record is not None:
                            append_record(root / "timing/convert.jsonl", record)
                            done.append(record)
                            if record.error is not None:
                                print(f"FAILED {record.recording_id}: {record.error}")
                                overlap.failed.append(record.recording_id)
                    finally:
                        left[0] -= 1
                        if left[0] == 0:  # the batch's raw goes once all its segments are converted: a dataset narrowed to the
                            for finished in done:  # batch checks every one of them (Assembly101)
                                converted_raw.put((cleanup, finished))
                            in_flight.release()

            if not pairs:
                in_flight.release()
            for identity, source in pairs:
                future: Future[ConvertRecord] = pool.submit(convert_in_batch, narrowed, run_start, identity, source, version)
                future.add_done_callback(converted)
                pending.append(future)
        for future in pending:
            future.exception()  # wait; a worker crash surfaces as the future's exception
    delete_converted_raw()
    for future in pending:
        if (error := future.exception()) is not None:
            raise error
    for path in sorted(shared):  # raw files several batches used, once every batch is converted
        paths.remove_raw(path, root=dataset.raw_root)
    return overlap


def main(config: Config) -> None:
    """download + convert overlapped → (``dataforge-soma-x`` for a dataset with GPU layers) → register → preview → register the
    preview and publish the blueprints, stopping at the first failed step."""
    selected, rows = tiers.pick(config.dataset, config.tier, confirm=config.confirm_over_1tb)
    dataset: DataforgeDataset = selected.setup()
    # SHOW3D, EgoExo4D and the DAS-Ego datasets delete their raw files by their own keep_raw, not convert's.
    if config.keep_raw and any(f.name == "keep_raw" for f in fields(selected)):
        selected = replace(selected, keep_raw=True)  # pyrefly: ignore[unexpected-keyword]
    run_start: RunStart = start_run(config, source=Path(__file__), environment=RUN_ENVIRONMENT)

    def ingest() -> None:
        overlap: Overlap = convert_overlapped(selected, rows, config, run_start)
        rate: str = f", {overlap.raw_bytes / 1e6 / overlap.download_s:.0f} MB/s listed raw" if overlap.raw_bytes and overlap.download_s else ""
        print(f"{config.tier} {selected.name} download busy {overlap.download_s:.1f} s{rate}")
        if overlap.failed:
            raise SystemExit(f"{len(overlap.failed)} failed: {', '.join(overlap.failed)}")

    steps: list[tuple[str, Callable[[], object]]] = [("download + convert", ingest)]
    if dataset.gpu_layers:  # the GPU step lives in its own (CUDA) environment
        command: list[str] = ["pixi", "run", "--frozen", "-e", "dataforge-soma-x", "dataforge-soma-x", "--dataset", selected.name, "--sequences", *(selected.sequences or ())]
        steps.append(("dataforge-soma-x", lambda: subprocess.run(command, check=True)))
    # The card is published once, after the preview layer is registered: a viewer keeps the card it first loads.
    layers = register.Config(dataset=config.dataset, tier=config.tier, catalog_url=config.catalog_url, blueprints=False)
    steps += [
        ("register", lambda: register.main(layers)),
        ("preview", lambda: preview.main(preview.Config(dataset=config.dataset, tier=config.tier, catalog_url=config.catalog_url))),
        ("register preview and blueprints", lambda: register.main(replace(layers, blueprints=True))),
    ]
    for name, run in steps:
        started: float = perf_counter()
        run()
        print(f"{config.tier} {selected.name} {name}: {perf_counter() - started:.1f} s")

