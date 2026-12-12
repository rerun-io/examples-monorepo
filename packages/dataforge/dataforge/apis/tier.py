"""``dataforge-tier``: download, convert and register one size tier of a dataset (``dataforge.tiers``) into a catalog.

Download and convert overlap, for every dataset. A dataset that declares its remote files (``remote_files``) streams: one hedged
pool fetches every selected row's files, the smallest row first, then the largest first (``stream_order``); a raw budget derived from the largest row, the worker count and the free disk holds new rows back
(``raw_budget``); each row converts as soon as all its files land, and its raw goes once its segments are converted. Any other
dataset batches: the tier's listed rows are packed into batches of about ``--batch-gb`` raw bytes; one thread downloads batch after batch (the dataset's own ``download()``, narrowed to the batch), each segment of a
landed batch converts at once in a pool of ``--processes`` worker processes, and the batch's raw files go as soon as its
segments are converted. At most ``--ahead`` batches wait downloaded and unconverted, so the raw scratch stays near
``(ahead + 1) x batch-gb`` whatever the tier's size (a small tier of MSD or TartanAir is TBs of raw for 100 GB of layers). A
dataset whose GPU step reads the raw (``gpu_reads_raw``, FORM-HOI) is the exception: it holds the whole selection's raw until
that step has run (``hold_raw_for_gpu_step``).
Then register, preview, and register the preview and blueprints, as before.

A dataset whose download cannot fetch a selection (local corpora, sources fetched inside convert) downloads or verifies
its corpus for each batch, as ``dataforge-download`` runs it; a re-run skips what is on disk. The raw and layer roots come from ``DATAFORGE_RAW_ROOT`` and
``DATAFORGE_OUTPUT_ROOT``, as for every verb; point the output root at the tier's own folder (``dataforge-<tier>/<name>``)
and ``--catalog-url`` at a catalog of its own for a smoke run.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from urllib.parse import unquote, urlparse

import numpy as np
import pyarrow as pa
import rerun.chunk as rrc
from rerun.catalog import CatalogClient, NotFoundError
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
from dataforge.transports import FetchFailure, FetchReport, RemoteFiles, iter_verified_many

# Beartype runs only under pytest (pytest-beartype imports it); its violations must escape broad handlers then.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()

DISK_FLOOR_BYTES: int = 100_000_000_000
"""Free space the streamed raw budget leaves on the raw root's disk (Pablo's rule: keep ``/`` above 100 GB)."""


@dataclass
class Config:
    """Run the dataset's verbs on one tier, download and convert overlapped, and print each step's wall time."""

    catalog_url: str
    """gRPC URL of the catalog the tier is registered into; deliberately no default, so a smoke run never lands on a shared one."""
    dataset: AnnotatedDatasetUnion = field(default_factory=RobocapConfig)
    """Dataset to run; the tier selects its segments, so it takes no ``--sequences``."""
    tier: str = "smoke"
    """smoke, bench, small, full, or a final-output budget ``<N>gb``."""
    confirm_over_1tb: bool = False
    """Start a selection whose estimated final output passes 1 TB."""
    keep_raw: bool = False
    """Keep the tier's raw files after convert (re-converting while iterating on a converter skips the download)."""
    processes: int = 8
    """Segments converted at once, each in its own worker process (one BLAS thread each).

    Default 8 matches the 8 NVENC sessions on RTX 5090 (measured on Harmony4D small: 8 processes saturate the encoder
    at 100% / ~2,723 fps; pass ``--processes 4`` on smaller-VRAM GPUs such as 3060 or Spark).
    """
    batch_gb: float = 8.0
    """Target raw size of one download batch on the batched path (at least one listed row; rows sharing an archive stay
    in one batch when they share a group). A streamed dataset sizes its raw budget itself (``raw_budget``)."""
    ahead: int = 2
    """Batches downloaded ahead of convert on the batched path (raw scratch holds at most ``ahead + 1`` batches)."""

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
        if not packed or (split and size + tiers.listed_size(row) > batch_bytes):
            packed.append([])
            size = 0
        packed[-1].append(row)
        size += tiers.listed_size(row)
        group = row.group
    return packed


def defer_shared(cleanup: RawCleanup, own: tuple[str, ...]) -> set[Path]:
    """Narrow ``cleanup`` to the raw files under ``own`` (raw-root-relative names only the landed rows use:
    ``RemoteSequence.files``, or a streamed row's files) and return the others, shared with rows still to come (HO-Cap's
    ``poses.zip``, GSI's manifest), for deletion after the last row.

    Rows that name no files keep every raw file: ``batches`` kept their groups whole.
    """
    if not own or cleanup.root is None:
        return set()
    root: Path = cleanup.root

    def mine(path: Path) -> bool:
        relative: str = path.relative_to(root).as_posix()
        return any(relative == name or relative.startswith(f"{name}/") for name in own)

    shared: set[Path] = {path for files in cleanup.files.values() for path in files if not mine(path)}
    cleanup.files = {recording: tuple(path for path in files if mine(path)) for recording, files in cleanup.files.items()}
    cleanup.users = Counter(path for files in cleanup.files.values() for path in files)
    return shared


@dataclass
class Overlap:
    """Totals of one overlapped download + convert, for the summary line."""

    download_s: float = 0.0
    """Seconds the download thread spent inside ``download()`` (its busy time, not its wall span)."""
    raw_bytes: int = 0
    """Listed raw bytes of the batches downloaded."""
    failed: dict[str, str] = field(default_factory=dict)
    """Rows, batches and segments that failed, by key, and why."""
    converted: list[str] = field(default_factory=list)
    """Recording ids of the segments converted (or converted already by an earlier run)."""
    held_s: float = 0.0
    """Seconds the streamed pool held a row back for the raw budget."""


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


class RawBudget:
    """Thread-safe admission of streamed rows by listed bytes: a row starts when the active rows' bytes plus its own fit, or
    when nothing is active (so a row larger than the budget still runs, alone). ``held_s`` is how long some row was held back."""

    def __init__(self, budget_bytes: int) -> None:
        self.budget_bytes: int = budget_bytes
        self.held_s: float = 0.0
        self._held_since: float | None = None
        self._lock: threading.Lock = threading.Lock()
        self._active: dict[str, int] = {}

    def admit(self, key: str, size_bytes: int) -> bool:
        """Admit ``key`` of ``size_bytes`` if idle or within the budget; idempotent for active keys."""
        with self._lock:
            if key in self._active:
                return True
            if self._active and sum(self._active.values()) + size_bytes > self.budget_bytes:
                self._held_since = self._held_since or perf_counter()
                return False
            self._active[key] = size_bytes
            if self._held_since is not None:
                self.held_s += perf_counter() - self._held_since
                self._held_since = None
            return True

    def track(self, key: str, size_bytes: int) -> None:
        """Record ``key`` as active when its files were on disk already (the pool skips ``admit`` for those)."""
        with self._lock:
            self._active.setdefault(key, size_bytes)

    def release(self, key: str) -> None:
        """Release ``key`` once its segments finish or its download fails."""
        with self._lock:
            self._active.pop(key, None)


def row_segments(row_bytes: dict[str, int], segments_per_row: float) -> dict[str, int]:
    """Each row's segments, estimated: one per row for a dataset of one segment per file; otherwise the dataset's measured mean
    (``segments_per_row``) scaled by the row's size against the mean row of the selection."""
    if segments_per_row <= 1 or not row_bytes:
        return dict.fromkeys(row_bytes, 1)
    mean: float = sum(row_bytes.values()) / len(row_bytes)
    return {key: max(1, round(segments_per_row * size / mean)) for key, size in row_bytes.items()}


def stream_order(row_bytes: dict[str, int]) -> list[str]:
    """Download order: the smallest row first, so convert starts as early as possible; then the rest largest first, so the
    row with the most convert work lands early and the run ends on small rows, keeping the convert tail after the last byte short."""
    ascending: list[str] = sorted(row_bytes, key=lambda key: (row_bytes[key], key))
    return ascending[:1] + ascending[1:][::-1]


def raw_budget(row_bytes: dict[str, int], segments: dict[str, int], processes: int, free_bytes: int) -> int:
    """Raw bytes streamed rows may hold at once: three of the largest row (one converting, one landed, one downloading) plus
    two waves of segments at the selection's mean bytes per segment (so small files keep every worker fed), but no more than
    the free disk above ``DISK_FLOOR_BYTES``. ``RawBudget`` admits one row when nothing is active, even past it."""
    if not row_bytes:
        return 0
    per_segment: float = sum(row_bytes.values()) / sum(segments.values())
    wanted: float = 3 * max(row_bytes.values()) + 2 * processes * per_segment
    return max(0, round(min(wanted, free_bytes - DISK_FLOOR_BYTES)))


def convert_overlapped(selected: DataforgeDatasetConfig, rows: list[RemoteSequence], config: Config, run_start: RunStart) -> Overlap:
    """Download the tier while a process pool converts each landed archive/batch; return the totals.

    When the dataset declares its files (``remote_files``), every selected row streams through one hedged pool (``stream_order``,
    ``raw_budget``). Otherwise it downloads batch by batch via ``download()``.

    One failed batch download or segment fails alone: it is printed and recorded, the rest go on. A streamed row whose download
    fails is fetched once more after the other rows, through the same hedged pool. Both paths follow one
    raw-cleanup rule: unlink each batch's raw files as soon as all its segments finish converting, and prune empty raw
    parent directories once after all downloads and workers finish so a running download never meets a pruned directory.
    """
    dataset: DataforgeDataset = selected.setup()
    overlap: Overlap = Overlap()
    version: str = converter_version()
    root: Path = paths.output_root()
    lock: threading.Lock = threading.Lock()
    for variable in forkserver.THREAD_VARIABLES:  # one BLAS/OpenMP thread per worker unless the caller chose
        os.environ.setdefault(variable, "1")
    pending: list[Future[ConvertRecord]] = []
    shared: set[Path] = set()
    prune_after: set[Path] = set()

    def submit_landed(
        pool: ProcessPoolExecutor,
        keys: list[str],
        own: tuple[str, ...],
        narrowed: DataforgeDatasetConfig,
        pairs: list[tuple[SequenceIdentity, object]],
        on_batch_done: Callable[[], None],
    ) -> None:
        nonlocal shared
        cleanup: RawCleanup = RawCleanup(narrowed.setup(), pairs, keep=config.keep_raw or dataset.gpu_reads_raw)  # the GPU step's raw goes after it ran
        shared |= defer_shared(cleanup, own)
        left: list[int] = [len(pairs)]
        done: list[ConvertRecord] = []

        def converted(future: Future[ConvertRecord]) -> None:
            finished_batch: list[ConvertRecord] | None = None
            try:
                with lock:
                    try:  # a crashed worker fails its segment here; main() raises it once the pool is drained
                        record: ConvertRecord | None = None if future.exception() is not None else future.result()
                        if record is not None:
                            try:
                                append_record(root / "timing/convert.jsonl", record)
                            except BeartypeException:
                                raise
                            except Exception as error:
                                print(f"FAILED timing write for {record.recording_id}: {type(error).__name__}: {error}")
                                overlap.failed[record.recording_id] = f"timing write: {type(error).__name__}: {error}"
                            else:
                                done.append(record)
                                if record.error is not None:
                                    print(f"FAILED {record.recording_id}: {record.error}")
                                    overlap.failed[record.recording_id] = f"convert: {record.error}"
                                else:
                                    overlap.converted.append(record.recording_id)
                    finally:
                        left[0] -= 1
                        if left[0] == 0:  # the batch's raw goes once all its segments are converted: a dataset narrowed to the
                            finished_batch = list(done)  # batch checks every one of them (Assembly101)
            finally:
                if finished_batch is not None:
                    try:
                        removed: list[Path] = [path for finished in finished_batch for path in cleanup.converted(finished)]
                        if removed:
                            with lock:
                                prune_after.update(removed)
                    except BeartypeException:
                        raise
                    except Exception as error:
                        print(f"FAILED raw cleanup of {keys[:3]}{'...' if len(keys) > 3 else ''}: {type(error).__name__}: {error}")
                        with lock:
                            overlap.failed.update(dict.fromkeys(keys, f"raw cleanup: {type(error).__name__}: {error}"))
                    finally:
                        on_batch_done()

        if not pairs:
            on_batch_done()
        for identity, source in pairs:
            future: Future[ConvertRecord] = pool.submit(convert_in_batch, narrowed, run_start, identity, source, version)
            future.add_done_callback(converted)
            pending.append(future)

    def fail(key: str, error: Exception, what: str) -> None:
        print(f"FAILED {what} of {key}: {type(error).__name__}: {error}", flush=True)
        with lock:
            overlap.failed[key] = f"{what}: {type(error).__name__}: {error}"

    def run_streamed(pool: ProcessPoolExecutor, plan: RemoteFiles) -> None:
        if not plan.rows:
            print("stream: no row to download", flush=True)
            return
        row_bytes: dict[str, int] = {key: sum(job.expected.size_bytes for job in jobs) for key, jobs in plan.rows.items()}
        segments: dict[str, int] = row_segments(row_bytes, dataset.segments_per_row)
        order: list[str] = stream_order(row_bytes)
        dataset.raw_root.mkdir(parents=True, exist_ok=True)  # a dataset that fetches no shared file first has no raw root yet
        budget: RawBudget = RawBudget(raw_budget(row_bytes, segments, config.processes, shutil.disk_usage(dataset.raw_root).free))
        row_of: dict[Path, str] = {job.dest: key for key, jobs in plan.rows.items() for job in jobs}
        report: FetchReport = FetchReport()
        started: float = perf_counter()

        def land(key: str) -> None:
            inside: tuple[str, ...] = tuple(wanted for wanted in selected.sequences or () if wanted == key or wanted.startswith(f"{key}/"))
            narrowed: DataforgeDatasetConfig = selected.with_sequences(inside or (key,))
            try:
                unpacked: list[Path] = [] if plan.unpack is None else plan.unpack(key)
                pairs: list[tuple[SequenceIdentity, object]] = narrowed.setup().selected()
            except BeartypeException:
                raise
            except Exception as error:
                fail(key, error, "unpack or discover")
                budget.release(key)
                return
            overlap.raw_bytes += row_bytes[key]
            print(f"downloaded {key} ({len(pairs)} segment(s)) at {perf_counter() - started:.1f} s", flush=True)
            # A file outside the raw root (EPFL's --video-root) is the caller's: the run never deletes it.
            fetched: list[Path] = [*(job.dest for job in plan.rows[key]), *unpacked]
            own: tuple[str, ...] = tuple(path.relative_to(dataset.raw_root).as_posix() for path in fetched if path.is_relative_to(dataset.raw_root))
            submit_landed(pool, [key], own, narrowed, pairs, lambda: budget.release(key))

        def drop_raw(key: str, paths: list[Path]) -> None:
            """A failed row's files inside the raw root go as they land: nothing converts them."""
            for path in paths:
                if path.is_relative_to(dataset.raw_root):
                    path.unlink(missing_ok=True)

        print(f"stream order {order}, raw budget {budget.budget_bytes / 1e9:.1f} GB", flush=True)
        for key in order:
            if not plan.rows[key]:  # a row with no file of its own lands at once
                land(key)

        def fetch(keys: list[str]) -> dict[str, Exception]:
            """One pass over ``keys``; returns the rows whose download failed, each with its first error."""
            left: dict[str, int] = {key: len(plan.rows[key]) for key in keys}
            landed: dict[str, list[Path]] = {key: [] for key in keys}
            failed: dict[str, Exception] = {}

            def failed_file(failure: FetchFailure) -> None:
                key: str = row_of[failure.job.dest]
                if key not in failed:
                    failed[key] = failure.error
                    budget.release(key)
                    drop_raw(key, landed[key])

            for result in iter_verified_many(
                [job for key in keys for job in plan.rows[key]],
                workers=plan.streams,
                report=report,
                largest_first=False,
                config=plan.config,
                # A failed row's other files still pass (the pool would wait on them forever) but hold no budget.
                admit=lambda job: row_of[job.dest] in failed or budget.admit(row_of[job.dest], row_bytes[row_of[job.dest]]),
                on_failure=failed_file,
            ):
                key: str = row_of[result.job.dest]
                if key in failed:
                    drop_raw(key, [result.job.dest])
                    continue
                landed[key].append(result.job.dest)
                budget.track(key, row_bytes[key])
                left[key] -= 1
                if not left[key]:
                    land(key)
            return failed

        try:
            if failed := fetch(order):  # a failed row is fetched once more, after the other rows
                for key, error in failed.items():
                    print(f"download of {key} failed ({type(error).__name__}: {error}); trying it again after the other rows", flush=True)
                failed = fetch([key for key in order if key in failed])
            for key, error in failed.items():
                fail(key, error, "download")
        finally:
            overlap.download_s += perf_counter() - started
            overlap.held_s = budget.held_s
        print(f"stream: {report.summary()}, held back by the raw budget {budget.held_s:.1f} s", flush=True)

    def run_batched(pool: ProcessPoolExecutor) -> None:
        plan: list[list[str]] = [[row.key for row in batch] for batch in batches(rows, config.batch_gb * 1e9)] if rows else [list(selected.sequences or ())]
        in_flight: threading.Semaphore = threading.Semaphore(config.ahead + 1)
        for keys in plan:
            in_flight.acquire()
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
                print(f"FAILED download of batch {keys[:3]}{'...' if len(keys) > 3 else ''}: {type(error).__name__}: {error}", flush=True)
                overlap.failed.update(dict.fromkeys(keys, f"download: {type(error).__name__}: {error}"))
                in_flight.release()
                continue
            finally:
                overlap.download_s += perf_counter() - started
            key_set: set[str] = set(keys)
            overlap.raw_bytes += sum(tiers.listed_size(row) for row in rows if row.key in key_set)
            print(f"downloaded batch of {len(keys)} row(s), {len(pairs)} segment(s) in {perf_counter() - started:.1f} s")
            submit_landed(pool, keys, tuple(name for row in rows if row.key in set(keys) for name in row.files), narrowed, pairs, in_flight.release)

    with ProcessPoolExecutor(config.processes, mp_context=get_context("spawn")) as pool:
        if (plan := dataset.remote_files()) is not None:
            run_streamed(pool, plan)
        else:
            run_batched(pool)
        for future in pending:
            future.exception()  # wait; a worker crash surfaces as the future's exception
    for future in pending:
        if (error := future.exception()) is not None:
            raise error
    for path in sorted(shared | prune_after):  # raw files shared across batches or unlinked before download stopped
        paths.remove_raw(path, root=dataset.raw_root)
    return overlap


def _rrd_properties(chunks: list[rrc.Chunk]) -> dict[str, object]:
    if not chunks:
        return {}
    table: pa.Table = rrc.ChunkStore.from_chunks(chunks).reader(index=None, contents="/__properties/**").to_arrow_table()
    row = table.to_pylist()[0] if table.num_rows else {}
    return {k.removeprefix("property:"): v[0] for k, v in row.items() if k.startswith("property:") and v and len(v) == 1}


def _base_frame_clock(base: Path, recording_id: str, *, need_times: bool) -> tuple[int | None, np.ndarray | None, str | None]:
    if not base.is_file() or base.stat().st_size == 0:
        return None, None, "missing base layer"
    reader = rrc.RrdReader(base)
    recs = reader.recordings()
    if not recs or recs[0].recording_id != recording_id:
        return None, None, f"base recording_id {recs[0].recording_id if recs else None!r}, expected {recording_id!r}"
    props: dict[str, object] = _rrd_properties(
        list(reader.store().stream().filter(content=["/__properties/capture"]).to_chunks())
    )
    n_frames: object = props.get("capture:num_frames")
    if not isinstance(n_frames, int) or n_frames <= 0:
        return None, None, f"base missing positive capture:num_frames ({n_frames!r})"
    if not need_times:
        return n_frames, None, None
    wanted: np.ndarray = np.arange(n_frames, dtype=np.int64)
    by_ent: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for chunk in reader.store().stream().to_chunks():
        ent: str = chunk.entity_path
        if ent.startswith("/__properties") or "frame_index" not in chunk.timeline_names or "video_time" not in chunk.timeline_names:
            continue
        batch: pa.RecordBatch = chunk.to_record_batch()
        if batch.column("frame_index").null_count == 0 and batch.column("video_time").null_count == 0:
            idx: np.ndarray = batch.column("frame_index").to_numpy(zero_copy_only=False)
            times: np.ndarray = batch.column("video_time").cast(pa.duration("ns")).cast(pa.int64()).to_numpy(zero_copy_only=False)
            by_ent.setdefault(ent, []).append((idx, times))
    clock: np.ndarray | None = None
    for parts in by_ent.values():
        all_idx: np.ndarray = np.concatenate([p[0] for p in parts])
        all_times: np.ndarray = np.concatenate([p[1] for p in parts])
        order: np.ndarray = np.argsort(all_idx)
        sorted_idx: np.ndarray = all_idx[order]
        sorted_times: np.ndarray = all_times[order]
        if not np.array_equal(sorted_idx, wanted):
            continue
        if sorted_times[0] < 0 or (len(sorted_times) > 1 and not bool((np.diff(sorted_times) > 0).all())):
            return None, None, "base has invalid video_time progression"
        if clock is not None and not np.array_equal(clock, sorted_times):
            return None, None, "base entities disagree on video_time clock"
        clock = sorted_times
    if clock is None:
        return None, None, f"base missing frame clock for 0..{n_frames - 1}"
    return n_frames, clock, None


def _column_non_empty(col: pa.Array) -> bool:
    if col.null_count != 0 or len(col) == 0:
        return False
    if isinstance(col, (pa.ListArray, pa.LargeListArray)):
        offsets: np.ndarray = col.offsets.to_numpy(zero_copy_only=False)
        return bool((np.diff(offsets) > 0).all())
    if isinstance(col, pa.FixedSizeListArray):
        return col.type.list_size > 0
    return True


def gpu_layer_problem(
    target: Path,
    *,
    recording_id: str,
    expected_props: Mapping[str, str] | None = None,
    expected_components: Mapping[str, tuple[str, ...]] | None = None,
    expected_static: Mapping[str, tuple[str, ...]] | None = None,
    expected_frames: int | None = None,
    expected_times_ns: np.ndarray | None = None,
    base: Path | None = None,
) -> str | None:
    """Return a reason ``target`` is not a complete current GPU layer for ``recording_id``, or None when valid."""
    if not target.is_file() or target.stat().st_size == 0:
        return "no file"
    try:
        n_frames: int | None = expected_frames
        times_ns: np.ndarray | None = expected_times_ns
        need_times: bool = bool(expected_components) and times_ns is None
        if base is not None and (n_frames is None or need_times):
            base_frames, base_times, base_err = _base_frame_clock(base, recording_id, need_times=need_times)
            if base_err is not None:
                return base_err
            if n_frames is None:
                n_frames = base_frames
            if times_ns is None:
                times_ns = base_times
        reader = rrc.RrdReader(target)
        recs = reader.recordings()
        if not recs or recs[0].recording_id != recording_id:
            return f"wrong recording_id {recs[0].recording_id if recs else None!r}, expected {recording_id!r}"
        prop_chunks: list[rrc.Chunk] = []
        temporal_rows: dict[str, int] = {}
        comp_frames: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray]]] = {}
        static_cols: dict[str, set[str]] = {}
        for chunk in reader.store().stream().to_chunks():
            ent: str = chunk.entity_path
            if ent.startswith("/__properties"):
                prop_chunks.append(chunk)
                continue
            batch: pa.RecordBatch = chunk.to_record_batch()
            names: set[str] = set(batch.schema.names)
            if not chunk.timeline_names:
                for col_name in names:
                    if col_name != "rerun.controls.RowId" and _column_non_empty(batch.column(col_name)):
                        static_cols.setdefault(ent, set()).add(col_name)
                continue
            temporal_rows[ent] = temporal_rows.get(ent, 0) + chunk.num_rows
            if (
                expected_components
                and ent in expected_components
                and "frame_index" in names
                and "video_time" in names
                and batch.column("frame_index").null_count == 0
                and batch.column("video_time").null_count == 0
            ):
                idx: np.ndarray = batch.column("frame_index").to_numpy(zero_copy_only=False)
                times: np.ndarray = batch.column("video_time").cast(pa.duration("ns")).cast(pa.int64()).to_numpy(zero_copy_only=False)
                for comp in expected_components[ent]:
                    if comp in names and _column_non_empty(batch.column(comp)):
                        comp_frames.setdefault((ent, comp), []).append((idx, times))
        if expected_props:
            found: dict[str, object] = _rrd_properties(prop_chunks)
            if stale := [f"{k} {found.get(k)!r}, expected {v!r}" for k, v in expected_props.items() if found.get(k) != v]:
                return f"older layout: {'; '.join(stale)}"
        if not temporal_rows:
            return "no temporal data"
        if expected_static:
            for ent, req_cols in expected_static.items():
                if missing := [c for c in req_cols if c not in static_cols.get(ent, set())]:
                    return f"missing static {ent} components {missing}"
        if expected_components:
            if n_frames is None or n_frames <= 0:
                return "missing positive frame count"
            if times_ns is None or len(times_ns) != n_frames:
                return "missing expected video_time clock"
            wanted: np.ndarray = np.arange(n_frames, dtype=np.int64)
            for ent, req_cols in expected_components.items():
                for comp in req_cols:
                    parts: list[tuple[np.ndarray, np.ndarray]] | None = comp_frames.get((ent, comp))
                    if not parts:
                        return f"missing temporal component {ent}:{comp}"
                    all_idx: np.ndarray = np.concatenate([p[0] for p in parts])
                    all_times: np.ndarray = np.concatenate([p[1] for p in parts])
                    order: np.ndarray = np.argsort(all_idx)
                    sorted_idx: np.ndarray = all_idx[order]
                    sorted_times: np.ndarray = all_times[order]
                    if not np.array_equal(sorted_idx, wanted):
                        return f"incomplete frames for {ent}:{comp} ({len(sorted_idx)} rows, expected exact 0..{n_frames - 1})"
                    if not np.array_equal(sorted_times, times_ns):
                        return f"mismatched video_time for {ent}:{comp}"
        elif n_frames is not None and n_frames > 0 and all(count != n_frames for count in temporal_rows.values()):
            return f"incomplete frames ({min(temporal_rows.values())}, expected {n_frames})"
    except (OSError, RuntimeError, ValueError) as error:
        return f"unreadable rrd ({error})"
    return None


def remove_converted_raw(dataset: DataforgeDataset, converted: list[str]) -> None:
    """Delete raw files of ``converted`` segments whose ``gpu_layers`` exist, match recording/layout, and are complete."""
    selected = dataset.selected()
    wanted: set[str] = set(converted)
    removed: int = 0
    unwritten: dict[str, list[str]] = {}
    with ExitStack() as locks:
        for identity, _ in sorted(selected, key=lambda pair: pair[0].sequence_key):
            if identity.recording_id in wanted:
                locks.enter_context(dataset.raw_lock(identity.sequence_key))
        cleanup: RawCleanup = RawCleanup(dataset, selected, keep=False)
        for identity, _ in selected:
            if identity.recording_id not in wanted:
                continue
            targets: dict[str, Path] = dataset.targets(identity)
            base: Path = targets[paths.BASE_LAYER]
            problems: list[str] = []
            for layer in dataset.gpu_layers:
                if problem := gpu_layer_problem(
                    targets[layer],
                    recording_id=identity.recording_id,
                    expected_props=dataset.gpu_layer_properties.get(layer),
                    expected_components=dataset.gpu_layer_components.get(layer),
                    expected_static=dataset.gpu_layer_static.get(layer),
                    base=base,
                ):
                    problems.append(f"{layer} ({problem})")
            if problems:
                unwritten[identity.recording_id] = problems
            else:
                cleanup.remove(identity.recording_id)
                cleanup.prune()
                removed += 1
    print(f"deleted {cleanup.deleted} raw file(s) of {removed} segment(s)")
    if unwritten:
        lines: str = "\n".join(f"  {rid}: {', '.join(layers)}" for rid, layers in unwritten.items())
        raise SystemExit(
            f"the GPU step ({dataset.gpu_step}) exited 0 but left no current layer file for {len(unwritten)} segment(s); their raw stays:\n{lines}"
        )


def check_stale_catalog_gpu_layers(dataset: DataforgeDataset, converted: list[str], *, tier: str, catalog_url: str) -> None:
    """Refuse to silently SKIP-register when the catalog holds an older version of a rebuilt GPU layer."""
    if not dataset.gpu_layer_properties:
        return
    try:
        entry = CatalogClient(catalog_url).get_dataset(tiers.catalog_name(dataset.config.name, tier))
    except (LookupError, NotFoundError):
        return  # first-time tier creation: dataset does not exist in catalog yet
    table: pa.Table = entry.segment_table().select("rerun_segment_id", "rerun_layer_names", "rerun_storage_urls").to_arrow_table()
    reg_urls: dict[str, dict[str, Path]] = {
        row["rerun_segment_id"]: {
            name: Path(unquote(urlparse(url).path)).resolve()
            for name, url in zip(row["rerun_layer_names"], row["rerun_storage_urls"], strict=True)
        }
        for row in table.to_pylist()
    }
    prefix: str = f"{dataset.config.name}__"
    stale: list[str] = []
    for recording_id in converted:
        if recording_id not in reg_urls:
            continue
        identity: SequenceIdentity = SequenceIdentity(dataset.config.name, tuple(recording_id.removeprefix(prefix).split("__")))
        targets: dict[str, Path] = dataset.targets(identity)
        for layer in dataset.gpu_layer_properties:
            registered: Path | None = reg_urls[recording_id].get(layer)
            local: Path = targets[layer].resolve()
            if registered is not None and registered != local and local.is_file():
                stale.append(f"  {recording_id}/{layer}: catalog has {registered.name}, local rebuilt {local}")
    if stale:
        raise SystemExit(
            "catalog already has an older GPU layer registered (SKIP would leave it stale); run `dataforge-register --replace`:\n"
            + "\n".join(stale)
        )


def same_device(path: Path, other: Path) -> bool:
    existing: Path = path.absolute()
    while not existing.exists():
        existing = existing.parent
    return existing.stat().st_dev == other.stat().st_dev


def hold_raw_for_gpu_step(dataset: DataforgeDataset, rows: list[RemoteSequence]) -> None:
    dataset.raw_root.mkdir(parents=True, exist_ok=True)
    if not rows and dataset.config.sequences:
        wanted_keys: set[str] = set(dataset.config.sequences)
        rows = [row for row in dataset.remote_sequences() if row.key in wanted_keys]
    missing: list[RemoteSequence] = [row for row in rows if not dataset.raw_present(row)]
    listed: int = sum(r.size_bytes for r in missing if r.size_bytes is not None)
    unlisted: int = sum(r.size_bytes is None for r in missing)
    out_root: Path = paths.output_root()
    shares: bool = same_device(out_root, dataset.raw_root)
    unconverted_bytes: float = 0.0
    if shares:
        n_layers: int = max(len(dataset.layers), 1)
        for r in rows:
            if r.size_bytes is None:
                continue
            identity: SequenceIdentity = SequenceIdentity(dataset.config.name, (r.key,))
            targets: dict[str, Path] = dataset.targets(identity)
            pending_count: int = sum(1 for target in targets.values() if not target.is_file())
            unconverted_bytes += r.size_bytes * (pending_count / n_layers)
    out_bytes: int = round(unconverted_bytes * dataset.final_per_raw) if shares else 0
    peak_tar: int = max((r.size_bytes for r in missing if r.size_bytes is not None), default=0)
    needed: int = listed + out_bytes + peak_tar
    free: int = shutil.disk_usage(dataset.raw_root).free
    sizes: str = f"{listed / 1e9:.1f} GB listed to fetch" + (f", {unlisted} row(s) unsized" if unlisted else "")
    output: str = f" + {out_bytes / 1e9:.1f} GB of output on the same disk" if shares else ""
    staging: str = f" + {peak_tar / 1e9:.1f} GB transient tar" if peak_tar else ""
    print(
        f"{dataset.config.name}: the GPU step ({dataset.gpu_step}) reads the raw, so this tier holds the raw of all {len(rows)} row(s) until that "
        f"step has run, not (ahead + 1) x batch-gb; {len(rows) - len(missing)} already on disk, {len(missing)} to fetch ({sizes}){output}{staging}; "
        f"{free / 1e9:.0f} GB free under {dataset.raw_root}"
    )
    if needed > free - DISK_FLOOR_BYTES:
        raise SystemExit(
            f"{dataset.config.name}: the selection's missing raw ({listed / 1e9:.0f} GB listed{output}{staging}) does not fit {dataset.raw_root} "
            f"({free / 1e9:.0f} GB free, {DISK_FLOOR_BYTES / 1e9:.0f} GB kept free); pick a smaller tier or --keep-raw on a larger disk"
        )


def main(config: Config) -> None:
    """download + convert overlapped → (``dataforge-soma-x`` for a dataset with GPU layers) → register → preview → register the
    preview and publish the blueprints, stopping at the first failed step.

    Rows and segments that fail to download or convert do not stop the run: the steps after go on with what converted, and a
    warning at the end names each failed one. Only a run where nothing converted stops before register.
    """
    selected, rows = tiers.pick(config.dataset, config.tier, confirm=config.confirm_over_1tb)
    dataset: DataforgeDataset = selected.setup()
    run_start: RunStart = start_run(config, source=Path(__file__), environment=RUN_ENVIRONMENT)

    if dataset.gpu_layers and dataset.gpu_reads_raw:
        hold_raw_for_gpu_step(dataset, rows)
    started: float = perf_counter()
    overlap: Overlap = convert_overlapped(selected, rows, config, run_start)
    rate: str = f", {overlap.raw_bytes / 1e6 / overlap.download_s:.0f} MB/s listed raw" if overlap.raw_bytes and overlap.download_s else ""
    print(f"{config.tier} {selected.name} download busy {overlap.download_s:.1f} s{rate}, held back {overlap.held_s:.1f} s")
    print(f"{config.tier} {selected.name} download + convert: {perf_counter() - started:.1f} s")
    if not overlap.converted:
        raise SystemExit(f"nothing converted; {len(overlap.failed)} failed: {', '.join(overlap.failed)}")
    # selected (not config.dataset) holds the tier's picked sequences; narrow to overlap.converted when scoped or partial.
    done: DataforgeDatasetConfig = (
        selected if selected.sequences is None and not overlap.failed else replace(selected, sequences=tuple(overlap.converted))
    )

    steps: list[tuple[str, Callable[[], object]]] = []
    if dataset.gpu_layers:  # the GPU step lives in its own (CUDA) environment
        gpu_sequences: tuple[str, ...] | None = tuple(overlap.converted) if dataset.gpu_reads_raw else done.sequences
        command: list[str] = dataset.gpu_command(gpu_sequences)
        steps.append((dataset.gpu_step, lambda: subprocess.run(command, check=True)))
        if dataset.gpu_layer_properties:
            steps.append(("catalog GPU check", lambda: check_stale_catalog_gpu_layers(done.setup(), overlap.converted, tier=config.tier, catalog_url=config.catalog_url)))
        if dataset.gpu_reads_raw and not config.keep_raw:  # convert kept the raw for the GPU step; it goes once that step ran
            steps.append(("raw cleanup", lambda: remove_converted_raw(done.setup(), overlap.converted)))
    # The card is published once, after the preview layer is registered: a viewer keeps the card it first loads.
    layers = register.Config(dataset=done, tier=config.tier, catalog_url=config.catalog_url, blueprints=False)
    steps += [
        ("register", lambda: register.main(layers)),
        ("preview", lambda: preview.main(preview.Config(dataset=done, tier=config.tier, catalog_url=config.catalog_url))),
        ("register preview and blueprints", lambda: register.main(replace(layers, blueprints=True))),
    ]
    for name, run in steps:
        started: float = perf_counter()
        run()
        print(f"{config.tier} {selected.name} {name}: {perf_counter() - started:.1f} s")
    if overlap.failed:
        print(f"WARNING: {len(overlap.failed)} failed; the rest of {config.tier} {selected.name} is registered, previewed and has its blueprints:")
        for key, why in overlap.failed.items():
            print(f"  {key}: {why}")
        print("Rerun the same command to retry them: segments converted already are skipped (every row's raw is downloaded again).")

