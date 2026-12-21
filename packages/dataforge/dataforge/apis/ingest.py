"""``dataforge-ingest``: GSI RoboCap-10k's whole ingest (download, convert, SOMA-X, register) as one overlapped pipeline per
episode, in one command.

The four verbs (``dataforge-download``, ``-convert``, ``-soma-x``, ``-register``) run one after the other, and each one starts
its own processes. Here each episode goes to the next stage as soon as it leaves the previous one:

1. The manifest is fetched once (``GsiRobocapDataset.load_manifest``: ranged, cached by ETag) and parsed once; each convert
   task carries its episode's row, so no worker opens the manifest. The selected episodes are queued largest first.
2. The shared hedged pool (``transports.iter_verified_many`` on ``GsiRobocapDataset.episode_jobs``: ``download_jobs`` keep-alive streams over parallel
   32 MiB ranges, hedged retries, sha256 on the way in) lands each verified episode in a RAM staging tree (``staging_root``,
   tmpfs), never on the NAS. A byte budget (``staging_budget_gb``) holds back new episodes until earlier ones leave RAM.
3. Convert workers run the dataset's own conversion (``dataforge.apis.ingest_worker``: footer-indexed reads, one open per
   episode) on each episode as it lands, writing exactly the layers this command's plan found missing on the output root to
   their paths in the staging tree; the raw episode is then deleted. Each worker is its own
   one-process pool (``forkserver.RestartingPool``): a worker that crashes fails only its episode and is replaced.
4. Publisher threads copy each staged layer file to the output root (the NAS) once: a temp file beside the target, mode 644,
   then a link that refuses an existing file (``atomic_write(exclusive=True)``), at the path ``paths.write_target`` names, so the
   version rules hold and a file another run published is never replaced.
5. Fit processes (``dataforge.apis.ingest_fit_worker``: one warm fitter per side, built while the first episodes download) run
   dataforge-soma-x's read, fit and write on each staged pose layer; the hand_mesh layer is staged and published like the rest.
6. Episodes with every layer published register in batches during the run (base before the derived layers). The blueprints
   are published once the first batch is in (the segment table then has every column a GSI segment brings); the end checks
   the final columns and publishes them again only if those changed.

Every worker process forks from one forkserver that imports the converter once (``dataforge.forkserver``, started by
``tools/apps/ingest.py`` before this module's imports); only the fit processes touch the GPU.

One bad episode fails alone: the error is printed and recorded, the other episodes go on, and the command exits non-zero.
Timing: ``timing/convert.jsonl``, ``timing/soma_x.jsonl`` and ``timing/register.jsonl`` as the verbs write them, plus
``timing/ingest.jsonl`` (each episode's stage spans on the command's clock) and ``timing/ingest_run.jsonl`` (the run).

Seams: ``EpisodeDownload`` lands the episodes in the staging tree (``HedgedDownload`` is the dataset's downloader); the convert
and fit pools and the ``Registrar`` are the other stages (the tests replace the download, the fit and the catalog).
"""

from __future__ import annotations

import queue
import shutil
import sys
import tempfile
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from itertools import count, takewhile
from multiprocessing import get_context
from pathlib import Path
from socket import gethostname
from time import perf_counter
from typing import Annotated, Literal, Protocol, runtime_checkable

import tyro
from rerun.catalog import CatalogClient, DatasetEntry, OnDuplicateSegmentLayer
from simplecv.catalog_layers import atomic_write
from simplecv.run_record import RunStart, start_run

from dataforge import forkserver, paths, registration, soma_x, tiers, transports
from dataforge.apis import ingest_worker
from dataforge.conversion import converter_version, start_worker
from dataforge.datasets.base import RUN_ENVIRONMENT, DataforgeDataset
from dataforge.datasets.gsi_robocap import GsiRobocapConfig, GsiRobocapDataset, episode_identity
from dataforge.datasets.gsi_robocap_source import DownloadedEpisode, ManifestRow
from dataforge.gsi.layers import POSE_LAYER
from dataforge.identity import SequenceIdentity
from dataforge.timing import ConvertRecord, IngestRecord, IngestRunRecord, RegisterRecord, SequenceTimer, append_record, append_records

# Beartype runs only under pytest (pytest-beartype imports it); its violations must escape broad handlers then.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()

DATASET: str = GsiRobocapConfig.command
"""The one dataset the command ingests (the only one with a per-episode download and a SOMA-X step)."""
LAYERS: tuple[str, ...] = GsiRobocapDataset.layers
"""Every layer of an episode, in registration order (base first)."""
CPU_LAYERS: tuple[str, ...] = tuple(layer for layer in LAYERS if layer not in GsiRobocapDataset.gpu_layers)
"""The layers convert writes, base first."""
STAGED_BYTES_PER_RAW_BYTE: float = 1.25
"""Staged layer bytes per raw byte, budgeted beside the raw episode: base is about the raw size (0.98), the derived layers
add about 0.08 (GSI smoke: 10.1 GB of layers from 9.52 GB of raw)."""
MESH_BYTES_PER_RAW_BYTE: float = 0.1
"""Staged hand_mesh bytes per raw byte, budgeted for an episode that only needs its fit (58 MB of hand_mesh from 1.02 GB of raw
over 10 GSI episodes, 2026-12-07)."""
PRELOAD: list[str] = ["dataforge.apis.ingest_worker"]
"""What the forkserver imports once for every worker: the converter (the fit processes import somafit themselves)."""
FIT_TASK: str = "dataforge.apis.ingest_fit_worker:fit"
"""The fit processes' task, by name (``forkserver.call``): this process never imports somafit."""


INGEST_DATASETS: tuple[str, ...] = (GsiRobocapConfig.command,)
"""The datasets dataforge-ingest takes: those with a per-episode download from a manifest (each episode's size and sha256), a
conversion of chosen layers to given paths and a SOMA-X fit. GSI RoboCap-10k only, today."""
INGEST_NEEDS: dict[str, str] = {
    "load_manifest": "a manifest of its episodes with their sizes and sha256 (load_manifest)",
    "episode_jobs": "a fetch per episode for the shared hedged pool (episode_jobs)",
    "convert_layers": "a conversion of chosen layers to given paths (convert_layers)",
}
"""What a dataset needs for dataforge-ingest, by the dataset method that provides it."""

IngestDataset = tyro.conf.OmitSubcommandPrefixes[
    Annotated[GsiRobocapConfig, tyro.conf.subcommand(GsiRobocapConfig.command, default=GsiRobocapConfig(), prefix_name=False)] | None
]
"""``Config.dataset``: one tyro subcommand per dataset of ``INGEST_DATASETS``, as every dataforge verb takes its dataset. tyro
forms subcommands from a union of two or more types, so the lone dataset is paired with ``None``, which ``main`` refuses.
Deliberately unannotated (as ``datasets.registry.DatasetUnion``)."""


@dataclass
class Config:
    """Download, convert, fit and register a dataset's episodes as one overlapped pipeline per episode:
    ``dataforge-ingest --catalog-url URL [this command's flags] gsi-robocap [--sequences ... | --episodes-file F] [its flags]``."""

    catalog_url: str
    """gRPC URL of the catalog to register into."""
    dataset: IngestDataset = None
    """The dataset and its episodes (``gsi-robocap --sequences a b`` or ``--episodes-file F``), with its download flags
    (``--download-jobs``, ``--url``, ``--manifest-cache-dir``) as ``dataforge-download`` takes them. The episodes stage in RAM:
    ``--root`` is not used."""
    tier: str = "full"
    """smoke, small or ``<N>gb`` selects the episodes by the shared tier rule (``dataforge.tiers``) and names the catalog
    ``dataforge-gsi-robocap-<tier>``; full takes the episodes named with ``--sequences`` or ``--episodes-file``."""
    confirm_over_1tb: bool = False
    """Start a selection whose estimated final output passes 1 TB."""
    catalog_name: str | None = None
    """Catalog dataset name; ``dataforge-<dataset>[-<tier>]`` by default."""
    processes: int = 12
    """Convert worker processes: an episode converts from RAM in well under a second of CPU, so 12 keep up with ~600 MB/s."""
    fit_processes: int = 2
    """SOMA-X fit processes, each with its own fitters on the GPU (~5 GB each): a segment takes ~0.1 s (read, fit, write)."""
    publish_jobs: int = 6
    """Layer files copied to the output root at once: one NFS stream writes ~300 MB/s, four to six reach ~600-700 MB/s."""
    staging_root: Path = Path("/dev/shm")
    """RAM (tmpfs) directory the raw episodes and the staged layers go in, under a fresh ``dataforge-ingest-*`` directory."""
    staging_budget_gb: float = 18.0
    """Most raw and staged bytes held in RAM at once (an episode is budgeted at its raw size plus its layers); new downloads
    wait below it. An episode larger than the budget still runs, alone."""
    register_batch: int = 1000
    """Episodes per registration batch (two catalog calls each); the last batch takes the rest. A call costs the server about
    the same at 25 files as at 100 (it reads every file's footer over NFS, slowly while the run writes, and rebuilds the segment
    table), so batches only pay at corpus scale."""
    force: bool = False
    """Write a new version of layers that exist (``paths.write_target``) instead of skipping them."""
    replace: bool = False
    """Re-register a layer the catalog already holds for a segment (``dataforge-register --replace``)."""
    blueprints: bool = True
    """Publish the blueprints (``dataforge-register --no-blueprints``: off when a ``dataforge-preview`` step follows)."""
    device: Literal["gpu", "cpu"] = "gpu"
    """Where somafit fits (``dataforge-soma-x --device``)."""

    def __post_init__(self) -> None:
        counts: tuple[int, ...] = (self.processes, self.fit_processes, self.publish_jobs, self.register_batch)
        if min(counts) < 1 or self.staging_budget_gb <= 0:
            raise ValueError("the job and process counts, register_batch and staging_budget_gb must be positive")

    def episodes(self) -> list[str]:
        """The selected episode ids, each once, in the order given.

        Raises:
            SystemExit: No dataset, or no episodes named.
        """
        if self.dataset is None:
            raise SystemExit(f"dataforge-ingest takes its dataset after its own flags: dataforge-ingest --catalog-url URL [...] {' | '.join(INGEST_DATASETS)} --sequences ...")
        named: tuple[str, ...] | None = self.dataset.episodes()
        if self.tier != "full":
            if named is not None:
                raise SystemExit(f"dataforge-ingest --tier {self.tier} selects the episodes itself: drop --sequences and --episodes-file")
            named = tiers.narrow(self.dataset, self.tier, confirm=self.confirm_over_1tb).sequences
        if not named:
            raise SystemExit(
                f"dataforge-ingest {self.dataset.command}: name the episodes with --sequences or --episodes-file, or pick a --tier; the whole release is ~128 TB"
            )
        return list(named)


def cli(args: list[str]) -> Config:
    """``Config`` from the command line. A dataforge dataset that cannot ingest per episode is refused (by tyro) and named here
    with what it lacks (``INGEST_NEEDS``); the dataset registry is imported only then (it imports every dataset)."""
    try:
        return tyro.cli(Config, args=args)
    except SystemExit as exit:
        if exit.code:
            from dataforge.datasets.registry import dataset_defaults

            for arg in args:
                if arg in dataset_defaults and arg not in INGEST_DATASETS:
                    lacks: list[str] = [what for method, what in INGEST_NEEDS.items() if not hasattr(dataset_defaults[arg]._target, method)]
                    print(f"dataforge-ingest cannot take {arg}: it lacks {'; '.join(lacks) or 'a SOMA-X fit of its hands'}. It takes {', '.join(INGEST_DATASETS)}.", file=sys.stderr)
        raise


@runtime_checkable
class EpisodeDownload(Protocol):
    """Lands the episodes of ``rows`` in ``dest_dir`` as ``<episode_id>.rrd``, each checked against its row (``HedgedDownload``:
    size and sha256; ``gsi.range_source.RangeDownload``: size and one ETag, a sparse file of the chunks the converter reads), and
    returns once each one has gone to ``landed`` or ``failed``. ``admit(row)`` is asked, never blocking, before an episode starts;
    False means not yet."""

    def __call__(
        self,
        rows: list[ManifestRow],
        dest_dir: Path,
        *,
        admit: Callable[[ManifestRow], bool],
        landed: Callable[[DownloadedEpisode], None],
        failed: Callable[[ManifestRow, Exception], None],
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class HedgedDownload:
    """The shared hedged pool on the dataset's episode fetches (``GsiRobocapDataset.episode_jobs``) from the rows the command
    parsed: ``download_jobs`` keep-alive streams, parallel 32 MiB ranges, hedged retries and in-flight sha256."""

    dataset: GsiRobocapDataset

    def __call__(
        self,
        rows: list[ManifestRow],
        dest_dir: Path,
        *,
        admit: Callable[[ManifestRow], bool],
        landed: Callable[[DownloadedEpisode], None],
        failed: Callable[[ManifestRow, Exception], None],
    ) -> None:
        row_by_dest: dict[Path, ManifestRow] = {dest_dir / f"{row.episode_id}.rrd": row for row in rows}
        results = transports.iter_verified_many(
            self.dataset.episode_jobs(rows, dest_dir),
            workers=self.dataset.config.download_jobs,
            config=transports.HEDGED,
            admit=lambda job: admit(row_by_dest[job.dest]),
            on_failure=lambda failure: failed(row_by_dest[failure.job.dest], failure.error),
        )
        with closing(results):  # closed here, on any exit
            for result in results:
                landed(DownloadedEpisode(result.job.dest, row_by_dest[result.job.dest]))


FitSubmit = Callable[[SequenceIdentity, Path, Path], "Future[ConvertRecord]"]
"""Queue one segment's fit: its identity, staged pose layer and hand_mesh target; the future holds its ``soma_x.jsonl`` record."""


@runtime_checkable
class Registrar(Protocol):
    """The catalog, called from one register thread."""

    def register(self, files_by_layer: dict[str, list[Path]]) -> None:
        """Register one batch of layer files, base first."""
        ...

    def publish_blueprints(self) -> None:
        """Publish the blueprints (and assets) for the segment table as it is now."""
        ...

    def finish(self, segments: int) -> None:
        """Make sure the published blueprints fit the segment table once every batch is registered: publish them when they were
        never published, or when its columns changed."""
        ...


class ByteBudget:
    """Bytes held in RAM staging. ``try_acquire`` takes bytes only when they fit under the limit; with nothing held they always
    fit, so an episode larger than the limit still runs, alone."""

    def __init__(self, limit: int) -> None:
        self.limit: int = limit
        self.held: int = 0
        self.peak: int = 0
        self._lock: threading.Lock = threading.Lock()

    def try_acquire(self, count: int) -> bool:
        """Hold ``count`` more bytes if they fit; never waits."""
        with self._lock:
            if self.held and self.held + count > self.limit:
                return False
            self.held += count
            self.peak = max(self.peak, self.held)
            return True

    def release(self, count: int) -> None:
        """Give back ``count`` bytes."""
        with self._lock:
            self.held -= count


def publish(staged: Path, target: Path) -> None:
    """Copy one staged layer file to its target once: a temp file beside the target, mode 644, then a link that refuses an
    existing target (``atomic_write(exclusive=True)``), so the target exists complete or not at all and a file another run
    published (and maybe registered, and a catalog server holds open) is never replaced (``paths.write_target``'s rule).

    Raises:
        FileExistsError: Another run published ``target`` first; this episode fails and a rerun registers that file.
    """
    try:
        with atomic_write(target, exclusive=True) as temp:
            shutil.copyfile(staged, temp)
    except FileExistsError:
        raise FileExistsError(f"{target} was published by another run meanwhile; it is kept, and a rerun registers it") from None


def download_files(raw: Path) -> list[Path]:
    """The episode and what a failed download of it left beside it, by their exact names: ``<name>.part`` and its
    ``<name>.part.corrupt-<n>`` copies (``transports.publish_fetched``, numbered from 0). No pattern another file could match."""
    part: Path = raw.with_name(f"{raw.name}.part")
    kept: list[Path] = list(takewhile(Path.exists, (part.with_name(f"{part.name}.corrupt-{n}") for n in count())))
    return [raw, part, *kept]


def failure(error: BaseException) -> str:
    """An exception as ``Type: message``; a beartype violation, or a ``BaseException`` that is not an ``Exception``, is raised."""
    if not isinstance(error, Exception) or (BeartypeException and isinstance(error, BeartypeException)):
        raise error
    return f"{type(error).__name__}: {error}"


def raise_again(error: BaseException) -> None:
    """Raise a worker thread's exception on the event loop's thread."""
    raise error


Span = tuple[float, float]
"""A stage's start and end, in seconds on the command's clock."""


class PipelineClosed(Exception):
    """The run is ending: the downloader stops admitting and landing episodes."""


@dataclass(eq=False)
class EpisodeState:
    """One episode on its way through the pipeline; only the event loop's thread changes it."""

    row: ManifestRow
    identity: SequenceIdentity
    targets: dict[str, Path]
    """Each layer's file on the output root (``paths.write_target``)."""
    staged: dict[str, Path]
    """Each layer's file in the staging tree."""
    unpublished: set[str]
    """Layers to write that are not on the output root yet."""
    raw: Path | None
    """The downloaded episode in RAM; None when nothing needs it (every CPU layer exists)."""
    budget: int = 0
    """Bytes of the staging budget the episode needs: its raw size plus its staged layers."""
    held: int = 0
    """Bytes of the staging budget this episode holds (``budget`` once its download was admitted)."""
    download_started: float | None = None
    inflight: int = 0
    """Tasks that still read or write this episode's staged files."""
    spans: dict[str, Span] = field(default_factory=dict)
    error: str | None = None
    failed_stage: str | None = None
    settled: bool = False
    """Published (ready to register) or failed: its staged files are gone and its budget given back."""


class Pipeline:
    """The overlapped per-episode pipeline. Worker threads and processes do the work; every state change runs on the thread
    of ``run``, from the closures the workers post to ``events``."""

    def __init__(
        self,
        config: Config,
        *,
        download: EpisodeDownload,
        convert_pool: Executor,
        fit: FitSubmit,
        registrar: Registrar,
        output_root: Path,
        staging: Path,
        clock: Callable[[], float],
        startup: dict[str, list[Future[object]]] | None = None,
    ) -> None:
        self.config: Config = config
        self.download: EpisodeDownload = download
        self.convert_pool: Executor = convert_pool
        self.fit: FitSubmit = fit
        self.registrar: Registrar = registrar
        self.output_root: Path = output_root
        self.raw_root: Path = staging / "raw"
        self.staged_root: Path = staging / "rrd"
        self.now: Callable[[], float] = clock
        """Seconds since the command started."""
        self.startup: dict[str, list[Future[object]]] = startup or {}
        """Each worker stage's start-up tasks (one no-op per worker, its first task): one that fails ends the run."""
        self.ready_s: dict[str, float] = {}
        """When each stage's workers had all started (``<stage>_ready``, seconds on the command's clock)."""
        self.events: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self.closing: threading.Event = threading.Event()
        """Set when the run ends: the downloader's callbacks raise ``PipelineClosed``, so no episode starts or lands any more."""
        self.budget: ByteBudget = ByteBudget(int(config.staging_budget_gb * 1e9))
        self.version: str = converter_version()
        self.by_id: dict[str, EpisodeState] = {}
        """Every episode, largest first."""
        self.unsettled: int = 0
        """Episodes not yet published or failed."""
        self.local: deque[EpisodeState] = deque()
        """Episodes with nothing to download that wait for the staging budget (``admit_local``)."""
        self.records: list[IngestRecord] = []
        """Every episode's ``timing/ingest.jsonl`` record, as written."""
        self.ready: list[EpisodeState] = []
        self.registering: bool = False
        self.finishing: bool = False
        self.registered_segments: int = 0
        self.blueprint_span: Span | None = None
        """The end's check of the blueprints (and publication again when needed)."""
        self.first_blueprints: Span | None = None
        """Their first publication, once the first batch registered."""
        self.blueprint_error: str | None = None
        self.publishers: ThreadPoolExecutor = ThreadPoolExecutor(config.publish_jobs, thread_name_prefix="ingest-publish")
        self.register_thread: ThreadPoolExecutor = ThreadPoolExecutor(1, thread_name_prefix="ingest-register")
        """Registers one batch at a time, publishes the blueprints after the first one, and checks them at the end."""
        self.recorder: ThreadPoolExecutor = ThreadPoolExecutor(1, thread_name_prefix="ingest-records")
        """Appends the timing records, in order, off the event loop: an append on the NAS (open, lock, write) took ~0.1 s under
        load, and 300 of them on the event loop held every episode back by seconds."""

    def post(self, event: Callable[[], None]) -> None:
        """Run ``event`` on the event loop's thread."""
        self.events.put(event)

    def guarded(self, work: Callable[[], None]) -> Callable[[], None]:
        """``work`` for a worker thread: an exception it does not handle is raised again on the event loop's thread."""

        def run() -> None:
            try:
                work()
            except BaseException as error:  # noqa: BLE001 — handed to the event loop, which raises it
                self.post(partial(raise_again, error))

        return run

    def attempt(self, work: Callable[[], object]) -> tuple[Span, str | None]:
        """Run ``work`` on a worker thread: its span, and its error (``failure`` raises what must not be recorded)."""
        started: float = self.now()
        try:
            work()
        except BaseException as caught:  # noqa: BLE001 — failure() raises what must not be recorded
            return (started, self.now()), failure(caught)
        return (started, self.now()), None

    def append(self, name: str, records: list[ConvertRecord] | list[IngestRecord]) -> None:
        """Append records to ``timing/<name>`` on the recorder thread, in order."""
        self.recorder.submit(self.guarded(partial(append_records, self.output_root / "timing" / name, records)))

    def plan(self, rows: list[ManifestRow]) -> list[EpisodeState]:
        """One state per episode, largest first: its targets on the output root and the layers still to write there."""
        states: list[EpisodeState] = []
        for row in sorted(rows, key=lambda row: row.rrd_bytes, reverse=True):
            identity: SequenceIdentity = episode_identity(row.episode_id)
            targets: dict[str, Path] = {
                layer: paths.write_target(paths.rrd_path(self.output_root, layer=layer, identity=identity), force=self.config.force) for layer in LAYERS
            }
            unpublished: set[str] = {layer for layer, target in targets.items() if not target.exists()}
            needs_raw: bool = bool(unpublished & set(CPU_LAYERS))
            states.append(
                EpisodeState(
                    row=row,
                    identity=identity,
                    targets=targets,
                    staged={layer: paths.rrd_path(self.staged_root, layer=layer, identity=identity) for layer in LAYERS},
                    unpublished=unpublished,
                    raw=self.raw_root / "episodes" / f"{row.episode_id}.rrd" if needs_raw else None,
                    budget=int(row.rrd_bytes * (1 + STAGED_BYTES_PER_RAW_BYTE if needs_raw else MESH_BYTES_PER_RAW_BYTE if paths.HAND_MESH_LAYER in unpublished else 0)),
                )
            )
        return states

    # ── worker threads ────────────────────────────────────────────────────────────────────────────────────────────────

    def admit(self, row: ManifestRow) -> bool:
        """Let an episode's download start once its bytes fit the staging budget (a download thread; never waits)."""
        if self.closing.is_set():
            raise PipelineClosed
        state: EpisodeState = self.by_id[row.episode_id]
        if not self.budget.try_acquire(state.budget):
            return False
        state.held, state.download_started = state.budget, self.now()
        return True

    def landed(self, episode: DownloadedEpisode) -> None:
        """One verified episode in RAM (the download thread)."""
        if self.closing.is_set():
            raise PipelineClosed
        state: EpisodeState = self.by_id[episode.episode_id]
        self.post(partial(self.downloaded, state, episode, (state.download_started or self.now(), self.now()), None))

    def download_failed(self, row: ManifestRow, error: Exception) -> None:
        """One episode the downloader gave up on (the download thread); failure() raises what must not be recorded."""
        if self.closing.is_set():
            raise PipelineClosed
        state: EpisodeState = self.by_id[row.episode_id]
        self.post(partial(self.downloaded, state, None, (state.download_started or self.now(), self.now()), failure(error)))

    def run_download(self, rows: list[ManifestRow]) -> None:
        """The download (its own thread): an error ends the run; ``PipelineClosed`` is the run ending."""
        try:
            self.download(rows, self.raw_root / "episodes", admit=self.admit, landed=self.landed, failed=self.download_failed)
        except PipelineClosed:
            return
        except BaseException as error:  # noqa: BLE001 — handed to the event loop, which raises it
            self.post(partial(raise_again, error))

    def publish_layer(self, state: EpisodeState, layer: str) -> None:
        """Copy one staged layer to the output root (publisher thread)."""
        span, error = self.attempt(partial(publish, state.staged[layer], state.targets[layer]))
        self.post(partial(self.published, state, layer, span, error))

    def register_batch(self, batch: list[EpisodeState]) -> None:
        """Register one batch, base first (register thread)."""
        span, error = self.attempt(partial(self.registrar.register, {layer: [state.targets[layer] for state in batch] for layer in LAYERS}))
        self.post(partial(self.registered, batch, span, error))

    def publish_blueprints(self) -> None:
        """Publish the blueprints once the first batch is in (register thread). A failure is not the episodes': they are
        registered, and the end's check publishes the blueprints again."""
        span, error = self.attempt(self.registrar.publish_blueprints)
        if error is not None:
            print(f"FAILED blueprints (published again at the end): {error}", flush=True)
        self.post(partial(self.blueprints_published, span))

    def finish_registration(self, segments: int) -> None:
        """Check (and if needed publish again) the blueprints once every batch is in (register thread)."""
        span, error = self.attempt(partial(self.registrar.finish, segments)) if segments else ((self.now(), self.now()), None)
        self.post(partial(self.blueprints_done, span, error))

    # ── the event loop's handlers ─────────────────────────────────────────────────────────────────────────────────────

    def downloaded(self, state: EpisodeState, episode: DownloadedEpisode | None, span: Span, error: str | None) -> None:
        state.inflight -= 1
        state.spans["download"] = span
        if episode is None:
            self.fail(state, "download", error or "no episode")
            return
        state.inflight += 1
        submitted: float = self.now()
        staged: dict[str, Path] = {layer: state.staged[layer] for layer in CPU_LAYERS if layer in state.unpublished}
        future: Future[ConvertRecord] = self.convert_pool.submit(ingest_worker.convert, state.identity, episode, staged, self.version)
        future.add_done_callback(lambda done: self.post(partial(self.converted, state, submitted, done)))

    def converted(self, state: EpisodeState, submitted: float, future: Future[ConvertRecord]) -> None:
        state.inflight -= 1
        state.spans["convert"] = (submitted, self.now())
        assert state.raw is not None
        state.raw.unlink(missing_ok=True)
        released: int = min(state.row.rrd_bytes, state.held)
        self.budget.release(released)
        state.held -= released
        self.admit_local()
        caught: BaseException | None = future.exception()
        if caught is not None:  # its worker died (BrokenProcessPool; the pool replaced it); convert_one records the converter's own errors
            self.fail(state, "convert", failure(caught))
            return
        record: ConvertRecord = future.result()
        self.append("convert.jsonl", [record])
        if record.error is not None:
            self.fail(state, "convert", record.error)
            return
        self.publish_and_fit(state)

    def admit_local(self) -> None:
        """Start the episodes with nothing to download (largest first), each once its staged hand_mesh fits the budget, as a
        download is admitted: a fit-only rerun stages a mesh per episode, and a slow publisher must not let them pile up in RAM."""
        while self.local and self.budget.try_acquire(self.local[0].budget):
            state: EpisodeState = self.local.popleft()
            state.held = state.budget
            self.publish_and_fit(state)

    def publish_and_fit(self, state: EpisodeState) -> None:
        """Publish the converted layers and queue the fit of the pose layer: the one this run staged, else the published one."""
        pose: Path = state.staged[POSE_LAYER] if POSE_LAYER in state.unpublished else state.targets[POSE_LAYER]
        for layer in CPU_LAYERS:
            if layer in state.unpublished:
                state.inflight += 1
                self.publishers.submit(self.guarded(partial(self.publish_layer, state, layer)))
        if paths.HAND_MESH_LAYER in state.unpublished:
            state.inflight += 1
            submitted: float = self.now()
            future: Future[ConvertRecord] = self.fit(state.identity, pose, state.staged[paths.HAND_MESH_LAYER])
            future.add_done_callback(lambda done: self.post(partial(self.fitted, state, submitted, done)))
        self.settle(state)

    def fitted(self, state: EpisodeState, submitted: float, future: Future[ConvertRecord]) -> None:
        state.inflight -= 1
        state.spans["fit"] = (submitted, self.now())
        caught: BaseException | None = future.exception()
        error: str | None = None if caught is None else failure(caught)
        record: ConvertRecord = future.result() if caught is None else soma_x.segment_record(DATASET, state.identity, SequenceTimer(), 0.0, {}, error)
        self.append("soma_x.jsonl", [record])
        if error is not None:
            self.fail(state, "fit", error)
            return
        state.inflight += 1
        self.publishers.submit(self.guarded(partial(self.publish_layer, state, paths.HAND_MESH_LAYER)))
        self.settle(state)

    def published(self, state: EpisodeState, layer: str, span: Span, error: str | None) -> None:
        state.inflight -= 1
        first: Span = state.spans.get("publish", span)
        state.spans["publish"] = (min(first[0], span[0]), max(first[1], span[1]))
        if error is not None:
            self.fail(state, "publish", f"{layer}: {error}")
            return
        state.unpublished.discard(layer)
        self.settle(state)

    def fail(self, state: EpisodeState, stage: str, error: str) -> None:
        if state.error is None:
            state.error, state.failed_stage = error, stage
            print(f"FAILED {state.identity.recording_id} ({stage}): {error}", flush=True)
        self.settle(state)

    def settle(self, state: EpisodeState) -> None:
        """Once nothing touches the episode's staged files and it is published or failed: delete them, give back its budget, and
        queue it for registration (or record its failure)."""
        if state.settled or state.inflight or (state.error is None and state.unpublished):
            return
        state.settled = True
        self.unsettled -= 1
        for staged in state.staged.values():
            staged.unlink(missing_ok=True)
        if state.raw is not None:
            for leftover in download_files(state.raw):
                leftover.unlink(missing_ok=True)
        self.budget.release(state.held)
        state.held = 0
        self.admit_local()
        if state.error is not None:
            self.append("ingest.jsonl", [self.record(state)])
        else:
            self.ready.append(state)
        self.maybe_register()

    def maybe_register(self) -> None:
        """Hand the register thread its next batch: ``register_batch`` ready episodes, or every ready one once no other episode can
        become ready; then the blueprints, once every episode has registered or failed."""
        if self.registering or self.finishing:
            return
        pending: bool = self.unsettled > 0
        if self.ready and (len(self.ready) >= self.config.register_batch or not pending):
            batch, self.ready = self.ready[: self.config.register_batch], self.ready[self.config.register_batch :]
            self.registering = True
            self.register_thread.submit(self.guarded(partial(self.register_batch, batch)))
        elif not pending and not self.ready:
            self.finishing = True
            self.register_thread.submit(self.guarded(partial(self.finish_registration, self.registered_segments)))

    def registered(self, batch: list[EpisodeState], span: Span, error: str | None) -> None:
        self.registering = False
        if error is None:
            if not self.registered_segments:
                self.register_thread.submit(self.guarded(self.publish_blueprints))  # before the next batch: one register thread
            self.registered_segments += len(batch)
        for state in batch:
            state.spans["register"] = span
            if error is not None:
                state.error, state.failed_stage = error, "register"
                print(f"FAILED {state.identity.recording_id} (register): {error}", flush=True)
        self.append("ingest.jsonl", [self.record(state) for state in batch])
        self.maybe_register()

    def started(self, stage: str, tasks: list[Future[object]]) -> None:
        """One more start-up task of ``stage`` is done. A worker that cannot start (a missing model, no GPU, an import error) would
        fail every episode after its download and convert: the run stops instead."""
        error: BaseException | None = next((task.exception() for task in tasks if task.done() and task.exception() is not None), None)
        if error is not None:
            raise RuntimeError(f"the {stage} workers failed to start ({type(error).__name__}: {error}); nothing more is ingested")
        if all(task.done() for task in tasks) and f"{stage}_ready" not in self.ready_s:
            self.ready_s[f"{stage}_ready"] = self.now()

    def blueprints_published(self, span: Span) -> None:
        self.first_blueprints = span

    def blueprints_done(self, span: Span, error: str | None) -> None:
        self.blueprint_span, self.blueprint_error = span, error
        if error is not None:
            print(f"FAILED blueprints: {error}", flush=True)

    def record(self, state: EpisodeState) -> IngestRecord:
        """The episode's ``timing/ingest.jsonl`` record, kept for the run record."""
        record: IngestRecord = IngestRecord(
            dataset=DATASET,
            recording_id=state.identity.recording_id,
            raw_bytes=state.row.rrd_bytes if state.raw is not None else 0,
            spans_s=dict(state.spans),
            host=gethostname(),
            error=state.error,
            failed_stage=state.failed_stage,
        )
        self.records.append(record)
        return record

    # ── the run ───────────────────────────────────────────────────────────────────────────────────────────────────────

    def run(self, rows: list[ManifestRow]) -> list[str]:
        """Ingest the episodes of ``rows``; the recording ids that failed (and ``blueprints`` when their publication failed)."""
        self.by_id = {state.row.episode_id: state for state in self.plan(rows)}
        self.unsettled = len(self.by_id)
        downloads: list[EpisodeState] = [state for state in self.by_id.values() if state.raw is not None]
        for state in downloads:
            state.inflight = 1  # its download
        downloader: threading.Thread = threading.Thread(target=self.run_download, args=([state.row for state in downloads],), name="ingest-download")
        try:
            with self.recorder, self.register_thread, self.publishers:
                for stage, tasks in self.startup.items():
                    for task in tasks:
                        task.add_done_callback(lambda _, stage=stage, tasks=tasks: self.post(partial(self.started, stage, tasks)))
                if downloads:
                    downloader.start()
                self.local.extend(state for state in self.by_id.values() if state.raw is None)  # fit from the published pose, or register as it is
                self.admit_local()
                self.maybe_register()
                while self.blueprint_span is None:
                    self.events.get()()
        finally:
            # On an error: no episode starts or lands any more, and the downloader has stopped, its transfers with it, once this
            # returns (an active transfer finishes or is cancelled), so nothing writes to the staging tree the caller removes.
            self.closing.set()
            if downloader.is_alive():
                downloader.join()
        while not self.events.empty():  # what the recorder posted while it drained (a failed append is raised here)
            self.events.get()()
        failed: list[str] = [state.identity.recording_id for state in self.by_id.values() if state.error is not None]
        return failed if self.blueprint_error is None else [*failed, "blueprints"]


@dataclass
class CatalogRegistrar:
    """``dataforge-register``'s registration and blueprint publication (``dataforge.registration``), one batch at a time.

    Each batch is two calls (``registration.register_batch``: base, then the derived layers in one call). The pipeline has the
    blueprints published once the first batch is in, when the segment table already has every column a GSI segment brings; the
    end only checks the final columns and publishes again if they changed (or were never published). The
    ``timing/register.jsonl`` record is written at the end.
    """

    catalog_url: str
    catalog_name: str
    output_root: Path
    replace: bool
    blueprints: bool = True
    """False leaves the blueprints to the ``dataforge-register`` after a preview step."""

    def __post_init__(self) -> None:
        self.entry: DatasetEntry = CatalogClient(self.catalog_url).create_dataset(self.catalog_name, exist_ok=True)
        self.on_duplicate: OnDuplicateSegmentLayer = OnDuplicateSegmentLayer.REPLACE if self.replace else OnDuplicateSegmentLayer.SKIP
        self.dataset: DataforgeDataset = GsiRobocapConfig().setup()
        self.timer: SequenceTimer = SequenceTimer()
        self.columns: list[str] | None = None
        """The segment table's columns the published blueprints were built for."""

    def publish_blueprints(self) -> None:
        if not self.blueprints:
            return
        with self.timer.stage("blueprints"):
            self.dataset.register_assets(self.entry, self.output_root)
            self.columns = registration.republish_blueprints(self.entry, self.dataset, self.catalog_name, self.output_root)

    def register(self, files_by_layer: dict[str, list[Path]]) -> None:
        registration.register_batch(self.entry, files_by_layer, self.on_duplicate, self.timer)
        registration.register_sources(self.entry, self.dataset, [path.stem for path in next(iter(files_by_layer.values()))], self.on_duplicate, self.timer)

    def finish(self, segments: int) -> None:
        with self.timer.stage("blueprints_check"):
            current: list[str] = self.entry.segment_table().schema().names
        if not self.blueprints:
            pass
        elif self.columns is None:
            print(f"{self.catalog_name}: the blueprints were not published during the run; publishing them")
            self.publish_blueprints()
        elif set(current) != set(self.columns):
            print(f"{self.catalog_name}: the segment table's columns changed since the blueprints were published ({sorted(set(current) ^ set(self.columns))}); publishing again")
            self.publish_blueprints()
        append_record(
            self.output_root / "timing/register.jsonl",
            RegisterRecord(
                dataset=self.catalog_name,
                started_at=self.timer.started_at,
                layer_s={stage: seconds for stage, seconds in self.timer.stage_s.items() if stage.startswith("register:")},
                blueprint_s=self.timer.stage_s.get("blueprints", 0.0) + self.timer.stage_s["blueprints_check"],
                segment_count=segments,
                total_s=self.timer.total_s,
                host=gethostname(),
            ),
        )


@dataclass(frozen=True, slots=True)
class Pools:
    """The worker processes of a pipeline, started (``start_pools``)."""

    convert: forkserver.RestartingPool
    fit: forkserver.RestartingPool
    startup: dict[str, list[Future[object]]]
    """Each stage's start-up tasks, for ``Pipeline(startup=...)``."""


def start_pools(config: Config, dataset_config: GsiRobocapConfig, run_start: RunStart) -> Pools:
    """Fork ``config.processes`` convert workers and ``config.fit_processes`` fit workers from the forkserver (started here when
    ``tools/apps/ingest.py`` did not start it before the imports). One no-op task per worker starts the workers (each waits for the
    forkserver's imports), and builds the fitters, while the caller goes on; the pipeline stops the run when one of them fails.
    Pools outlive a pipeline: a caller may run many on them (the Modal release worker runs one per unit)."""
    forkserver.start(PRELOAD)
    context = get_context("forkserver")
    convert_pool: forkserver.RestartingPool = forkserver.RestartingPool(
        config.processes,
        partial(ProcessPoolExecutor, 1, mp_context=context, initializer=start_worker, initargs=(dataset_config, run_start)),
    )
    fit_pool: forkserver.RestartingPool = forkserver.RestartingPool(
        config.fit_processes,
        partial(ProcessPoolExecutor, 1, mp_context=context, initializer=forkserver.call, initargs=("dataforge.apis.ingest_fit_worker:start", config.device, run_start)),
    )
    startup: dict[str, list[Future[object]]] = {
        "convert": [convert_pool.submit(ingest_worker.ready) for _ in range(config.processes)],
        "fit": [fit_pool.submit(forkserver.call, "dataforge.apis.ingest_fit_worker:ready") for _ in range(config.fit_processes)],
    }
    return Pools(convert_pool, fit_pool, startup)


def stage_spans(records: list[IngestRecord], blueprints: dict[str, Span | None]) -> dict[str, Span]:
    """Each stage's first start and last end over the episodes, plus the blueprints' spans that happened."""
    spans: dict[str, Span] = {}
    for record in records:
        for stage, (start, end) in record.spans_s.items():
            first: Span = spans.get(stage, (start, end))
            spans[stage] = (min(first[0], start), max(first[1], end))
    return {**spans, **{name: span for name, span in blueprints.items() if span is not None}}


def main(config: Config) -> None:
    """Ingest the selected episodes; exit non-zero when any episode (or the blueprints) failed."""
    started: float = perf_counter()
    started_at: str = datetime.now(UTC).isoformat()
    head_s: dict[str, float] = {}

    def now() -> float:
        return perf_counter() - started

    episodes: list[str] = config.episodes()
    assert config.dataset is not None  # episodes() refuses a run without one
    output_root: Path = paths.output_root()
    tiers.require_tier_root(config.tier, output_root)
    catalog_name: str = config.catalog_name or tiers.catalog_name(DATASET, config.tier)
    run_start: RunStart = start_run(config, source=Path(__file__), environment=RUN_ENVIRONMENT)
    config.staging_root.mkdir(parents=True, exist_ok=True)
    staging: Path = Path(tempfile.mkdtemp(prefix="dataforge-ingest-", dir=config.staging_root))
    (staging / "raw").mkdir()
    dataset_config: GsiRobocapConfig = replace(config.dataset, root=staging / "raw", sequences=None, episodes_file=None)  # its rows go to the workers
    pools: Pools = start_pools(config, dataset_config, run_start)
    convert_pool, fit_pool, startup = pools.convert, pools.fit, pools.startup
    try:
        try:
            registrar: CatalogRegistrar = CatalogRegistrar(config.catalog_url, catalog_name, output_root, config.replace, config.blueprints)
            head_s["catalog_ready"] = now()
            dataset: GsiRobocapDataset = GsiRobocapDataset(dataset_config)
            rows: list[ManifestRow] = list(dataset.load_manifest(episodes, keep=False).values())
            head_s["manifest_parsed"] = now()
            unknown: list[str] = sorted(set(episodes) - {row.episode_id for row in rows})
            if unknown:
                raise ValueError(f"{DATASET}: the manifest has no episode(s) {unknown}")
            pipeline: Pipeline = Pipeline(
                config,
                download=HedgedDownload(dataset),
                convert_pool=convert_pool,
                fit=partial(fit_pool.submit, forkserver.call, FIT_TASK),
                registrar=registrar,
                output_root=output_root,
                staging=staging,
                clock=now,
                startup=startup,
            )
            failed: list[str] = pipeline.run(rows)
        finally:  # the tasks still queued are cancelled; the running ones end before the staging tree goes
            for pool in (convert_pool, fit_pool):
                pool.shutdown(cancel_futures=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    wall_s: float = now()
    append_record(
        output_root / "timing/ingest_run.jsonl",
        IngestRunRecord(
            dataset=catalog_name,
            started_at=started_at,
            wall_s=wall_s,
            head_s={**head_s, **pipeline.ready_s},
            stage_spans_s=stage_spans(pipeline.records, {"blueprints": pipeline.first_blueprints, "blueprints_check": pipeline.blueprint_span}),
            episodes=len(episodes),
            failed=failed,
            staging_peak_bytes=pipeline.budget.peak,
            worker_restarts=convert_pool.restarts + fit_pool.restarts,
            config=repr(config),
            host=gethostname(),
        ),
    )
    print(f"dataforge-ingest: {len(episodes) - len(failed)} of {len(episodes)} episode(s) in {wall_s:.1f} s; staging peak {pipeline.budget.peak / 1e9:.1f} GB")
    if failed:
        raise SystemExit(f"{len(failed)} failed: {', '.join(failed)}")
