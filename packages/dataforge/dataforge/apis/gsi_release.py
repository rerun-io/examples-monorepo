"""``dataforge-gsi-release``: GSI RoboCap-10k's layers for all 1.38 M episodes, written on Modal into the public bucket beside
GSI's own files. The launcher runs here; the workers run ``dataforge.modal_jobs.gsi_release``.

Launch (``main``): refuse a checkout with uncommitted changes (every layer names the commit it was written by), read the frozen
units (or cut and freeze them once from GSI's manifest), take the units without a manifest (all of them with ``--overwrite``),
apply ``--limit``, and either print them (``--dry-run``) or hand them to the Modal workers. ``--overwrite`` replaces layers, so
it asks for a typed confirmation above ``CONFIRM_ABOVE_UNITS`` units and is refused once the release is registered on Hub.

Worker (``UnitRunner``): one warm container runs many units. Its convert and fit processes start once (``ingest.start_pools``);
each unit runs ``dataforge-ingest``'s pipeline with ranged reads of GSI's files (``gsi.range_source.RangeDownload``) and
``BucketPublisher`` in place of the catalog: each episode's layers go to the bucket with conditional puts as soon as the episode
is done. An episode that fails is quarantined in the unit's manifest; the manifest is written last (``gsi.release``).
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Literal

import pyarrow as pa
import rerun.chunk as rrc
from simplecv.run_record import RunStart, start_run

from dataforge import forkserver, paths, transports
from dataforge.apis import ingest
from dataforge.datasets.base import RUN_ENVIRONMENT
from dataforge.datasets.gsi_robocap import MANIFEST_KEY, PUBLIC_URL, GsiRobocapConfig, GsiRobocapDataset
from dataforge.datasets.gsi_robocap_source import ManifestRow
from dataforge.gsi.bucket import BLUEPRINTS, LAYER_FOLDERS, RELEASE_ROOT, BucketWriter, Put, layer_key
from dataforge.gsi.range_source import RangeDownload, SparseEpisode
from dataforge.gsi.release import (
    HUB_REGISTERED_KEY,
    LAYER_BYTES,
    UNIT_BYTES,
    UNIT_MANIFESTS,
    UNITS_KEY,
    EpisodeOutcome,
    FitError,
    LayerObject,
    Unit,
    cut_units,
    finite_or_none,
    manifest_unit_and_retry,
    outcomes_table,
    parquet_bytes,
    read_outcomes,
    read_parquet,
    read_units,
    unit_manifest_key,
    units_table,
)
from dataforge.gsi.source import SIDES
from dataforge.identity import SequenceIdentity
from dataforge.timing import ConvertRecord

# Beartype runs only under pytest (pytest-beartype imports it); its violations must escape broad handlers then.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()

BUCKET: str = "rerun-datasets-public-r2-na-west"
"""The public bucket behind ``public.rrd.store``."""
LAYERS: tuple[str, ...] = GsiRobocapDataset.layers
"""What a unit writes: every layer of an episode but the preview (a separate pass over a seeded subset)."""
COMMIT_ENVIRONMENT: str = "DATAFORGE_GIT_COMMIT"
"""The commit a worker image was built from (``git archive``): the image has no ``.git``."""
CONFIRM_ABOVE_UNITS: int = 10
"""``--overwrite`` of more units than this asks for a typed confirmation: a full rewrite repeats ~10.5 TiB of egress."""
COMMIT_RE: re.Pattern[str] = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class WorkerConfig:
    """What a Modal worker does with each unit. Its ``repr`` goes into every layer's run record (public files): no credential is
    ever a field here; the worker reads them from the environment (``gsi.bucket.client_from_environment``)."""

    bucket: str = BUCKET
    root: str = RELEASE_ROOT
    """The release's prefix: ``RoboCap-10k``, or a pilot prefix outside it."""
    source_url: str = PUBLIC_URL
    """Where GSI's episodes are read (``<source_url>/<rrd_key>``): the public domain, or the bucket's S3 endpoint if a zone rule
    gets in the way."""
    layers: tuple[str, ...] = LAYERS
    """Layers put in the bucket; every layer is still converted (``hand_mesh`` fits the ``pose`` layer)."""
    overwrite: bool = False
    """Replace layers already in the bucket, and the unit's manifest."""
    processes: int = 12
    """Convert processes: an episode converts in ~0.3 core-s."""
    fit_processes: int = 3
    """SOMA-X fit processes on the GPU: the fit is CPU-bound (28/48/62 episodes/s at 1/2/4 on Spark)."""
    read_streams: int = 8
    """Episodes fetched at once: ~3 episodes/s per stream."""
    put_streams: int = 24
    """Layer files put at once."""
    publish_batch: int = 16
    """Episodes per batch handed to the bucket (``ingest.Config.register_batch``)."""
    staging_root: Path = Path("/tmp/gsi-release")
    """Local disk for the sparse episodes and the layers until they are in the bucket."""
    staging_budget_gb: float = 400.0
    """``ingest.Config.staging_budget_gb``, which counts an episode at its full size: a sparse episode holds ~2.3 % of it on
    disk and its layers ~9 %, so 400 nominal GB hold ~45 GB."""
    device: Literal["gpu", "cpu"] = "gpu"

    def __post_init__(self) -> None:
        unknown: list[str] = [layer for layer in self.layers if layer not in LAYER_FOLDERS]
        if unknown or not self.layers:
            raise ValueError(f"layers {unknown or '(none)'}: choose from {list(LAYER_FOLDERS)}")

    def pipeline_config(self) -> ingest.Config:
        """``dataforge-ingest``'s settings for one unit; no catalog (the bucket takes the layers)."""
        return ingest.Config(
            catalog_url="",
            processes=self.processes,
            fit_processes=self.fit_processes,
            publish_jobs=4,
            staging_root=self.staging_root,
            staging_budget_gb=self.staging_budget_gb,
            register_batch=self.publish_batch,
            device=self.device,
        )


def checkout_commit(repo: Path) -> str:
    """The commit ``repo`` has checked out.

    Raises:
        SystemExit: Uncommitted or untracked changes (a worker image is that commit, so the layers would name code they were not
            written by), or no commit.
    """
    status: str = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
    if status.strip():
        raise SystemExit(f"{repo} has uncommitted changes; commit them first, every layer names its commit:\n{status}")
    commit: str = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    if COMMIT_RE.fullmatch(commit) is None:
        raise SystemExit(f"{repo}: no commit checked out ({commit!r})")
    return commit


def pinned_run(run: RunStart, *, lock: Path) -> RunStart:
    """The run identity a release worker writes into every layer: the commit from ``COMMIT_ENVIRONMENT`` (a checkout's own
    commit when it has one) and the sha256 of the image's ``pixi.lock``.

    Raises:
        RuntimeError: No commit, a dirty checkout, a checkout at another commit than the environment names, or no lock.
    """
    named: str = os.environ.get(COMMIT_ENVIRONMENT, "")
    commit: str = run.git_commit or named
    if COMMIT_RE.fullmatch(commit) is None:
        raise RuntimeError(f"a release worker needs its code's commit (set {COMMIT_ENVIRONMENT}); found {commit!r}")
    if run.git_dirty_sha256:
        raise RuntimeError("the checkout has uncommitted changes: the layers would not match their commit")
    if named and named != commit:
        raise RuntimeError(f"{COMMIT_ENVIRONMENT}={named} but the checkout is at {commit}")
    if not lock.is_file():
        raise RuntimeError(f"no {lock}: the run record could not name the environment")
    return replace(run, git_commit=commit, pixi_lock_sha256=run.pixi_lock_sha256 or hashlib.sha256(lock.read_bytes()).hexdigest())


def fit_errors(hand_mesh: Path) -> list[FitError]:
    """Each hand's fit error percentiles, as the hand_mesh layer states them (``property:hand_mesh:<side>_fit_error_mm_*``)."""
    properties: rrc.ChunkStore = rrc.RrdReader(hand_mesh).store().stream().filter(content=f"/__properties/{paths.HAND_MESH_LAYER}").collect()
    table: pa.Table = properties.reader(index=None, contents=f"/__properties/{paths.HAND_MESH_LAYER}").to_arrow_table()

    def stat(side: str, name: str) -> float | None:
        column: str = next(column for column in table.column_names if column.endswith(f":{side}_fit_error_mm_{name}"))
        return finite_or_none(float(table.column(column)[0].as_py()[0]))

    return [FitError(side, stat(side, "median"), stat(side, "p95"), stat(side, "max")) for side in SIDES]


@dataclass
class Published:
    """What the bucket took of one episode."""

    objects: list[LayerObject] = field(default_factory=list)
    """Every object the bucket holds for the episode, recorded as each put returns (before any later step can fail)."""
    fit_errors: list[FitError] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    """Layers already in the bucket whose content differs from this run's: kept, never overwritten."""
    complete: bool = False
    """Every requested layer's put returned."""
    error: str | None = None


HAND_MESH_TOLERANCES: dict[str, float] = {
    **dict.fromkeys(("Mesh3D:vertex_positions", "Points3D:positions", "root_translation"), 1e-4),  # metres
    "rotations": 1e-2,  # radians
    **dict.fromkeys(("fit_error_mm", "joint_error_mm"), 1e-2),  # millimetres, and the properties of their percentiles:
    **{f"{side}_{error}_{stat}": 1e-2 for side in SIDES for error in ("fit_error_mm", "joint_error_mm") for stat in ("median", "p95", "max")},
}
"""Float tolerance per hand_mesh component in the content check of an object already in the bucket: a SOMA-X fit is not
bit-stable across devices (an L4 fit and a refit differ by up to 3.7e-6 m, 8.9e-4 rad and 1.3e-3 mm; CONFLICTS-408.md), so each
quantity gets a bound in its own unit. Every other float column, and every other layer, holds to ``compare_layers``' 1e-6;
tracks, row counts and non-float columns always match exactly."""


def same_content(existing: bytes, fresh: Path, layer: str) -> bool:
    """Whether an object already in the bucket holds the same layer as ``fresh``, apart from the run record. A second conversion
    is never byte-equal to the first (its run record and chunk row ids differ), so a sha256 cannot tell."""
    from dataforge.apis.compare_layers import compare_layers

    tolerances: dict[str, float] = HAND_MESH_TOLERANCES if layer == paths.HAND_MESH_LAYER else {}
    with tempfile.TemporaryDirectory() as scratch:
        held: Path = Path(scratch) / fresh.name
        held.write_bytes(existing)
        mismatches: list[str] = compare_layers(held, fresh, tolerances=tolerances).mismatches
    return not [mismatch for mismatch in mismatches if not mismatch.startswith(f"('/__properties/run_{layer}'")]


@dataclass
class BucketPublisher:
    """The pipeline's ``Registrar``: puts each batch of finished episodes' layer files into the bucket (``put_streams`` at once),
    reads the fit errors from each hand_mesh file, then deletes the local files. An episode whose put fails is recorded with its
    error, not raised: the rest of its batch goes on."""

    writer: BucketWriter
    config: WorkerConfig
    published: dict[str, Published] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def register(self, files_by_layer: dict[str, list[Path]]) -> None:
        episodes: list[str] = [path.stem for path in files_by_layer[paths.BASE_LAYER]]
        with ThreadPoolExecutor(min(self.config.put_streams, len(episodes) * len(self.config.layers))) as pool:
            for index, episode in enumerate(episodes):
                files: dict[str, Path] = {layer: files_by_layer[layer][index] for layer in files_by_layer}
                pool.submit(self.publish_episode, episode, files)

    def publish_episode(self, episode: str, files: dict[str, Path]) -> None:
        """Read the fit errors, then put each layer, recording each object as its put returns: after the first put no step
        but the next put can fail, so an object in the bucket is always in the record. An object already there (a 412) is
        checked by content (``same_content``): equal, it is the episode's; different, a conflict, kept as it is."""
        outcome: Published = Published()
        try:
            outcome.fit_errors = fit_errors(files[paths.HAND_MESH_LAYER])
            for layer in self.config.layers:
                body: bytes = files[layer].read_bytes()
                put: Put = self.writer.put(layer_key(self.config.root, layer, episode), body, replace=self.config.overwrite)
                outcome.objects.append(LayerObject(layer, put.key, put.size, put.sha256, put.created))
                if (
                    not put.created
                    and put.sha256 != hashlib.sha256(body).hexdigest()
                    and not same_content(self.writer.get(put.key), files[layer], layer)
                ):
                    outcome.conflicts.append(layer)
            outcome.complete = True
        except BeartypeException:
            raise
        except Exception as error:  # one episode's failure is its own: recorded in the unit's manifest
            outcome.error = f"{type(error).__name__}: {error}"
        finally:
            for path in files.values():
                path.unlink(missing_ok=True)
        with self.lock:
            self.published[episode] = outcome

    def publish_blueprints(self) -> None:
        """The blueprints are the release's, written once by their own step (``blueprints/``), not per unit."""

    def finish(self, segments: int) -> None:
        """Nothing to check: the unit's manifest is the commit (``UnitRunner.run``)."""


def outcome(
    unit: Unit, row: ManifestRow, record: ingest.IngestRecord | None, fetch: SparseEpisode | None, published: Published | None
) -> EpisodeOutcome:
    """One episode's manifest row from what each stage left: the pipeline's record, the fetch and the bucket's puts."""
    common: dict[str, object] = {
        "unit": unit.number,
        "episode_id": row.episode_id,
        "source_etag": None if fetch is None else fetch.etag,
        "source_fetched_bytes": 0 if fetch is None else fetch.fetched_bytes,
        "requests": 0 if fetch is None else fetch.requests,
        "retries": 0 if fetch is None else fetch.retries,
        "throttled": 0 if fetch is None else fetch.throttled,
        "objects": [] if published is None else published.objects,
    }
    if record is None:
        return EpisodeOutcome(status="quarantined", failed_stage="pipeline", error="the pipeline kept no record of it", **common)  # pyrefly: ignore[bad-argument-type]
    handed_over: bool = published is not None and published.complete
    if record.error is not None and not (record.failed_stage == "register" and handed_over):  # a batch-level failure after its puts
        return EpisodeOutcome(status="quarantined", failed_stage=record.failed_stage, error=record.error, **common)  # pyrefly: ignore[bad-argument-type]
    if published is not None and published.conflicts:
        conflict: str = f"{', '.join(published.conflicts)} already in the bucket with other content; kept"
        return EpisodeOutcome(status="quarantined", failed_stage="conflict", error=conflict, **common)  # pyrefly: ignore[bad-argument-type]
    if published is None or published.error is not None:
        error: str = "no layer reached the bucket" if published is None else published.error or ""
        return EpisodeOutcome(status="quarantined", failed_stage="upload", error=error, **common)  # pyrefly: ignore[bad-argument-type]
    return EpisodeOutcome(status="ok", fit_errors=published.fit_errors, **common)  # pyrefly: ignore[bad-argument-type]


def fit_staged(staged_root: str, identity: SequenceIdentity, pose: Path, target: Path) -> ConvertRecord:
    """``ingest_fit_worker.fit`` in a fit process, with ``staged_root`` as the output root: the hand_mesh layer takes the
    episode's clocks from its base layer there (``GsiRobocapDataset.layer_chunks``), the staged base convert wrote before the
    fit was queued and that stays until the episode settles. Set per task, not per process: a forkserver may outlive a unit."""
    from dataforge.apis import ingest_fit_worker

    os.environ["DATAFORGE_OUTPUT_ROOT"] = staged_root
    return ingest_fit_worker.fit(identity, pose, target)


@dataclass(frozen=True, slots=True)
class UnitSummary:
    """What a worker returns for one unit (the manifest in the bucket is the record)."""

    unit: int
    episodes: int
    ok: int
    quarantined: int
    committed: bool
    """False: another attempt had written the unit's manifest first, and it stands."""
    wall_s: float


class UnitRunner:
    """One worker container: it runs every unit it is given, each on fresh convert and fit processes.

    The processes live for one unit, not for the container: rerun-sdk 0.46.1 keeps two OS threads for every
    ``RecordingStream`` a process has opened (its batcher pair; neither ``disconnect`` nor dropping the stream ends them),
    and a worker writes four layer recordings per episode. Warm processes across units ran the container out of threads
    (the full run's quarantines: "can't start new thread", os error 11). The forkserver writes no recording, so it stays.
    """

    def __init__(self, config: WorkerConfig, writer: BucketWriter, run: RunStart) -> None:
        self.config: WorkerConfig = config
        self.writer: BucketWriter = writer
        self.run_start: RunStart = run
        self.staging: Path = config.staging_root / "unit"
        """The running unit's tree: ``raw/`` (sparse episodes), ``rrd/`` (staged layers), ``out/`` (layers before their put)."""
        config.staging_root.mkdir(parents=True, exist_ok=True)
        self.pools: ingest.Pools | None = None
        """The running unit's processes."""

    def run(self, unit: Unit) -> UnitSummary:
        """Convert, fit and publish every episode of ``unit``, then commit its manifest. Its tree starts empty and ends removed,
        and its processes end with it."""
        started: float = perf_counter()
        staging: Path = self.staging
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir()
        dataset_config: GsiRobocapConfig = GsiRobocapConfig(root=staging / "raw", url=self.config.source_url)
        pools: ingest.Pools = ingest.start_pools(self.config.pipeline_config(), dataset_config, self.run_start)
        self.pools = pools
        try:
            download: RangeDownload = RangeDownload(self.config.source_url, streams=self.config.read_streams)
            publisher: BucketPublisher = BucketPublisher(self.writer, self.config)
            pipeline: ingest.Pipeline = ingest.Pipeline(
                self.config.pipeline_config(),
                download=download,
                convert_pool=pools.convert,
                fit=self.fit,
                registrar=publisher,
                output_root=staging / "out",
                staging=staging,
                clock=lambda: perf_counter() - started,
                startup=pools.startup,
            )
            (staging / "raw").mkdir()
            pipeline.run(list(unit.rows))
            records: dict[str, ingest.IngestRecord] = {record.recording_id: record for record in pipeline.records}
            outcomes: list[EpisodeOutcome] = [
                outcome(unit, row, records.get(row.episode_id), download.fetches.get(row.episode_id), publisher.published.get(row.episode_id))
                for row in unit.rows
            ]
        finally:
            self.close()
            shutil.rmtree(staging, ignore_errors=True)
        manifest: Put = self.writer.put(
            f"{self.writer.root}/{unit_manifest_key(unit.number, unit.retry)}", parquet_bytes(outcomes_table(outcomes)), replace=self.config.overwrite
        )
        ok: int = sum(row.status == "ok" for row in outcomes)
        return UnitSummary(unit.number, len(outcomes), ok, len(outcomes) - ok, manifest.created, perf_counter() - started)

    def fit(self, identity: SequenceIdentity, pose: Path, target: Path) -> Future[ConvertRecord]:
        """Queue one segment's fit on the unit's fit processes (``ingest.FitSubmit``), against its staged layers."""
        assert self.pools is not None  # run() starts them before the pipeline queues a fit
        return self.pools.fit.submit(forkserver.call, "dataforge.apis.gsi_release:fit_staged", str(self.staging / "rrd"), identity, pose, target)

    def close(self) -> None:
        """End the running unit's processes (their threads with them)."""
        if self.pools is not None:
            for pool in (self.pools.convert, self.pools.fit):
                pool.shutdown(wait=True, cancel_futures=True)
            self.pools = None


@dataclass
class Config:
    """Launch GSI RoboCap-10k's release on Modal: ``dataforge-gsi-release [--dry-run] [--limit N] [--overwrite] [--worker.* ...]``."""

    worker: WorkerConfig = field(default_factory=WorkerConfig)
    limit: int = 1
    """Units to start, of the pending ones in unit order; 0 starts every pending unit."""
    dry_run: bool = False
    """Print the pending units and exit; nothing is written, nothing starts."""
    unit_gb: float = UNIT_BYTES / 1e9
    """Shipped GB per unit when the units are cut (only the first launch cuts them; later ones read the frozen cut)."""
    max_containers: int = 15
    """Workers at once: ~15-23 episodes/s each, so 15 reach the ~300 episodes/s the bucket was planned for."""
    region: str | None = None
    """Modal region of the workers (the bucket is in western North America); None lets Modal place them."""
    prefix: str | None = None
    """Write under this bucket prefix instead of ``worker.root`` (the pilot: ``_pilot/RoboCap-10k``, outside the release)."""
    episodes_file: Path | None = None
    """Episode ids, one per line, run as one pilot unit (unit 0) instead of the frozen units; only with ``prefix``."""
    retry_quarantined: bool = False
    """Rerun, per committed unit, the episodes no manifest of it has ``ok``, as ``unit_<n>.retry<k>.parquet``; conditional puts
    only, so an object already in the bucket is kept and described, never rewritten."""
    upload_assets: bool = False
    """Put the fit's private assets (somafit's tables, the MANO pickles) on the workers' Modal volume from this machine, and exit."""
    blueprints_from: str | None = None
    """gRPC URL of a catalog that holds these layers (the final small tier on :51235): build the release's blueprints from its
    dataset ``blueprints_dataset``, put them at ``blueprints/default.rbl`` and ``blueprints/table.rbl``, and exit."""
    blueprints_dataset: str = "dataforge-gsi-robocap-final-small"
    hub_dataset: str | None = None
    """The Hub dataset's name: the blueprints' application id. Needed with ``blueprints_from``."""

    def __post_init__(self) -> None:
        if self.limit < 0 or self.max_containers < 1 or self.unit_gb <= 0:
            raise ValueError("limit must be >= 0, max_containers >= 1 and unit_gb > 0")
        if self.prefix is not None:
            self.worker = replace(self.worker, root=self.prefix.strip("/"))
        if self.retry_quarantined and (self.worker.overwrite or self.episodes_file is not None):
            raise ValueError("--retry-quarantined reruns quarantined episodes of committed units: no --overwrite, no --episodes-file")
        if self.episodes_file is not None and self.prefix is None:
            raise ValueError("--episodes-file runs a pilot unit: give it a --prefix outside the release")
        if self.blueprints_from is not None and not self.hub_dataset:
            raise ValueError("--blueprints-from needs --hub-dataset: the blueprints' application id is the Hub dataset's name")


def manifest_rows_and_etag(url: str) -> tuple[list[ManifestRow], str]:
    """Every row of GSI's manifest, and the ETag of the version they come from.

    Raises:
        RuntimeError: The manifest has no ETag, or it changed while it was read.
    """
    meta: transports.RemoteFileMeta = transports.http_head(f"{url}/{MANIFEST_KEY}")
    if not meta.etag:
        raise RuntimeError(f"{url}/{MANIFEST_KEY} has no ETag: the units could not name their manifest version")
    with tempfile.TemporaryDirectory() as scratch:
        rows: list[ManifestRow] = list(GsiRobocapDataset(GsiRobocapConfig(root=Path(scratch), url=url)).load_manifest(None, keep=False).values())
    if transports.http_head(f"{url}/{MANIFEST_KEY}").etag != meta.etag:
        raise RuntimeError(f"{url}/{MANIFEST_KEY} changed while it was read; launch again")
    return rows, meta.etag


def pilot_unit(url: str, episodes_file: Path) -> Unit:
    """The episodes of ``episodes_file`` as unit 0, with their manifest rows and the manifest's ETag.

    Raises:
        SystemExit: The file names no episode, or one the manifest lacks.
    """
    named: list[str] = list(dict.fromkeys(line.strip() for line in episodes_file.read_text().splitlines() if line.strip()))
    if not named:
        raise SystemExit(f"{episodes_file} names no episode")
    meta: transports.RemoteFileMeta = transports.http_head(f"{url}/{MANIFEST_KEY}")
    with tempfile.TemporaryDirectory() as scratch:
        rows: dict[str, ManifestRow] = GsiRobocapDataset(GsiRobocapConfig(root=Path(scratch), url=url)).load_manifest(named, keep=False)
    unknown: list[str] = [episode for episode in named if episode not in rows]
    if unknown or not meta.etag:
        raise SystemExit(f"the manifest lacks {unknown}" if unknown else f"{url}/{MANIFEST_KEY} has no ETag")
    return Unit(0, tuple(rows[episode] for episode in named), meta.etag)


def frozen_units(config: Config, writer: BucketWriter, manifest: Callable[[], tuple[list[ManifestRow], str]]) -> list[Unit]:
    """The release's units: the frozen ``units.parquet`` from the bucket, else cut from the manifest now and (unless a dry run)
    frozen with a conditional put; when another launch froze them first, theirs are read back."""
    key: str = f"{writer.root}/{UNITS_KEY}"
    if writer.exists(key):
        return read_units(read_parquet(writer.get(key)))
    rows, etag = manifest()
    table: pa.Table = units_table(cut_units(rows, int(config.unit_gb * 1e9)), etag)
    if not config.dry_run and not writer.put(key, parquet_bytes(table)).created:
        return read_units(read_parquet(writer.get(key)))
    return read_units(table)


def pending_units(config: Config, writer: BucketWriter, units: list[Unit], confirm: Callable[[str], str]) -> list[Unit]:
    """The units to start: those without a manifest (every unit with ``--overwrite``), the first ``limit`` of them.

    Raises:
        SystemExit: ``--overwrite`` after Hub registration, or above ``CONFIRM_ABOVE_UNITS`` units without the typed confirmation.
    """
    if config.worker.overwrite:
        if writer.exists(f"{writer.root}/{HUB_REGISTERED_KEY}"):
            raise SystemExit(
                f"{writer.root} is registered on Hub ({HUB_REGISTERED_KEY}): its layers are never replaced; write a new layer folder instead"
            )
        pending: list[Unit] = units
    else:
        committed: set[str] = set(writer.list_keys(UNIT_MANIFESTS))
        pending = [unit for unit in units if f"{writer.root}/{unit_manifest_key(unit.number)}" not in committed]
    pending = pending if config.limit == 0 else pending[: config.limit]
    if config.worker.overwrite and len(pending) > CONFIRM_ABOVE_UNITS:
        phrase: str = f"overwrite {len(pending)} units"
        if (
            confirm(f"--overwrite replaces the layers of {len(pending)} units in {writer.bucket}/{writer.root}; type '{phrase}' to go on: ").strip()
            != phrase
        ):
            raise SystemExit("not confirmed; nothing started")
    return pending


def quarantined_units(writer: BucketWriter, units: list[Unit]) -> list[Unit]:
    """Each committed unit's episodes that none of its manifests has ``ok``, as that unit's next retry; units with none are left out."""
    retries: dict[int, list[int]] = {}
    for key in writer.list_keys(UNIT_MANIFESTS):
        named: tuple[int, int] | None = manifest_unit_and_retry(key)
        if named is not None:
            retries.setdefault(named[0], []).append(named[1])
    reruns: list[Unit] = []
    for unit in units:
        if 0 not in retries.get(unit.number, []):
            continue  # not committed: a normal launch runs it whole
        ok: set[str] = set()
        quarantined: set[str] = set()
        for retry in retries[unit.number]:
            for row in read_outcomes(read_parquet(writer.get(f"{writer.root}/{unit_manifest_key(unit.number, retry)}"))):
                (ok if row.status == "ok" else quarantined).add(row.episode_id)
        todo: set[str] = quarantined - ok
        if todo:
            rows: tuple[ManifestRow, ...] = tuple(row for row in unit.rows if row.episode_id in todo)
            reruns.append(Unit(unit.number, rows, unit.manifest_etag, retry=max(retries[unit.number]) + 1))
    return reruns


def describe(units: list[Unit], layers: tuple[str, ...]) -> str:
    """One line per unit and a total, with the layer bytes it should write (``LAYER_BYTES``)."""
    lines: list[str] = [
        f"unit {unit.number:05d}{f' retry {unit.retry}' if unit.retry else ''}: {len(unit.rows)} episodes, {unit.rrd_bytes / 1e9:.1f} GB"
        for unit in units
    ]
    episodes: int = sum(len(unit.rows) for unit in units)
    written: int = episodes * sum(LAYER_BYTES[layer] for layer in layers)
    return "\n".join(
        [
            *lines,
            f"{len(units)} unit(s), {episodes} episodes, {sum(unit.rrd_bytes for unit in units) / 1e9:.1f} GB shipped, ~{written / 1e9:.1f} GB of {', '.join(layers)} to write",
        ]
    )


def publish_blueprints(config: Config, writer: BucketWriter, save: Callable[..., object] | None = None) -> list[Put]:
    """Build the release's two blueprints from a catalog that holds its layers (``registration.save_blueprints``, as
    ``dataforge-register`` publishes them, under the Hub dataset's name) and put them at ``blueprints/{default,table}.rbl``."""
    assert config.blueprints_from is not None and config.hub_dataset is not None  # __post_init__
    if save is None:
        from rerun.catalog import CatalogClient

        from dataforge.registration import save_blueprints

        entry = CatalogClient(config.blueprints_from).get_dataset(config.blueprints_dataset)
        save = partial(save_blueprints, entry, GsiRobocapConfig().setup())
    with tempfile.TemporaryDirectory() as scratch:
        default, table = Path(scratch) / "default.rbl", Path(scratch) / "table.rbl"
        save(default, table, application_id=config.hub_dataset)
        return [
            writer.put(f"{writer.root}/{BLUEPRINTS}/{path.name}", path.read_bytes(), replace=config.worker.overwrite) for path in (default, table)
        ]


def main(config: Config, *, writer: BucketWriter | None = None, launch: Callable[[Config, list[Unit], str], None] | None = None) -> list[Unit]:
    """Pick the pending units and print them (``--dry-run``) or start them; the units picked.

    ``writer`` and ``launch`` default to the bucket from the environment and the Modal job; tests pass their own.
    """
    if config.upload_assets:
        from dataforge.modal_jobs.gsi_release import upload_assets

        upload_assets()
        return []
    repo: Path = Path(__file__).resolve().parents[4]
    commit: str = "" if config.dry_run else checkout_commit(repo)
    if writer is None:
        from dataforge.gsi.bucket import client_from_environment

        writer = BucketWriter(client_from_environment(), config.worker.bucket, config.worker.root)
    if config.blueprints_from is not None:
        for put in publish_blueprints(config, writer):
            print(f"{put.key}: {put.size} bytes, sha256 {put.sha256}{'' if put.created else ' (already there; kept)'}")
        return []
    units: list[Unit] = (
        [pilot_unit(config.worker.source_url, config.episodes_file)]
        if config.episodes_file is not None
        else frozen_units(config, writer, lambda: manifest_rows_and_etag(config.worker.source_url))
    )
    if config.retry_quarantined:
        reruns: list[Unit] = quarantined_units(writer, units)
        pending: list[Unit] = reruns if config.limit == 0 else reruns[: config.limit]
    else:
        pending = pending_units(config, writer, units, input)
    print(describe(pending, config.worker.layers))
    if config.dry_run or not pending:
        return pending
    if launch is None:
        os.environ[COMMIT_ENVIRONMENT] = commit  # the Modal module builds its worker image of this commit at import
        from dataforge.modal_jobs.gsi_release import launch_units

        launch = launch_units
    launch(config, pending, commit)
    return pending


def worker_run_start(config: WorkerConfig) -> RunStart:
    """A worker's run identity (``pinned_run``) for ``config``; the lock is the image's (``<repository>/pixi.lock``)."""
    return pinned_run(start_run(config, source=Path(__file__), environment=RUN_ENVIRONMENT), lock=Path(__file__).resolve().parents[4] / "pixi.lock")
