"""dataforge-ingest's pipeline frame: back-pressure, publication, error isolation, worker restarts, batching and its records (no
network, GPU or catalog: the download, the fit and the registrar are fakes; the convert runs for real in the forkserver workers)."""

import contextlib
import hashlib
import os
import shutil
import threading
import time
from collections.abc import Callable
from concurrent.futures import Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import pytest
from test_gsi_robocap import EPISODE, episode_rrd  # pyrefly: ignore[missing-import]

from dataforge import forkserver, paths
from dataforge.apis import ingest_worker
from dataforge.apis.ingest import PRELOAD, ByteBudget, Config, Pipeline, PipelineClosed, cli, publish
from dataforge.conversion import start_worker
from dataforge.datasets.gsi_robocap import GsiRobocapConfig
from dataforge.datasets.gsi_robocap_source import DownloadedEpisode, ManifestRow
from dataforge.identity import SequenceIdentity
from dataforge.timing import ConvertRecord, IngestRecord, load_records

CRASH: str = "ep_crash"
"""The episode whose convert worker dies (``convert_or_exit``)."""


def test_the_budget_refuses_what_does_not_fit_and_lets_an_oversized_item_run_alone() -> None:
    budget: ByteBudget = ByteBudget(100)
    assert budget.try_acquire(150), "larger than the limit, and nothing else held: it runs"
    assert not budget.try_acquire(10), "nothing more fits while the oversized item is held"
    budget.release(150)
    assert budget.try_acquire(60) and budget.try_acquire(40) and not budget.try_acquire(1)
    assert (budget.held, budget.peak) == (100, 150)


class FakeDownload:
    """Lands each episode it has bytes for (waiting for admission, as the downloader does); the others fail, leaving a ``.part``
    file as a stalled transfer does."""

    def __init__(self, payloads: dict[str, bytes]) -> None:
        self.payloads: dict[str, bytes] = payloads

    def __call__(
        self,
        rows: list[ManifestRow],
        dest_dir: Path,
        *,
        admit: Callable[[ManifestRow], bool],
        landed: Callable[[DownloadedEpisode], None],
        failed: Callable[[ManifestRow, Exception], None],
    ) -> None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        for row in rows:
            while not admit(row):
                time.sleep(0.01)
            dest: Path = dest_dir / f"{row.episode_id}.rrd"
            if row.episode_id not in self.payloads:
                dest.with_name(dest.name + ".part").write_bytes(b"half")
                dest.with_name(dest.name + ".part.corrupt-0").write_bytes(b"bad")
                failed(row, ConnectionError("the bucket hung up"))
                continue
            dest.write_bytes(self.payloads[row.episode_id])
            landed(DownloadedEpisode(dest, row))


def test_the_command_takes_its_dataset_as_a_subcommand_and_refuses_one_that_cannot_ingest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Its own flags before the dataset, the dataset's (as dataforge-download takes them) after; another dataforge dataset is
    refused naming what it lacks; no dataset at all is refused too."""
    episodes: Path = tmp_path / "episodes.txt"
    episodes.write_text("ep_b\nep_c\n")
    config: Config = cli(["--catalog-url", "u", "--processes", "4", "gsi-robocap", "--sequences", "ep_a", "--episodes-file", str(episodes), "--download-jobs", "8"])
    assert (config.processes, config.episodes()) == (4, ["ep_a", "ep_b", "ep_c"])
    assert isinstance(config.dataset, GsiRobocapConfig) and config.dataset.download_jobs == 8
    assert "ep_b" not in repr(config), "the run record holds the episodes file's path, not its ids"
    with pytest.raises(SystemExit):
        cli(["--catalog-url", "u", "euroc"])
    assert "dataforge-ingest cannot take euroc: it lacks a manifest of its episodes" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="takes its dataset after its own flags"):
        cli(["--catalog-url", "u"]).episodes()


def test_publish_copies_once_world_readable_and_leaves_no_temp_file(tmp_path: Path) -> None:
    staged: Path = tmp_path / "staged.rrd"
    staged.write_bytes(b"layer")
    target: Path = tmp_path / "out/base/x.rrd"
    publish(staged, target)
    assert target.read_bytes() == b"layer" and target.stat().st_mode & 0o777 == 0o644
    assert [path.name for path in target.parent.iterdir()] == ["x.rrd"]


def test_a_second_writer_never_replaces_a_published_layer(tmp_path: Path) -> None:
    """Two runs publishing the same layer: the first one's file (its inode and bytes) stays, the second one fails."""
    first, second = tmp_path / "first.rrd", tmp_path / "second.rrd"
    first.write_bytes(b"winner")
    second.write_bytes(b"loser")
    target: Path = tmp_path / "out/pose/x.rrd"
    publish(first, target)
    inode: int = target.stat().st_ino
    with pytest.raises(FileExistsError, match="published by another run"):
        publish(second, target)
    assert (target.stat().st_ino, target.read_bytes()) == (inode, b"winner")
    assert [path.name for path in target.parent.iterdir()] == ["x.rrd"], "no temp file is left"


class FakeRegistrar:
    """Records each batch's files by layer, the blueprint publications and the final call; ``blueprint_error`` fails the first
    publication."""

    def __init__(self, blueprint_error: Exception | None = None) -> None:
        self.batches: list[dict[str, list[Path]]] = []
        self.blueprints: int = 0
        self.blueprint_error: Exception | None = blueprint_error
        self.finished: list[int] = []

    def register(self, files_by_layer: dict[str, list[Path]]) -> None:
        assert all(path.is_file() for files in files_by_layer.values() for path in files), "a batch registers published files only"
        self.batches.append(files_by_layer)

    def publish_blueprints(self) -> None:
        self.blueprints += 1
        if self.blueprint_error is not None:
            raise self.blueprint_error

    def finish(self, segments: int) -> None:
        self.finished.append(segments)


def fake_fit(identity: SequenceIdentity, pose: Path, target: Path) -> ConvertRecord:
    """Stands in for the SOMA-X fit: the hand_mesh layer is a copy of the staged pose layer."""
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pose, target)
    return ConvertRecord(
        dataset="gsi-robocap", recording_id=identity.recording_id, converter_version="test", started_at="", stage_s={}, total_s=0.0, capture_s=None,
        layer_bytes={paths.HAND_MESH_LAYER: target.stat().st_size}, host="test", skipped=False,
    )  # fmt: skip


def manifest_row(episode: str, data: bytes) -> ManifestRow:
    return ManifestRow(episode, f"RoboCap-10k/episodes/{episode}.rrd", len(data), hashlib.sha256(data).hexdigest(), 0.1, "Picks up a cup.", "shard-0000", 7)


def test_each_episode_goes_through_alone_and_a_bad_one_fails_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The good episode's five layers reach the output root and register (base first, in one batch, blueprints once); the
    episode whose download fails and the one whose bytes do not convert are recorded as failures, and RAM staging ends empty."""
    good: bytes = episode_rrd()
    rows: list[ManifestRow] = [manifest_row(EPISODE, good), manifest_row("ep_nodownload", b"x" * 10), manifest_row("ep_noconvert", b"not an rrd")]
    payloads: dict[str, bytes] = {EPISODE: good, "ep_noconvert": b"not an rrd"}
    output: Path = tmp_path / "out"
    staging: Path = tmp_path / "staging"
    (staging / "raw/episodes").mkdir(parents=True)
    neighbours: list[Path] = [staging / "raw/episodes" / name for name in ("ep_nodownload.rrd.part-other", "ep_nodownload_b.rrd.part")]
    for neighbour in neighbours:  # names a glob over the failed episode's id (ep_nodownload.rrd.part*) would have matched or come near
        neighbour.write_bytes(b"not this episode's")
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(output))
    forkserver.start(PRELOAD)
    registrar: FakeRegistrar = FakeRegistrar()
    config: Config = Config(catalog_url="unused", processes=2, staging_budget_gb=1.0)
    started: float = time.perf_counter()
    with (
        ProcessPoolExecutor(
            2, mp_context=get_context("forkserver"), initializer=start_worker,
            initargs=(GsiRobocapConfig(root=staging / "raw"), None),
        ) as convert_pool,
        ThreadPoolExecutor(1) as fits,
    ):  # fmt: skip

        def fit(identity: SequenceIdentity, pose: Path, target: Path) -> Future[ConvertRecord]:
            return fits.submit(fake_fit, identity, pose, target)

        pipeline: Pipeline = Pipeline(
            config, download=FakeDownload(payloads), convert_pool=convert_pool, fit=fit, registrar=registrar, output_root=output, staging=staging,
            clock=lambda: time.perf_counter() - started,
        )  # fmt: skip
        failed: list[str] = pipeline.run(rows)

    assert sorted(failed) == ["gsi-robocap__ep_noconvert", "gsi-robocap__ep_nodownload"]
    recording: str = f"gsi-robocap__{EPISODE}"
    for layer in ("base", "pose", "projections", "actions", "hand_mesh"):
        assert (output / layer / f"{recording}.rrd").stat().st_mode & 0o777 == 0o644
    [batch] = registrar.batches
    assert list(batch) == ["base", "pose", "projections", "actions", "hand_mesh"], "base registers first"
    assert batch["base"] == [output / "base" / f"{recording}.rrd"]
    assert (registrar.blueprints, registrar.finished) == (1, [1]), "blueprints once, after the first batch; their check at the end"
    records: dict[str, IngestRecord] = {record.recording_id: record for record in load_records(output / "timing/ingest.jsonl", IngestRecord)}
    assert records[recording].error is None and set(records[recording].spans_s) == {"download", "convert", "publish", "fit", "register"}
    assert (records["gsi-robocap__ep_nodownload"].failed_stage, records["gsi-robocap__ep_noconvert"].failed_stage) == ("download", "convert")
    converts: list[ConvertRecord] = load_records(output / "timing/convert.jsonl", ConvertRecord)
    assert sorted(record.recording_id for record in converts) == ["gsi-robocap__ep_noconvert", recording]
    assert sorted(path for path in staging.rglob("*") if path.is_file()) == neighbours, "every raw episode and staged layer left RAM, nothing else"
    assert pipeline.budget.held == 0


def test_an_episode_whose_layers_exist_is_not_downloaded_and_registers_as_it_is(tmp_path: Path) -> None:
    output: Path = tmp_path / "out"
    identity: SequenceIdentity = SequenceIdentity("gsi-robocap", (EPISODE,))
    for layer in ("base", "pose", "projections", "actions", "hand_mesh"):
        target: Path = paths.rrd_path(output, layer=layer, identity=identity)
        target.parent.mkdir(parents=True)
        target.write_bytes(b"done")

    def fit(identity: SequenceIdentity, pose: Path, target: Path) -> Future[ConvertRecord]:
        raise AssertionError("fitted again")

    registrar: FakeRegistrar = FakeRegistrar()
    with ThreadPoolExecutor(1) as unused:
        pipeline: Pipeline = Pipeline(
            Config(catalog_url="unused"), download=FakeDownload({}), convert_pool=unused, fit=fit, registrar=registrar, output_root=output, staging=tmp_path / "staging",
            clock=time.perf_counter,
        )  # fmt: skip
        assert pipeline.run([manifest_row(EPISODE, b"done")]) == []
    assert registrar.batches[0]["hand_mesh"] == [output / "hand_mesh" / f"gsi-robocap__{EPISODE}.rrd"]


def test_a_rerun_fits_the_published_pose_and_converts_only_the_missing_layers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pose layer is published, the other layers are not: the worker writes base, projections and actions only, the pose stays
    the published file, and the hand_mesh is fitted from that file, never from a pose this run generated."""
    good: bytes = episode_rrd()
    output: Path = tmp_path / "out"
    staging: Path = tmp_path / "staging"
    (staging / "raw").mkdir(parents=True)
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(output))
    recording: str = f"gsi-robocap__{EPISODE}"
    published_pose: Path = output / "pose" / f"{recording}.rrd"
    published_pose.parent.mkdir(parents=True)
    published_pose.write_bytes(b"the published pose, not what this converter would write")
    forkserver.start(PRELOAD)
    registrar: FakeRegistrar = FakeRegistrar()
    started: float = time.perf_counter()
    with (
        ProcessPoolExecutor(1, mp_context=get_context("forkserver"), initializer=start_worker, initargs=(GsiRobocapConfig(root=staging / "raw"), None)) as convert_pool,
        ThreadPoolExecutor(1) as fits,
    ):

        def fit(identity: SequenceIdentity, pose: Path, target: Path) -> Future[ConvertRecord]:
            return fits.submit(fake_fit, identity, pose, target)

        pipeline: Pipeline = Pipeline(
            Config(catalog_url="unused", processes=1), download=FakeDownload({EPISODE: good}), convert_pool=convert_pool, fit=fit, registrar=registrar,
            output_root=output, staging=staging, clock=lambda: time.perf_counter() - started,
        )  # fmt: skip
        assert pipeline.run([manifest_row(EPISODE, good)]) == []
    assert published_pose.read_bytes() == (output / "hand_mesh" / f"{recording}.rrd").read_bytes(), "the mesh is fitted from the published pose"
    [convert] = load_records(output / "timing/convert.jsonl", ConvertRecord)
    assert sorted(convert.layer_bytes) == ["actions", "base", "projections"], "only the missing layers are converted"
    assert registrar.batches[0]["pose"] == [published_pose]


def test_a_failed_first_blueprint_publication_fails_no_registered_episode(tmp_path: Path) -> None:
    """The batch registered; the blueprints' first publication fails: the episodes stay registered, the run goes on to the end's
    check (which publishes them again), and only that check's outcome decides the blueprints."""
    output: Path = tmp_path / "out"
    rows: list[ManifestRow] = []
    for episode in ("ep_a", "ep_b"):
        identity: SequenceIdentity = SequenceIdentity("gsi-robocap", (episode,))
        for layer in ("base", "pose", "projections", "actions", "hand_mesh"):
            target: Path = paths.rrd_path(output, layer=layer, identity=identity)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"done")
        rows.append(manifest_row(episode, b"done"))
    registrar: FakeRegistrar = FakeRegistrar(blueprint_error=ConnectionError("the catalog hung up"))
    with ThreadPoolExecutor(1) as unused:
        pipeline: Pipeline = Pipeline(
            Config(catalog_url="unused", register_batch=1), download=FakeDownload({}), convert_pool=unused, fit=fake_fit_future, registrar=registrar,
            output_root=output, staging=tmp_path / "staging", clock=time.perf_counter,
        )  # fmt: skip
        assert pipeline.run(rows) == []
    assert (len(registrar.batches), registrar.blueprints, registrar.finished) == (2, 1, [2]), "published once, after the first batch"
    assert [record.error for record in load_records(output / "timing/ingest.jsonl", IngestRecord)] == [None, None]
    assert pipeline.first_blueprints is not None and pipeline.blueprint_span is not None


def fake_fit_future(identity: SequenceIdentity, pose: Path, target: Path) -> Future[ConvertRecord]:
    raise AssertionError("fitted again")


def test_fit_only_episodes_are_admitted_by_the_staging_budget(tmp_path: Path) -> None:
    """Every CPU layer is published, the meshes are not: each fit-only episode holds its staged mesh's budget until the mesh is
    published, so with room for one only one fits at a time (three fit threads would otherwise fill RAM at once)."""
    output: Path = tmp_path / "out"
    rows: list[ManifestRow] = []
    for episode in ("ep_a", "ep_b", "ep_c"):
        identity: SequenceIdentity = SequenceIdentity("gsi-robocap", (episode,))
        for layer in ("base", "pose", "projections", "actions"):
            target: Path = paths.rrd_path(output, layer=layer, identity=identity)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"done")
        rows.append(manifest_row(episode, b"r" * 1000))  # budgets 100 bytes each (MESH_BYTES_PER_RAW_BYTE)
    lock: threading.Lock = threading.Lock()
    running: list[int] = [0, 0]  # now, most at once

    def slow_fit(identity: SequenceIdentity, pose: Path, target: Path) -> ConvertRecord:
        with lock:
            running[0] += 1
            running[1] = max(running)
        time.sleep(0.1)
        with lock:
            running[0] -= 1
        return fake_fit(identity, pose, target)

    with ThreadPoolExecutor(3) as fits, ThreadPoolExecutor(1) as unused:
        pipeline: Pipeline = Pipeline(
            Config(catalog_url="unused", staging_budget_gb=150e-9), download=FakeDownload({}), convert_pool=unused,
            fit=lambda identity, pose, target: fits.submit(slow_fit, identity, pose, target), registrar=FakeRegistrar(), output_root=output,
            staging=tmp_path / "staging", clock=time.perf_counter,
        )  # fmt: skip
        assert pipeline.run(rows) == []
    assert running[1] == 1 and pipeline.budget.peak == 100, "one staged mesh at a time"
    assert all((output / "hand_mesh" / f"gsi-robocap__{episode}.rrd").is_file() for episode in ("ep_a", "ep_b", "ep_c"))


def test_a_timing_record_that_cannot_be_written_fails_the_run_even_after_the_last_event(tmp_path: Path) -> None:
    """The episode's ingest.jsonl record is the last append, queued as its batch registers: its failure reaches ``run``."""
    output: Path = tmp_path / "out"
    identity: SequenceIdentity = SequenceIdentity("gsi-robocap", (EPISODE,))
    for layer in ("base", "pose", "projections", "actions", "hand_mesh"):
        target: Path = paths.rrd_path(output, layer=layer, identity=identity)
        target.parent.mkdir(parents=True)
        target.write_bytes(b"done")
    (output / "timing").write_text("a file where the timing directory goes")

    def fit(identity: SequenceIdentity, pose: Path, target: Path) -> Future[ConvertRecord]:
        raise AssertionError("fitted again")

    with ThreadPoolExecutor(1) as unused:
        pipeline: Pipeline = Pipeline(
            Config(catalog_url="unused"), download=FakeDownload({}), convert_pool=unused, fit=fit, registrar=FakeRegistrar(), output_root=output,
            staging=tmp_path / "staging", clock=time.perf_counter,
        )  # fmt: skip
        with pytest.raises(FileExistsError):
            pipeline.run([manifest_row(EPISODE, b"done")])


class ActiveAndHeldBack:
    """The episodes without bytes fail at once; each admitted one transfers on its own thread for a while (an active
    transfer), the next waits for admission meanwhile (held back by the budget). Like the transport, it returns only once no
    transfer writes any more."""

    def __init__(self, payloads: dict[str, bytes]) -> None:
        self.payloads: dict[str, bytes] = payloads
        self.written: list[str] = []
        self.transfers: list[threading.Thread] = []

    def __call__(
        self,
        rows: list[ManifestRow],
        dest_dir: Path,
        *,
        admit: Callable[[ManifestRow], bool],
        landed: Callable[[DownloadedEpisode], None],
        failed: Callable[[ManifestRow, Exception], None],
    ) -> None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        try:
            for row in rows:
                if row.episode_id not in self.payloads:
                    failed(row, ConnectionError("the bucket hung up"))
                    continue
                while not admit(row):
                    time.sleep(0.01)
                self.transfers.append(threading.Thread(target=self.transfer, args=(row, dest_dir / f"{row.episode_id}.rrd", landed)))
                self.transfers[-1].start()
        finally:
            for transfer in self.transfers:
                transfer.join()

    def transfer(self, row: ManifestRow, dest: Path, landed: Callable[[DownloadedEpisode], None]) -> None:
        time.sleep(0.5)
        dest.write_bytes(self.payloads[row.episode_id])
        self.written.append(row.episode_id)
        with contextlib.suppress(PipelineClosed):
            landed(DownloadedEpisode(dest, row))


def test_an_error_mid_run_stops_the_downloader_before_run_returns(tmp_path: Path) -> None:
    """A timing record that cannot be written ends the run while one transfer is active and another is held back by the budget:
    run raises only once the downloader has stopped (the active transfer finished, the held one never started)."""
    output: Path = tmp_path / "out"
    output.mkdir()
    (output / "timing").write_text("a file where the timing directory goes")
    download: ActiveAndHeldBack = ActiveAndHeldBack({"ep_active": b"a" * 1000, "ep_held": b"h" * 500})
    rows: list[ManifestRow] = [manifest_row("ep_fails", b"f" * 3000), manifest_row("ep_active", b"a" * 1000), manifest_row("ep_held", b"h" * 500)]
    with ThreadPoolExecutor(1) as converts:
        pipeline: Pipeline = Pipeline(
            Config(catalog_url="unused", staging_budget_gb=1e-6), download=download, convert_pool=converts, fit=fake_fit_future,
            registrar=FakeRegistrar(), output_root=output, staging=tmp_path / "staging", clock=time.perf_counter,
        )  # fmt: skip
        with pytest.raises(FileExistsError):
            pipeline.run(rows)
    assert download.written == ["ep_active"], "the held-back episode never started"
    assert not any(transfer.is_alive() for transfer in download.transfers), "no transfer still writes once run returns"


def fail_to_start(*_: object) -> None:
    """A worker set-up that fails, as a missing model or an unusable GPU would."""
    raise RuntimeError("no such model")


def test_workers_that_cannot_start_stop_the_run(tmp_path: Path) -> None:
    """The convert workers' set-up fails: the run stops with that error, instead of failing every episode at its convert."""
    good: bytes = episode_rrd()
    forkserver.start(PRELOAD)
    workers: forkserver.RestartingPool = forkserver.RestartingPool(1, partial(ProcessPoolExecutor, 1, mp_context=get_context("forkserver"), initializer=fail_to_start))
    started: float = time.perf_counter()
    with workers, ThreadPoolExecutor(1) as fits:
        pipeline: Pipeline = Pipeline(
            Config(catalog_url="unused", processes=1), download=FakeDownload({EPISODE: good}), convert_pool=workers,
            fit=lambda identity, pose, target: fits.submit(fake_fit, identity, pose, target), registrar=FakeRegistrar(), output_root=tmp_path / "out",
            staging=tmp_path / "staging", clock=lambda: time.perf_counter() - started, startup={"convert": [workers.submit(ingest_worker.ready)]},
        )  # fmt: skip
        with pytest.raises(RuntimeError, match=r"the convert workers failed to start \(BrokenProcessPool"):
            pipeline.run([manifest_row(EPISODE, good)])


def convert_or_exit(identity: SequenceIdentity, episode: DownloadedEpisode, targets: dict[str, Path], version: str) -> ConvertRecord:
    """``ingest_worker.convert``, except that the worker converting ``CRASH`` dies (as a segfault in a decoder would)."""
    if episode.episode_id == CRASH:
        os._exit(1)
    return ingest_worker.convert(identity, episode, targets, version)


class CrashingConverts(Executor):
    """The convert pool, running ``convert_or_exit`` in place of ``ingest_worker.convert``."""

    def __init__(self, pool: forkserver.RestartingPool) -> None:
        self.pool: forkserver.RestartingPool = pool

    def submit[**P, T](self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Future[T]:
        assert fn is ingest_worker.convert and not kwargs
        return self.pool.submit(convert_or_exit, *args)  # pyrefly: ignore[bad-return, bad-argument-type]  # convert_or_exit stands in for fn


def test_a_convert_worker_that_dies_fails_only_its_episode_and_the_next_episode_converts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One worker: the crashing episode (largest, so first) takes it down; the good episode, queued behind it, converts on the
    replacement worker and goes through to registration."""
    good: bytes = episode_rrd()
    crash: bytes = b"c" * (len(good) + 1)
    rows: list[ManifestRow] = [manifest_row(EPISODE, good), manifest_row(CRASH, crash)]
    output: Path = tmp_path / "out"
    staging: Path = tmp_path / "staging"
    (staging / "raw").mkdir(parents=True)
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(output))
    forkserver.start(PRELOAD)
    registrar: FakeRegistrar = FakeRegistrar()
    workers: forkserver.RestartingPool = forkserver.RestartingPool(
        1,
        partial(
            ProcessPoolExecutor, 1, mp_context=get_context("forkserver"), initializer=start_worker,
            initargs=(GsiRobocapConfig(root=staging / "raw"), None),
        ),  # fmt: skip
    )
    started: float = time.perf_counter()
    with workers, ThreadPoolExecutor(1) as fits:

        def fit(identity: SequenceIdentity, pose: Path, target: Path) -> Future[ConvertRecord]:
            return fits.submit(fake_fit, identity, pose, target)

        pipeline: Pipeline = Pipeline(
            Config(catalog_url="unused", processes=1), download=FakeDownload({EPISODE: good, CRASH: crash}), convert_pool=CrashingConverts(workers),
            fit=fit, registrar=registrar, output_root=output, staging=staging, clock=lambda: time.perf_counter() - started,
        )  # fmt: skip
        failed: list[str] = pipeline.run(rows)
        assert workers.restarts == 1

    assert failed == [f"gsi-robocap__{CRASH}"]
    records: dict[str, IngestRecord] = {record.recording_id: record for record in load_records(output / "timing/ingest.jsonl", IngestRecord)}
    crashed: IngestRecord = records[f"gsi-robocap__{CRASH}"]
    assert crashed.failed_stage == "convert" and crashed.error is not None and crashed.error.startswith("BrokenProcessPool")
    assert records[f"gsi-robocap__{EPISODE}"].error is None
    [batch] = registrar.batches
    assert batch["hand_mesh"] == [output / "hand_mesh" / f"gsi-robocap__{EPISODE}.rrd"]
    assert [path for path in staging.rglob("*") if path.is_file()] == [], "the crashed episode's raw bytes left RAM too"
    assert pipeline.budget.held == 0
