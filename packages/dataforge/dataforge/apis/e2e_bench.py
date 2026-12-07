"""``dataforge-e2e-bench``: time GSI RoboCap-10k's whole ingest (download -> convert -> SOMA-X -> register) as one wall clock.

Each stage runs as the pixi task a person runs (``dataforge-download``, ``dataforge-convert``, ``dataforge-soma-x``,
``dataforge-register``), one after the other, with fresh raw and output roots under ``--work-root/<run>/``, so every run
downloads again, the manifest included (a fresh, empty manifest cache per run: ``DATAFORGE_MANIFEST_CACHE_DIR``). ``--mode ingest`` times the one-command pipeline (``dataforge-ingest``) instead, as the single stage
``ingest``; its own stage spans and start-up steps go into the record (``ingest``). Register goes into a throwaway catalog server the bench starts (a ``rerun-tmp-*`` user unit) and stops.
A ``bench_resources.ResourceSampler`` samples CPU, memory, the process tree, NFS, the NIC, the local disk and the GPU
(SM, NVENC, NVDEC) every ``--interval-s`` into ``<run>/samples.jsonl``; the run record, ``<run>/record.json``, holds the
wall clock of the whole pipeline and of each stage, each stage's resource summary and the verification.

Verification, after the timed pipeline: every episode has a file in every layer, ``dataforge-check-paths`` passes, the
catalog lists every segment with every layer and both default blueprints, and no convert or SOMA-X timing record holds an
error. The record keeps each layer's chunk count, bytes and schema hashes from the catalog manifest, so a speed change that
drops data shows up as a diff against an earlier record.

Clean timing (``--gpu-lock``, ``--freeze-units``): the bench takes the GPU lock file for the whole run and freezes the named
user units for the timed pipeline only, thawing them on every exit path.
"""

from __future__ import annotations

import fcntl
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from socket import gethostname
from statistics import median
from typing import Any, Literal

from rerun.catalog import CatalogClient, DatasetEntry
from serde import serde
from serde.json import to_json

from dataforge.bench_resources import ResourceSample, ResourceSampler, StageResources, summarise
from dataforge.datasets.gsi_robocap import GsiRobocapConfig, GsiRobocapDataset
from dataforge.identity import SequenceIdentity
from dataforge.timing import ConvertRecord, IngestRecord, IngestRunRecord, load_records

WORKSPACE: Path = Path(__file__).resolve().parents[4]
"""The pixi workspace root (``pixi.toml``)."""
LAYERS: tuple[str, ...] = GsiRobocapDataset.layers
"""GSI RoboCap-10k's layers: every episode must have each one, on disk and in the catalog."""
CATALOG_NAME: str = f"dataforge-{GsiRobocapConfig.command}"
"""The catalog dataset both paths register into (``dataforge-register`` and ``dataforge-ingest`` defaults)."""


@dataclass
class Config:
    """Run GSI RoboCap-10k's ingest end to end on an episode list, timed, sampled and verified."""

    episodes: Path
    """Text file of GSI episode ids, one per line."""
    mode: Literal["stages", "ingest"] = "stages"
    """``stages``: the four verbs one after the other; ``ingest``: ``dataforge-ingest``, the overlapped pipeline in one command."""
    ingest_args: tuple[str, ...] = ()
    """Extra flags of ``dataforge-ingest`` itself (``--mode ingest``), e.g. ``--processes 16``, which go before its dataset
    subcommand (``gsi-robocap --episodes-file <episodes> --download-jobs <download_jobs>``); its defaults otherwise."""
    dataset_args: tuple[str, ...] = ()
    """Extra flags of the ``gsi-robocap`` subcommand in both modes (``dataforge-download`` and ``dataforge-ingest``), e.g.
    ``--url http://127.0.0.1:<port>`` for a proxy that throttles the bucket."""
    work_root: Path = Path("/mnt/nas/ssd-8tb/scratch/e2e-ingest/runs")
    """Each run gets ``<work_root>/<run>/{raw,rrd}`` (fresh), its logs, samples and record."""
    run_name: str | None = None
    """Run directory name; a UTC stamp by default. An existing directory is refused."""
    convert_processes: int = 8
    """``dataforge-convert --processes``."""
    download_jobs: int = 32
    """``gsi-robocap --download-jobs``, for ``dataforge-download`` and ``dataforge-ingest`` alike."""
    device: str = "gpu"
    """``dataforge-soma-x --device``."""
    interval_s: float = 0.5
    """Resource sampling interval."""
    catalog_binary: Path = Path.home() / ".pixi/envs/rerun-canonical/bin/rerun-canonical"
    """Server binary of the throwaway catalog (the fleet's ``rerun-canonical``, as the standing catalogs run)."""
    catalog_ports: tuple[int, int] = (51300, 51399)
    """First and last port tried for the throwaway catalog."""
    gpu_lock: Path | None = None
    """Lock file taken (``flock -x``) for the whole run, e.g. ``/tmp/gpu-5090.lock``."""
    freeze_units: tuple[str, ...] = ()
    """User units frozen during the timed pipeline and thawed after (e.g. ``ark-depth-migrate.service``)."""
    profile: bool = False
    """Run every stage under ``py-spy record --nonblocking --idle --threads --subprocesses`` (raw collapsed stacks)."""
    py_spy: Path | None = None
    """py-spy binary (``pixi exec --spec py-spy -- sh -c 'command -v py-spy'``); needed with ``--profile``."""
    py_spy_rate: int = 100
    """py-spy samples per second."""
    keep_layers: bool = False
    """Keep the run's layer files; by default they are deleted after verification (timing records, logs and record stay)."""
    nas_host: str | None = "pablos-4800gt"
    """ssh host whose load average goes beside the numbers; None skips it."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class StageRun:
    """One stage's command and outcome."""

    name: str
    command: list[str]
    started_s: float
    """Offset from the start of the timed pipeline."""
    wall_s: float
    exit_code: int
    log: str
    resources: StageResources
    profile: str | None
    """py-spy raw collapsed stacks, when profiled."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class LayerCensus:
    """One layer as the catalog manifest lists it."""

    segments: int
    chunks: int
    size_bytes: int
    schema_sha256: list[str]
    """Distinct schema hashes across the layer's segments, sorted."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Verification:
    """What the bench checked after the pipeline."""

    ok: bool
    segments_expected: int
    segments_registered: int
    files_missing: list[str]
    """``<layer>/<recording id>`` with no file."""
    catalog_missing: list[str]
    """``<layer>/<recording id>`` the catalog does not list."""
    check_paths_ok: bool
    blueprints_ok: bool
    """Both default blueprints (segment and table) are set."""
    errors: list[str]
    """Convert and SOMA-X timing records with an error, and stages that exited non-zero."""
    layers: dict[str, LayerCensus]


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class TimingSummary:
    """Per-episode records a stage wrote (``timing/<stage>.jsonl``)."""

    records: int
    total_s_median: float | None
    total_s_max: float | None
    stage_s_sum: dict[str, float]
    """Each named stage summed over the episodes (worker seconds, not wall)."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class E2eRecord:
    """One end-to-end run."""

    run: str
    started_at: str
    """ISO UTC start of the bench (before the GPU lock wait)."""
    pipeline_started_at: str
    """ISO UTC start of the timed pipeline (the first stage)."""
    host: str
    git_commit: str
    git_dirty: bool
    episodes: int
    config: str
    """The bench config as tyro shows it."""
    e2e_wall_s: float
    """First stage start to last stage end."""
    stages: list[StageRun]
    """The timed pipeline."""
    outside: list[StageRun]
    """Untimed steps: catalog start, verification."""
    raw_bytes: int
    """Episode bytes downloaded (sum of the episode files after download)."""
    layer_bytes: dict[str, int]
    """Bytes per output layer on disk."""
    timing: dict[str, TimingSummary]
    load_before: str
    load_after: str
    nas_load_before: str | None
    nas_load_after: str | None
    frozen_units: list[str]
    thawed_ok: bool
    """Every frozen unit reports FreezerState=running afterwards."""
    gpu_lock_wait_s: float | None
    verification: Verification
    mode: str = "stages"
    """``Config.mode``."""
    ingest: IngestRunRecord | None = None
    """``dataforge-ingest``'s own run record (``--mode ingest``): its stage spans and start-up steps."""


def nas_load(host: str | None) -> str | None:
    """The NAS's /proc/loadavg over ssh; None when it does not answer in 5 s."""
    if host is None:
        return None
    result: subprocess.CompletedProcess[str] = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, "cat /proc/loadavg"], capture_output=True, text=True, timeout=15, check=False
    )
    return result.stdout.strip() or None


@dataclass(frozen=True, slots=True)
class PixiTask:
    """A task as the workspace manifest defines it."""

    cmd: str
    cwd: Path
    """Absolute working directory."""
    env: dict[str, str]


def task_definition(task: str) -> PixiTask:
    """A pixi task's ``cmd``, ``cwd`` and ``env`` from the workspace manifest (the first feature that defines it)."""
    manifest: dict[str, Any] = tomllib.loads((WORKSPACE / "pixi.toml").read_text())
    for feature in manifest.get("feature", {}).values():
        found: dict[str, Any] | None = feature.get("tasks", {}).get(task)
        if found is not None:
            return PixiTask(cmd=found["cmd"], cwd=WORKSPACE / found.get("cwd", "."), env=dict(found.get("env", {})))
    raise KeyError(f"no pixi task {task} in {WORKSPACE / 'pixi.toml'}")


def stage_command(config: Config, environment: str, task: str, arguments: list[str], profile_path: Path) -> list[str]:
    """``pixi run`` of the task; with ``--profile`` the task's own command under py-spy inside the same environment (py-spy
    needs a Python root process; the task's ``depends-on`` is run beforehand by ``prepare``)."""
    if not config.profile:
        return ["pixi", "run", "--frozen", "-e", environment, task, *arguments]
    if config.py_spy is None:
        raise ValueError("--profile needs --py-spy")
    definition: PixiTask = task_definition(task)
    return [
        "pixi", "run", "--frozen", "-e", environment, "--",
        "env", "-C", str(definition.cwd), *(f"{key}={value}" for key, value in definition.env.items()),
        str(config.py_spy), "record", "--nonblocking", "--idle", "--threads", "--subprocesses", "--rate", str(config.py_spy_rate),
        "--format", "raw", "--output", str(profile_path), "--",
        *shlex.split(definition.cmd), *arguments,
    ]  # fmt: skip


@contextmanager
def throwaway_catalog(config: Config) -> Iterator[str]:
    """Start a ``rerun-tmp-e2e-ingest-<port>`` catalog unit, yield its URL, stop it by unit name on exit."""
    port: int | None = None
    for candidate in range(config.catalog_ports[0], config.catalog_ports[1] + 1):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", candidate)) != 0:
                port = candidate
                break
    if port is None:
        raise RuntimeError(f"no free port in {config.catalog_ports}")
    unit: str = f"rerun-tmp-e2e-ingest-{port}"
    session: str = os.environ.get("CLAUDE_CODE_SESSION_ID", "")  # the fleet's session-end hook stops the rerun-tmp-* units its session tagged
    subprocess.run(
        [
            "systemd-run", "--user", "--collect", "--unit", unit, f"--setenv=CLAUDE_CODE_SESSION_ID={session}",
            "-p", "MemoryMax=16G", "-p", "MemorySwapMax=0", "-p", "LimitNOFILE=524288",
            str(config.catalog_binary), "server", "--host", "127.0.0.1", "--port", str(port),
        ],
        check=True,
    )  # fmt: skip
    url: str = f"rerun+http://127.0.0.1:{port}"
    try:
        deadline: float = time.perf_counter() + 60.0
        while True:
            try:
                CatalogClient(url).dataset_names()
                break
            except Exception:  # noqa: BLE001 — the server is still starting; give up at the deadline
                if time.perf_counter() > deadline:
                    raise
                time.sleep(0.2)
        yield url
    finally:
        subprocess.run(["systemctl", "--user", "stop", unit], check=False)


@contextmanager
def frozen(units: tuple[str, ...]) -> Iterator[list[str]]:
    """Freeze the units for the block; thaw them on every exit path, SIGTERM included."""
    previous = signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    done: list[str] = []
    try:
        for unit in units:
            subprocess.run(["systemctl", "--user", "freeze", unit], check=True)
            done.append(unit)
        yield done
    finally:
        for unit in done:
            subprocess.run(["systemctl", "--user", "thaw", unit], check=False)
        signal.signal(signal.SIGTERM, previous)


def unit_running(unit: str) -> bool:
    """The unit's cgroup is not frozen."""
    state: str = subprocess.run(
        ["systemctl", "--user", "show", unit, "-p", "FreezerState", "--value"], capture_output=True, text=True, check=False
    ).stdout.strip()
    return state == "running"


def timing_summary(path: Path) -> TimingSummary:
    """The per-episode records of one stage's timing file."""
    records: list[ConvertRecord] = load_records(path, ConvertRecord) if path.is_file() else []
    stage_s: dict[str, float] = {}
    for record in records:
        for name, seconds in record.stage_s.items():
            stage_s[name] = stage_s.get(name, 0.0) + seconds
    totals: list[float] = [record.total_s for record in records]
    return TimingSummary(
        records=len(records),
        total_s_median=median(totals) if totals else None,
        total_s_max=max(totals) if totals else None,
        stage_s_sum=stage_s,
    )


def verify(rrd_root: Path, recording_ids: list[str], url: str, check_paths_ok: bool, errors: list[str]) -> Verification:
    """Files on disk, the catalog's segments and layers, its default blueprints, and the stages' error records."""
    files_missing: list[str] = [f"{layer}/{rid}" for layer in LAYERS for rid in recording_ids if not (rrd_root / layer / f"{rid}.rrd").is_file()]
    for stage in ("convert", "soma_x"):
        path: Path = rrd_root / "timing" / f"{stage}.jsonl"
        records: list[ConvertRecord] = load_records(path, ConvertRecord) if path.is_file() else []
        errors += [f"{stage} {record.recording_id}: {record.error}" for record in records if record.error is not None]
        if len(records) != len(recording_ids):
            errors.append(f"{stage}: {len(records)} timing records for {len(recording_ids)} episodes")
    entry: DatasetEntry = CatalogClient(url).get_dataset(CATALOG_NAME)
    rows: list[dict[str, Any]] = entry.segment_table().select("rerun_segment_id", "rerun_layer_names").to_arrow_table().to_pylist()
    registered: dict[str, set[str]] = {row["rerun_segment_id"]: set(row["rerun_layer_names"]) for row in rows}
    catalog_missing: list[str] = [f"{layer}/{rid}" for layer in LAYERS for rid in recording_ids if layer not in registered.get(rid, set())]
    manifest: list[dict[str, Any]] = (
        entry.manifest().select("rerun_layer_name", "rerun_num_chunks", "rerun_size_bytes", "rerun_schema_sha256").to_arrow_table().to_pylist()
    )
    layers: dict[str, LayerCensus] = {}
    for layer in sorted({row["rerun_layer_name"] for row in manifest}):
        mine: list[dict[str, Any]] = [row for row in manifest if row["rerun_layer_name"] == layer]
        layers[layer] = LayerCensus(
            segments=len(mine),
            chunks=sum(row["rerun_num_chunks"] for row in mine),
            size_bytes=sum(row["rerun_size_bytes"] for row in mine),
            schema_sha256=sorted({bytes(row["rerun_schema_sha256"]).hex() for row in mine}),
        )
    blueprints_ok: bool = entry.default_blueprint() is not None and entry.default_segment_table_blueprint() is not None
    ok: bool = not files_missing and not catalog_missing and check_paths_ok and blueprints_ok and not errors and set(registered) == set(recording_ids)
    return Verification(
        ok=ok,
        segments_expected=len(recording_ids),
        segments_registered=len(registered),
        files_missing=files_missing,
        catalog_missing=catalog_missing,
        check_paths_ok=check_paths_ok,
        blueprints_ok=blueprints_ok,
        errors=errors,
        layers=layers,
    )


def main(config: Config) -> None:
    """Run, sample and verify the pipeline; write ``<run>/record.json``; exit 1 when verification fails."""
    episodes: list[str] = list(dict.fromkeys(line.strip() for line in config.episodes.read_text().splitlines() if line.strip()))
    recording_ids: list[str] = [SequenceIdentity(GsiRobocapConfig.command, (episode,)).recording_id for episode in episodes]
    started_at: str = datetime.now(UTC).isoformat()
    run: str = config.run_name or datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_dir: Path = config.work_root / run
    run_dir.mkdir(parents=True, exist_ok=False)
    raw_root: Path = run_dir / "raw"
    rrd_root: Path = run_dir / "rrd"
    (run_dir / "logs").mkdir()
    manifest_cache: Path = Path(tempfile.mkdtemp(prefix="dataforge-e2e-manifest-"))  # local disk; cold for every run
    env: dict[str, str] = {
        **os.environ, "DATAFORGE_RAW_ROOT": str(raw_root), "DATAFORGE_OUTPUT_ROOT": str(rrd_root), "DATAFORGE_MANIFEST_CACHE_DIR": str(manifest_cache),
    }  # fmt: skip
    commit: str = subprocess.run(["git", "-C", str(WORKSPACE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty: bool = bool(subprocess.run(["git", "-C", str(WORKSPACE), "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip())
    sampler: ResourceSampler = ResourceSampler(run_dir / "samples.jsonl", interval_s=config.interval_s)

    def run_stage(name: str, command: list[str], offset_s: float, cwd: Path = WORKSPACE) -> StageRun:
        log: Path = run_dir / "logs" / f"{name}.log"
        print(f"[{name}] {shlex.join(command)[:300]}", flush=True)
        sampler.stage = name
        first: int = len(sampler.samples)
        started: float = time.perf_counter()
        with log.open("w") as sink:
            exit_code: int = subprocess.run(command, cwd=cwd, env=env, stdout=sink, stderr=subprocess.STDOUT, check=False).returncode
        wall_s: float = time.perf_counter() - started
        sampler.stage = ""
        samples: list[ResourceSample] = sampler.samples[first:]
        print(f"[{name}] {wall_s:.1f} s, exit {exit_code}", flush=True)
        profile: Path = run_dir / "profiles" / f"{name}.txt"
        return StageRun(
            name=name, command=command, started_s=offset_s, wall_s=wall_s, exit_code=exit_code, log=str(log),
            resources=summarise(samples, config.interval_s), profile=str(profile) if profile.is_file() else None,
        )  # fmt: skip

    lock_wait_s: float | None = None
    lock_file = None
    if config.gpu_lock is not None:
        lock_file = config.gpu_lock.open("a")
        waited: float = time.perf_counter()
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        lock_wait_s = time.perf_counter() - waited
    if config.profile:
        (run_dir / "profiles").mkdir()
    sequences: list[str] = ["--sequences", *episodes]
    plan: list[tuple[str, str, str, list[str]]] = [
        ("download", "dataforge", "dataforge-download", ["gsi-robocap", "--download-jobs", str(config.download_jobs), *config.dataset_args, *sequences]),
        ("convert", "dataforge", "dataforge-convert", ["--processes", str(config.convert_processes), "gsi-robocap", *sequences]),
        ("soma_x", "dataforge-soma-x", "dataforge-soma-x", ["--dataset", "gsi-robocap", "--device", config.device, *sequences]),
    ] if config.mode == "stages" else []  # fmt: skip
    outside: list[StageRun] = []
    stages: list[StageRun] = []
    thawed_ok: bool = True
    raw_bytes: int = 0
    frozen_units: list[str] = []
    try:
        sampler.start()
        if config.profile:  # the profiled soma-x step runs its script directly, so its build dependency goes first
            outside.append(run_stage("prepare", ["pixi", "run", "--frozen", "-e", "dataforge-soma-x", "_somafit-build"], 0.0))
        catalog_started: float = time.perf_counter()
        with throwaway_catalog(config) as url:
            outside.append(
                StageRun(
                    name="catalog_start", command=[], started_s=0.0, wall_s=time.perf_counter() - catalog_started, exit_code=0, log="",
                    resources=summarise([], config.interval_s), profile=None,
                )  # fmt: skip
            )
            load_before: str = Path("/proc/loadavg").read_text().strip()
            nas_before: str | None = nas_load(config.nas_host)
            if config.mode == "stages":
                plan.append(("register", "dataforge", "dataforge-register", ["--catalog-url", url, "gsi-robocap"]))
            else:
                dataset_arguments: list[str] = [
                    "gsi-robocap", "--episodes-file", str(config.episodes.resolve()), "--download-jobs", str(config.download_jobs), *config.dataset_args,
                ]  # fmt: skip
                plan.append(("ingest", "dataforge-soma-x", "dataforge-ingest", ["--catalog-url", url, "--device", config.device, *config.ingest_args, *dataset_arguments]))
            with frozen(config.freeze_units) as frozen_units:
                pipeline_start: float = time.perf_counter()
                pipeline_started_at: str = datetime.now(UTC).isoformat()
                for name, environment, task, arguments in plan:
                    command: list[str] = stage_command(config, environment, task, arguments, run_dir / "profiles" / f"{name}.txt")
                    stages.append(run_stage(name, command, time.perf_counter() - pipeline_start))
                    if stages[-1].exit_code != 0:
                        break
                    if name == "download":  # convert deletes the raw episodes: count them now (100 stats, milliseconds)
                        raw_bytes = sum(path.stat().st_size for path in (raw_root / "robocap-10k" / "episodes").glob("*.rrd"))
                e2e_wall_s: float = time.perf_counter() - pipeline_start
            thawed_ok = all(unit_running(unit) for unit in frozen_units)
            load_after: str = Path("/proc/loadavg").read_text().strip()
            nas_after: str | None = nas_load(config.nas_host)
            check: StageRun = run_stage(
                "check_paths", ["pixi", "run", "--frozen", "-e", "dataforge", "dataforge-check-paths", "--root", str(rrd_root)], 0.0
            )
            outside.append(check)
            errors: list[str] = [f"stage {stage.name} exited {stage.exit_code}" for stage in stages if stage.exit_code != 0]
            if len(stages) < len(plan):
                errors.append(f"stopped after {stages[-1].name}")
            verification: Verification = verify(rrd_root, recording_ids, url, check.exit_code == 0, errors)
    finally:
        sampler.stop()
        shutil.rmtree(manifest_cache, ignore_errors=True)
        if lock_file is not None:
            lock_file.close()
    ingest_run: IngestRunRecord | None = None
    if config.mode == "ingest":  # the episodes never touch the raw root: their bytes are in the ingest's records
        ingest_records: Path = rrd_root / "timing" / "ingest.jsonl"
        raw_bytes = sum(record.raw_bytes for record in load_records(ingest_records, IngestRecord)) if ingest_records.is_file() else 0
        run_records: Path = rrd_root / "timing" / "ingest_run.jsonl"
        ingest_run = load_records(run_records, IngestRunRecord)[-1] if run_records.is_file() else None
    layer_bytes: dict[str, int] = {
        layer: sum(path.stat().st_size for path in (rrd_root / layer).glob("*.rrd")) for layer in LAYERS if (rrd_root / layer).is_dir()
    }
    record: E2eRecord = E2eRecord(
        run=run,
        started_at=started_at,
        pipeline_started_at=pipeline_started_at,
        host=gethostname(),
        git_commit=commit,
        git_dirty=dirty,
        episodes=len(episodes),
        config=repr(config),
        e2e_wall_s=e2e_wall_s,
        stages=stages,
        outside=outside,
        raw_bytes=raw_bytes,
        layer_bytes=layer_bytes,
        timing={stage: timing_summary(rrd_root / "timing" / f"{stage}.jsonl") for stage in ("convert", "soma_x")},
        load_before=load_before,
        load_after=load_after,
        nas_load_before=nas_before,
        nas_load_after=nas_after,
        frozen_units=frozen_units,
        thawed_ok=thawed_ok,
        gpu_lock_wait_s=lock_wait_s,
        verification=verification,
        mode=config.mode,
        ingest=ingest_run,
    )
    (run_dir / "record.json").write_text(to_json(record) + "\n")
    if not config.keep_layers:
        for layer in (*LAYERS, "blueprints"):
            shutil.rmtree(rrd_root / layer, ignore_errors=True)
    for directory in sorted((path for path in raw_root.rglob("*") if path.is_dir()), reverse=True) + [raw_root]:
        with suppress(OSError):
            directory.rmdir()  # convert deletes the episodes and the manifest; the empty tree goes too (a leftover file keeps it)
    print(
        f"e2e {len(episodes)} episodes: {e2e_wall_s:.1f} s ("
        + ", ".join(f"{stage.name} {stage.wall_s:.1f} s" for stage in stages)
        + f"); verification {'ok' if verification.ok else 'FAILED'}; record {run_dir / 'record.json'}"
    )
    if not verification.ok:
        sys.exit(1)
