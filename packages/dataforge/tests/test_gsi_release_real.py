"""The release worker on real GSI episodes (the final small tier, 2727b38ad): ranged reads into sparse files convert to the
layers ``dataforge-tier`` wrote from whole files, a unit runs end to end into a bucket, and the public bucket answers ranges as
the reader expects."""

import os
import random
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import rerun.chunk as rrc
from r2_fake import FakeR2
from simplecv.run_record import start_run
from test_gsi_range_source import KEY as EPISODE_KEY
from test_gsi_range_source import row_of, serve_ranges
from test_gsi_robocap import EPISODE, episode_rrd

from dataforge.apis.compare_layers import compare_layers
from dataforge.apis.gsi_release import COMMIT_ENVIRONMENT, UnitRunner, WorkerConfig, pinned_run, same_content
from dataforge.datasets.base import RUN_ENVIRONMENT
from dataforge.datasets.gsi_robocap import PUBLIC_URL, GsiRobocapConfig, GsiRobocapDataset, episode_identity
from dataforge.datasets.gsi_robocap_source import DownloadedEpisode, ManifestRow, manifest_rows
from dataforge.gsi.bucket import BucketWriter
from dataforge.gsi.range_source import Counters, RangeDownload, RangeReader, fetch_sparse
from dataforge.gsi.release import Unit, read_outcomes, read_parquet, unit_manifest_key

pytestmark = pytest.mark.integration

SMALL_TIER: Path = Path(os.environ.get("GSI_FINAL_SMALL_TIER", "/mnt/nas/ssd-8tb/datasets/dataforge-small/gsi-robocap-final-small"))
"""``dataforge-tier --tier small gsi-robocap`` at 2727b38ad: its layers and the raw episodes it kept."""
RAW: Path = SMALL_TIER / "raw/robocap-10k"
CPU_LAYERS: tuple[str, ...] = ("base", "pose", "projections", "actions")
DROPOUTS: tuple[str, ...] = ("ep_156f75c2238f9ff320b8635f", "ep_c0e54cc6da97bc5b49fc9f93")
"""Two of the tier's eight episodes with a SLAM dropout frame: NaN rig pose and hands on that frame."""
COMPARED: int = 50
SMALLEST: str = "ep_3f53fad503ec2d1fbe05c478"
"""The manifest's smallest episode (7.0 MB)."""


def needs_small_tier() -> None:
    if not (RAW / "manifest.parquet").is_file() or not (SMALL_TIER / "base").is_dir():
        pytest.skip(f"needs the final small tier's layers and raw episodes at {SMALL_TIER} (GSI_FINAL_SMALL_TIER)")


def stratified(rows: list[ManifestRow], count: int) -> list[ManifestRow]:
    """``count`` episodes: the dropout ones, and the rest evenly spaced over the tier's episodes sorted by size."""
    by_size: list[ManifestRow] = sorted((row for row in rows if row.episode_id not in DROPOUTS), key=lambda row: row.rrd_bytes)
    picks: list[int] = np.linspace(0, len(by_size) - 1, count - len(DROPOUTS)).round().astype(int).tolist()
    return [*(row for row in rows if row.episode_id in DROPOUTS), *(by_size[index] for index in picks)]


def poison_holes(path: Path, rng: random.Random) -> int:
    """Fill every hole of a sparse file with random bytes, so a read of a hole reads garbage instead of zeros; the bytes filled."""
    filled: int = 0
    with path.open("r+b") as stream:
        descriptor: int = stream.fileno()
        size: int = os.fstat(descriptor).st_size
        hole: int = os.lseek(descriptor, 0, os.SEEK_HOLE)
        while hole < size:
            try:
                data: int = os.lseek(descriptor, hole, os.SEEK_DATA)
            except OSError:  # ENXIO: a hole to the end of the file
                data = size
            for start in range(hole, data, 1 << 24):
                os.pwrite(descriptor, rng.randbytes(min(1 << 24, data - start)), start)
            filled += data - hole
            hole = os.lseek(descriptor, data, os.SEEK_HOLE) if data < size else size
    return filled


def without_run_record_and_name(src: Path, dst: Path) -> None:
    """A layer without its run record and recording name, the two things two runs of one converter write differently."""
    reader: rrc.RrdReader = rrc.RrdReader(src)

    def keep(chunk: rrc.Chunk) -> list[rrc.Chunk]:
        path: str = str(chunk.entity_path)
        if path.startswith("/__properties/run_"):
            return []
        batch: pa.RecordBatch = chunk.to_record_batch()
        if path == "/__properties" and "RecordingInfo:name" in batch.schema.names:
            batch = batch.remove_column(batch.schema.get_field_index("RecordingInfo:name"))
        return rrc.Chunk.from_record_batch(batch)

    reader.stream().flat_map(keep).write_rrd(dst, application_id=reader.recordings()[0].application_id, recording_id="compared")


def recording_name(path: Path) -> str:
    table: pa.Table = (
        rrc.RrdReader(path).store().stream().filter(content="/__properties").collect().reader(index=None, contents="/__properties").to_arrow_table()
    )
    return table.column(next(name for name in table.column_names if name.endswith("RecordingInfo:name")))[0].as_py()[0]


def test_sparse_episodes_convert_to_the_tiers_layers(tmp_path: Path) -> None:
    needs_small_tier()
    rows: list[ManifestRow] = stratified(manifest_rows(RAW / "manifest.parquet", [path.stem for path in (RAW / "episodes").glob("*.rrd")]), COMPARED)
    dataset: GsiRobocapDataset = GsiRobocapConfig(root=tmp_path / "raw").setup()
    rng: random.Random = random.Random(20261214)
    fetched: int = 0
    filled: int = 0
    differ: list[str] = []
    with serve_ranges(RAW.parent) as bucket:
        download: RangeDownload = RangeDownload(bucket.url, streams=8)
        landed: list[DownloadedEpisode] = []
        failures: list[tuple[str, Exception]] = []
        relative: list[ManifestRow] = [replace(row, rrd_key=f"{RAW.name}/episodes/{row.episode_id}.rrd") for row in rows]
        download(
            relative,
            tmp_path / "raw/episodes",
            admit=lambda _: True,
            landed=landed.append,
            failed=lambda row, error: failures.append((row.episode_id, error)),
        )
    assert failures == [] and len(landed) == COMPARED
    for episode in landed:
        fetched += download.fetches[episode.episode_id].fetched_bytes
        filled += poison_holes(episode.rrd, rng)
        targets: dict[str, Path] = {layer: tmp_path / "out" / layer / f"{episode.episode_id}.rrd" for layer in CPU_LAYERS}
        dataset.convert_layers(episode_identity(episode.episode_id), episode, targets)
        assert recording_name(targets["base"]) == episode.episode_id
        for layer in CPU_LAYERS:
            tier, ours = tmp_path / "cmp" / f"{layer}.tier.rrd", tmp_path / "cmp" / f"{layer}.ours.rrd"
            tier.parent.mkdir(exist_ok=True)
            without_run_record_and_name(SMALL_TIER / layer / f"gsi-robocap__{episode.episode_id}.rrd", tier)
            without_run_record_and_name(targets[layer], ours)
            if subprocess.run(["rerun", "rrd", "compare", "--unordered", str(tier), str(ours)], capture_output=True).returncode:
                differ.append(f"{episode.episode_id}/{layer}")
        episode.rrd.unlink()
    assert differ == []
    assert filled > 0.9 * sum(row.rrd_bytes for row in rows) - fetched, "the staging disk keeps the holes, so the test reads garbage there"
    assert fetched < 0.05 * sum(row.rrd_bytes for row in rows), "ranged reads take a few percent of the bytes"


def test_the_public_bucket_answers_ranges_as_the_reader_expects(tmp_path: Path) -> None:
    needs_small_tier()
    row: ManifestRow = manifest_rows(RAW / "manifest.parquet", [SMALLEST])[0]
    try:
        sparse = fetch_sparse(RangeReader(), f"{PUBLIC_URL}/{row.rrd_key}", row.rrd_bytes, tmp_path / f"{SMALLEST}.rrd")
    except RuntimeError as error:
        pytest.skip(f"needs {PUBLIC_URL} over the network: {error}")
    whole: bytes = (RAW / "episodes" / f"{SMALLEST}.rrd").read_bytes()
    got: bytes = (tmp_path / f"{SMALLEST}.rrd").read_bytes()
    assert sparse.etag and len(got) == len(whole) and sparse.fetched_bytes < len(whole)
    differing: int = sum(1 for ours, theirs in zip(got, whole, strict=True) if ours != theirs and ours != 0)
    assert differing == 0, "every fetched byte is the shipped byte"
    counters: Counters = Counters()
    RangeReader().read(f"{PUBLIC_URL}/{row.rrd_key}", 0, 16, size=row.rrd_bytes, etag=sparse.etag, counters=counters)
    assert counters.retries == 0, "If-Match with the ETag the public domain gave is accepted"


def test_a_unit_runs_end_to_end_into_the_bucket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    needs_small_tier()
    rows: list[ManifestRow] = sorted(
        manifest_rows(RAW / "manifest.parquet", [path.stem for path in (RAW / "episodes").glob("*.rrd")]), key=lambda row: row.rrd_bytes
    )[:3]
    fake: FakeR2 = FakeR2()
    writer: BucketWriter = BucketWriter(fake, "bucket", "pilot/RoboCap-10k")
    commit: str = "0123456789abcdef0123456789abcdef01234567"
    monkeypatch.setenv(COMMIT_ENVIRONMENT, commit)
    lock: Path = tmp_path / "pixi.lock"
    lock.write_text("lock")
    with serve_ranges(SMALL_TIER / "raw") as bucket:
        config: WorkerConfig = WorkerConfig(
            bucket="bucket",
            root="pilot/RoboCap-10k",
            source_url=bucket.url,
            processes=2,
            fit_processes=1,
            staging_root=tmp_path / "staging",
            device="cpu",
        )
        run = pinned_run(
            replace(start_run(config, source=Path("/nonexistent/x.py"), environment=RUN_ENVIRONMENT), git_commit="", git_dirty_sha256=""), lock=lock
        )
        runner: UnitRunner = UnitRunner(config, writer, run)
        try:
            summary = runner.run(Unit(7, tuple(replace(row, rrd_key=f"robocap-10k/episodes/{row.episode_id}.rrd") for row in rows), "etag"))
        finally:
            runner.close()
    assert (summary.unit, summary.episodes, summary.ok, summary.committed) == (7, 3, 3, True)
    outcomes = read_outcomes(read_parquet(fake.objects[f"pilot/RoboCap-10k/{unit_manifest_key(7)}"][0]))
    assert [outcome.status for outcome in outcomes] == ["ok"] * 3 and all(outcome.source_etag == '"v1"' for outcome in outcomes)
    assert all(len(outcome.objects) == 5 and len(outcome.fit_errors) == 2 for outcome in outcomes)
    for row in rows:
        for folder in ("rig", "pose", "projections", "actions", "hand_mesh"):
            assert f"pilot/RoboCap-10k/{folder}/{row.episode_id}.rrd" in fake.objects
    pose: Path = tmp_path / "pose.rrd"
    pose.write_bytes(fake.objects[f"pilot/RoboCap-10k/pose/{rows[0].episode_id}.rrd"][0])
    assert rrc.RrdReader(pose).recordings()[0].recording_id == rows[0].episode_id
    assert not list((tmp_path / "staging").glob("unit_*")), "a unit leaves nothing on the worker's disk"
    table: pa.Table = (
        rrc.RrdReader(pose)
        .store()
        .stream()
        .filter(content="/__properties/run_pose")
        .collect()
        .reader(index=None, contents="/__properties/run_pose")
        .to_arrow_table()
    )
    assert table.column(next(name for name in table.column_names if name.endswith("git_commit")))[0].as_py()[0] == commit


def test_a_unit_converts_and_fits_in_its_own_tree_with_no_dataforge_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The worker's convert then fit with no ``data/dataforge`` tree and an output root that does not exist: the fit
    finds the episode's base in the unit's staged tree (the pilot's ``RRD file not found: data/dataforge/rrd/base/...``)."""
    default_base: Path = Path("data/dataforge/rrd/base") / f"{EPISODE}.rrd"
    assert not default_base.exists(), f"{default_base.resolve()} would hide the fault this test looks for"
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "missing"))
    monkeypatch.setenv(COMMIT_ENVIRONMENT, "0123456789abcdef0123456789abcdef01234567")
    data: bytes = episode_rrd()
    (tmp_path / "bucket" / EPISODE_KEY).parent.mkdir(parents=True)
    (tmp_path / "bucket" / EPISODE_KEY).write_bytes(data)
    (tmp_path / "pixi.lock").write_text("lock")
    fake: FakeR2 = FakeR2()
    with serve_ranges(tmp_path / "bucket") as bucket:
        config: WorkerConfig = WorkerConfig(
            bucket="bucket",
            root="_pilot/RoboCap-10k",
            source_url=bucket.url,
            processes=1,
            fit_processes=1,
            staging_root=tmp_path / "staging",
            device="cpu",
        )
        run = pinned_run(
            replace(start_run(config, source=Path("/nonexistent/x.py")), git_commit="", git_dirty_sha256=""), lock=tmp_path / "pixi.lock"
        )
        runner: UnitRunner = UnitRunner(config, BucketWriter(fake, "bucket", "_pilot/RoboCap-10k"), run)
        try:
            summary = runner.run(Unit(0, (row_of(data),), "etag"))
        finally:
            runner.close()
    [result] = read_outcomes(read_parquet(fake.objects[f"_pilot/RoboCap-10k/{unit_manifest_key(0)}"][0]))
    assert result.status == "ok", result.error
    assert summary.ok == 1 and f"_pilot/RoboCap-10k/hand_mesh/{EPISODE}.rrd" in fake.objects and len(result.fit_errors) == 2
    assert not default_base.exists() and not (tmp_path / "missing").exists() and not (tmp_path / "staging/unit").exists()


def process_tree_threads() -> int:
    """OS threads of this process and all its descendants (``/proc/<pid>/stat``: ppid is field 4, num_threads field 20)."""
    parents: dict[int, int] = {}
    counts: dict[int, int] = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields: list[str] = stat.read_text().rsplit(")", 1)[1].split()
        except OSError:  # the process ended meanwhile
            continue
        parents[int(stat.parent.name)], counts[int(stat.parent.name)] = int(fields[1]), int(fields[17])
    tree: set[int] = {os.getpid()}
    grown: bool = True
    while grown:
        children: set[int] = {pid for pid, parent in parents.items() if parent in tree} - tree
        tree |= children
        grown = bool(children)
    return sum(counts.get(pid, 0) for pid in tree)


def test_units_in_one_process_leave_a_flat_thread_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Several units through one runner, as a warm container runs them: the threads of the whole process tree stay flat
    (rerun-sdk keeps two threads per RecordingStream a process opened; the full run's warm workers ran out of threads)."""
    monkeypatch.setenv(COMMIT_ENVIRONMENT, "0123456789abcdef0123456789abcdef01234567")
    data: bytes = episode_rrd()
    (tmp_path / "bucket" / EPISODE_KEY).parent.mkdir(parents=True)
    (tmp_path / "bucket" / EPISODE_KEY).write_bytes(data)
    (tmp_path / "pixi.lock").write_text("lock")
    fake: FakeR2 = FakeR2()
    after: list[int] = []
    with serve_ranges(tmp_path / "bucket") as bucket:
        config: WorkerConfig = WorkerConfig(
            bucket="bucket",
            root="_pilot/RoboCap-10k",
            source_url=bucket.url,
            processes=2,
            fit_processes=1,
            staging_root=tmp_path / "staging",
            device="cpu",
        )
        run = pinned_run(
            replace(start_run(config, source=Path("/nonexistent/x.py")), git_commit="", git_dirty_sha256=""), lock=tmp_path / "pixi.lock"
        )
        runner: UnitRunner = UnitRunner(config, BucketWriter(fake, "bucket", "_pilot/RoboCap-10k"), run)
        try:
            for number in range(5):
                assert runner.run(Unit(number, (row_of(data),), "etag")).ok == 1
                after.append(process_tree_threads())
        finally:
            runner.close()
    assert max(after[1:]) - min(after[1:]) <= 4, f"threads after each unit: {after}"


CONFLICTS: Path = Path(os.environ.get("GSI_CONFLICTS", "/mnt/nas/ssd-8tb/scratch/gsi-full-run/conflicts"))


def test_the_full_runs_hand_mesh_conflicts_are_the_same_fit_on_another_device() -> None:
    """The full run's 408 conflicts were hand_mesh refits against the L4 fit in the bucket; five pairs are kept."""
    pairs: list[Path] = sorted((CONFLICTS / "recomputed" / "hand_mesh").glob("ep_*.rrd"))
    if not pairs:
        pytest.skip(f"the conflict pairs are not on this machine: {CONFLICTS}")
    for fresh in pairs:
        held: bytes = (CONFLICTS / "bucket" / "hand_mesh" / fresh.name).read_bytes()
        assert same_content(held, fresh, "hand_mesh"), fresh.name
        assert [m for m in compare_layers(CONFLICTS / "bucket" / "hand_mesh" / fresh.name, fresh).mismatches if "/run_hand_mesh'" not in m], (
            f"{fresh.name}: at 1e-6 on every column the pair differs"
        )
