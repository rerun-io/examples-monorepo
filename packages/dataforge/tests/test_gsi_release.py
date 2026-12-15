"""The release run's launcher and bookkeeping, without Modal or a bucket: frozen units cut by bytes, the unit manifest as the
only commit, quarantine, the launch's guards (dry run, limit, overwrite), and a run record that names its commit and no key."""

import subprocess
from pathlib import Path

import pyarrow as pa
import pytest
import rerun as rr
from r2_fake import FakeR2
from serde import to_dict

from dataforge.apis.gsi_release import (
    COMMIT_ENVIRONMENT,
    BucketPublisher,
    Config,
    Published,
    WorkerConfig,
    checkout_commit,
    describe,
    fit_errors,
    frozen_units,
    main,
    outcome,
    pending_units,
    pinned_run,
    publish_blueprints,
    quarantined_units,
    same_content,
)
from dataforge.datasets.gsi_robocap_source import ManifestRow
from dataforge.gsi.bucket import ENVIRONMENT, BucketWriter
from dataforge.gsi.range_source import SparseEpisode
from dataforge.gsi.release import (
    HUB_REGISTERED_KEY,
    UNITS_KEY,
    EpisodeOutcome,
    FitError,
    LayerObject,
    Unit,
    cut_units,
    manifest_unit_and_retry,
    outcomes_table,
    parquet_bytes,
    read_outcomes,
    read_parquet,
    read_units,
    unit_manifest_key,
    units_table,
)
from dataforge.timing import IngestRecord

ROOT: str = "RoboCap-10k"
COMMIT: str = "0123456789abcdef0123456789abcdef01234567"


def row(episode: str, size: int, shard: str = "shard-0000", index: int = 0) -> ManifestRow:
    return ManifestRow(episode, f"RoboCap-10k/episodes/{episode}.rrd", size, "0" * 64, 1.0, "task", shard, index)


def rows(count: int, size: int = 10) -> list[ManifestRow]:
    return [row(f"ep_{n:04d}", size, index=n) for n in range(count)]


def test_units_are_cut_by_bytes_in_shard_order_and_a_large_episode_stands_alone() -> None:
    episodes: list[ManifestRow] = [
        row("ep_c", 40, "shard-0001", 0),
        row("ep_a", 40, "shard-0000", 0),
        row("ep_big", 500, "shard-0000", 1),
        row("ep_b", 40, "shard-0000", 2),
    ]
    units: list[list[ManifestRow]] = cut_units(episodes, unit_bytes=100)
    assert [[episode.episode_id for episode in unit] for unit in units] == [["ep_a"], ["ep_big"], ["ep_b", "ep_c"]]


def test_the_units_table_reads_back_as_written_and_refuses_another_shape() -> None:
    table: pa.Table = units_table(cut_units(rows(5), unit_bytes=20), "etag-1")
    units: list[Unit] = read_units(read_parquet(parquet_bytes(table)))
    assert [len(unit.rows) for unit in units] == [2, 2, 1] and units[0].manifest_etag == "etag-1" and units[2].rows[0] == rows(5)[4]
    with pytest.raises(ValueError, match="manifest versions"):
        read_units(pa.concat_tables([table, units_table([rows(1)], "etag-2")]))
    with pytest.raises(ValueError, match="columns"):
        read_units(table.drop_columns(["task"]))


def test_a_unit_manifest_reads_back_as_written() -> None:
    outcomes: list[EpisodeOutcome] = [
        EpisodeOutcome(
            0,
            "ep_a",
            "ok",
            '"etag"',
            100,
            3,
            1,
            1,
            [LayerObject("base", f"{ROOT}/rig/ep_a.rrd", 5, "ab" * 32, True)],
            [FitError("left", 1.0, 2.0, None)],
        ),
        EpisodeOutcome(0, "ep_b", "quarantined", None, 0, 8, 7, 7, failed_stage="download", error="RuntimeError: 8 attempts failed"),
    ]
    assert read_outcomes(read_parquet(parquet_bytes(outcomes_table(outcomes)))) == outcomes
    with pytest.raises(ValueError, match="status"):
        EpisodeOutcome(0, "ep_c", "ok", None, 0, 0, 0, 0, error="boom")


def fake_writer() -> tuple[FakeR2, BucketWriter]:
    fake: FakeR2 = FakeR2()
    return fake, BucketWriter(fake, "bucket", ROOT)


def test_the_units_are_frozen_once_and_every_later_launch_reads_them_back() -> None:
    fake, writer = fake_writer()
    cuts: list[int] = []

    def manifest() -> tuple[list[ManifestRow], str]:
        cuts.append(1)
        return rows(4), "etag-1"

    dry: list[Unit] = frozen_units(Config(dry_run=True, unit_gb=20e-9), writer, manifest)
    assert f"{ROOT}/{UNITS_KEY}" not in fake.objects, "a dry run writes nothing"
    first: list[Unit] = frozen_units(Config(unit_gb=20e-9), writer, manifest)
    later: list[Unit] = frozen_units(Config(unit_gb=1.0), writer, lambda: pytest.fail("a frozen cut is never cut again"))
    assert dry == first == later and len(first) == 2 and len(cuts) == 2


def test_pending_units_skip_committed_ones_and_honour_the_limit() -> None:
    fake, writer = fake_writer()
    units: list[Unit] = [Unit(n, (row(f"ep_{n}", 1),), "etag") for n in range(5)]
    writer.put(f"{ROOT}/{unit_manifest_key(1)}", b"x")
    assert [unit.number for unit in pending_units(Config(limit=0), writer, units, input)] == [0, 2, 3, 4]
    assert [unit.number for unit in pending_units(Config(limit=2), writer, units, input)] == [0, 2]


def test_overwrite_takes_every_unit_asks_above_ten_and_stops_after_hub_registration() -> None:
    fake, writer = fake_writer()
    units: list[Unit] = [Unit(n, (row(f"ep_{n}", 1),), "etag") for n in range(12)]
    writer.put(f"{ROOT}/{unit_manifest_key(0)}", b"x")
    overwrite: Config = Config(limit=0, worker=WorkerConfig(overwrite=True))
    assert len(pending_units(Config(limit=3, worker=WorkerConfig(overwrite=True)), writer, units, lambda _: pytest.fail("3 units ask nothing"))) == 3
    with pytest.raises(SystemExit, match="not confirmed"):
        pending_units(overwrite, writer, units, lambda _: "yes")
    assert len(pending_units(overwrite, writer, units, lambda _: "overwrite 12 units")) == 12
    writer.put(f"{ROOT}/{HUB_REGISTERED_KEY}", b"")
    with pytest.raises(SystemExit, match="registered on Hub"):
        pending_units(overwrite, writer, units, lambda _: "overwrite 12 units")


def test_dry_run_prints_the_pending_units_and_starts_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    fake, writer = fake_writer()
    writer.put(f"{ROOT}/{UNITS_KEY}", parquet_bytes(units_table(cut_units(rows(6), unit_bytes=20), "etag-1")))
    writer.put(f"{ROOT}/{unit_manifest_key(0)}", b"x")
    written: int = len(fake.objects)
    picked: list[Unit] = main(Config(dry_run=True, limit=0), writer=writer, launch=lambda *_: pytest.fail("a dry run launches nothing"))
    assert [unit.number for unit in picked] == [1, 2]
    assert "unit 00001: 2 episodes" in capsys.readouterr().out
    assert len(fake.objects) == written and not any(call[0] == "PutObject" for call in fake.calls[2:])


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def test_a_launch_needs_a_clean_checkout(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    with pytest.raises(SystemExit):
        checkout_commit(tmp_path)  # no commit yet
    (tmp_path / "a.txt").write_text("a")
    git(tmp_path, "add", "a.txt")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "a")
    assert checkout_commit(tmp_path) == git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "b.txt").write_text("untracked")
    with pytest.raises(SystemExit, match="uncommitted"):
        checkout_commit(tmp_path)


def run_start(**changes: str):  # noqa: ANN201
    from dataclasses import replace

    from simplecv.run_record import start_run

    return replace(
        start_run(WorkerConfig(), source=Path("/nonexistent/x.py")), **{"git_commit": "", "git_dirty_sha256": "", "pixi_lock_sha256": "", **changes}
    )


def test_a_worker_names_its_commit_and_lock_or_refuses_to_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock: Path = tmp_path / "pixi.lock"
    lock.write_text("lock")
    monkeypatch.delenv(COMMIT_ENVIRONMENT, raising=False)
    with pytest.raises(RuntimeError, match="commit"):
        pinned_run(run_start(), lock=lock)
    monkeypatch.setenv(COMMIT_ENVIRONMENT, COMMIT)
    pinned = pinned_run(run_start(), lock=lock)
    assert pinned.git_commit == COMMIT and len(pinned.pixi_lock_sha256) == 64
    with pytest.raises(RuntimeError, match="uncommitted"):
        pinned_run(run_start(git_commit=COMMIT, git_dirty_sha256="f" * 64), lock=lock)
    with pytest.raises(RuntimeError, match="checkout is at"):
        pinned_run(run_start(git_commit="f" * 40), lock=lock)
    with pytest.raises(RuntimeError, match="no "):
        pinned_run(run_start(), lock=tmp_path / "missing.lock")


def test_no_key_reaches_a_config_repr_or_a_run_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in zip(ENVIRONMENT, ("https://r2.example/ENDPOINT-SENTINEL", "KEYID-SENTINEL", "SECRET-SENTINEL"), strict=True):
        monkeypatch.setenv(name, value)
    monkeypatch.setenv(COMMIT_ENVIRONMENT, COMMIT)
    (tmp_path / "pixi.lock").write_text("lock")
    record = pinned_run(run_start(), lock=tmp_path / "pixi.lock").finish("base", "ep_a")
    shown: str = f"{Config()!r} {WorkerConfig()!r} {to_dict(record)!r}"
    assert "SENTINEL" not in shown


def write_hand_mesh(path: Path) -> None:
    recording = rr.RecordingStream("dataforge", recording_id="ep_a", send_properties=False)
    recording.save(path)
    values: dict[str, float] = {
        f"{side}_fit_error_mm_{stat}": value for side in ("left", "right") for stat, value in (("median", 1.5), ("p95", 2.5), ("max", 4.0))
    }
    values["right_fit_error_mm_max"] = float("nan")
    recording.send_property("hand_mesh", rr.AnyValues(model="SOMA-X", **values))  # pyrefly: ignore[bad-argument-type]
    recording.flush()
    recording.disconnect()


def layer_files(directory: Path, episode: str) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for layer in ("base", "pose", "projections", "actions", "hand_mesh"):
        files[layer] = directory / layer / f"{episode}.rrd"
        files[layer].parent.mkdir(parents=True, exist_ok=True)
        if layer == "hand_mesh":
            write_hand_mesh(files[layer])
        else:
            files[layer].write_bytes(f"{layer} of {episode}".encode())
    return files


def test_fit_errors_come_from_the_hand_mesh_layer_and_nan_is_none(tmp_path: Path) -> None:
    write_hand_mesh(tmp_path / "hand_mesh.rrd")
    assert fit_errors(tmp_path / "hand_mesh.rrd") == [FitError("left", 1.5, 2.5, 4.0), FitError("right", 1.5, 2.5, None)]


def test_the_publisher_puts_each_layer_in_its_folder_and_a_failed_put_is_the_episodes_own(tmp_path: Path) -> None:
    fake, writer = fake_writer()
    fake.fail_puts.add(f"{ROOT}/pose/ep_b.rrd")
    publisher: BucketPublisher = BucketPublisher(writer, WorkerConfig())
    good, bad = layer_files(tmp_path, "ep_a"), layer_files(tmp_path, "ep_b")
    publisher.register({layer: [good[layer], bad[layer]] for layer in good})
    assert sorted(key for key in fake.objects) == sorted(
        [*(f"{ROOT}/{folder}/ep_a.rrd" for folder in ("rig", "pose", "projections", "actions", "hand_mesh")), f"{ROOT}/rig/ep_b.rrd"]
    )
    assert publisher.published["ep_a"].error is None and [item.layer for item in publisher.published["ep_a"].objects] == [
        "base",
        "pose",
        "projections",
        "actions",
        "hand_mesh",
    ]
    assert publisher.published["ep_a"].fit_errors[0] == FitError("left", 1.5, 2.5, 4.0)
    assert "InternalError" in (publisher.published["ep_b"].error or "")
    assert not any(path.exists() for path in (*good.values(), *bad.values())), "the local layer files go once handed over"


def test_only_the_chosen_layers_are_put(tmp_path: Path) -> None:
    fake, writer = fake_writer()
    files: dict[str, Path] = layer_files(tmp_path, "ep_a")
    BucketPublisher(writer, WorkerConfig(layers=("hand_mesh",))).register({layer: [path] for layer, path in files.items()})
    assert list(fake.objects) == [f"{ROOT}/hand_mesh/ep_a.rrd"]


def test_each_stage_failure_quarantines_its_episode_alone() -> None:
    unit: Unit = Unit(3, (row("ep_a", 1),), "etag")
    fetch: SparseEpisode = SparseEpisode(Path("ep_a.rrd"), '"e"', 10, 3, 0, 0)
    done: IngestRecord = IngestRecord("gsi-robocap", "ep_a", 1, {}, "host")
    failed: IngestRecord = IngestRecord("gsi-robocap", "ep_a", 1, {}, "host", error="ValueError: bad", failed_stage="convert")
    published: Published = Published(
        objects=[LayerObject("base", f"{ROOT}/rig/ep_a.rrd", 1, "a" * 64, True)], fit_errors=[FitError("left", 1.0, 1.0, 1.0)]
    )
    ok: EpisodeOutcome = outcome(unit, unit.rows[0], done, fetch, published)
    assert (
        ok.status == "ok" and ok.unit == 3 and ok.source_etag == '"e"' and ok.objects == published.objects and ok.fit_errors == published.fit_errors
    )
    assert (outcome(unit, unit.rows[0], failed, fetch, None).failed_stage, outcome(unit, unit.rows[0], failed, fetch, None).error) == (
        "convert",
        "ValueError: bad",
    )
    upload: EpisodeOutcome = outcome(unit, unit.rows[0], done, fetch, Published(error="ClientError: 500"))
    assert (upload.status, upload.failed_stage) == ("quarantined", "upload")
    assert outcome(unit, unit.rows[0], None, None, None).status == "quarantined"


def test_the_blueprints_go_to_their_fixed_names_under_the_hub_datasets_application_id() -> None:
    fake, writer = fake_writer()
    asked: list[str] = []

    def save(default: Path, table: Path, *, application_id: str) -> None:
        asked.append(application_id)
        default.write_bytes(b"default layout")
        table.write_bytes(b"table layout")

    config: Config = Config(blueprints_from="rerun+http://127.0.0.1:51235", hub_dataset="RoboCap-10k")
    puts = publish_blueprints(config, writer, save)
    assert asked == ["RoboCap-10k"] and [put.key for put in puts] == [f"{ROOT}/blueprints/default.rbl", f"{ROOT}/blueprints/table.rbl"]
    assert fake.objects[f"{ROOT}/blueprints/table.rbl"][0] == b"table layout"
    with pytest.raises(ValueError, match="hub-dataset"):
        Config(blueprints_from="rerun+http://127.0.0.1:51235")


def test_the_summary_estimates_the_layer_bytes_from_the_measured_sizes() -> None:
    units: list[Unit] = [Unit(0, tuple(rows(1000, size=93_000_000)), "etag")]
    cpu_and_mesh: tuple[str, ...] = ("base", "pose", "projections", "actions", "hand_mesh")
    assert "93.0 GB shipped, ~8.7 GB of base, pose, projections, actions, hand_mesh to write" in describe(units, cpu_and_mesh)
    assert "~5.1 GB of hand_mesh to write" in describe(units, ("hand_mesh",))


def test_a_pilot_prefix_moves_every_write_outside_the_release() -> None:
    assert Config(prefix="_pilot/RoboCap-10k").worker.root == "_pilot/RoboCap-10k"
    assert Config().worker.root == "RoboCap-10k"


def test_a_pilot_unit_needs_a_prefix_outside_the_release(tmp_path: Path) -> None:
    (tmp_path / "pilot.txt").write_text("ep_a\n")
    with pytest.raises(ValueError, match="prefix"):
        Config(episodes_file=tmp_path / "pilot.txt")
    assert Config(prefix="_pilot/RoboCap-10k/", episodes_file=tmp_path / "pilot.txt").worker.root == "_pilot/RoboCap-10k"


def test_a_retry_manifest_is_named_beside_its_unit() -> None:
    assert unit_manifest_key(7) == "_run/units/unit_00007.parquet"
    assert unit_manifest_key(7, 2) == "_run/units/unit_00007.retry2.parquet"
    assert manifest_unit_and_retry(f"{ROOT}/{unit_manifest_key(7, 2)}") == (7, 2)
    assert manifest_unit_and_retry(f"{ROOT}/{unit_manifest_key(7)}") == (7, 0)
    assert manifest_unit_and_retry(f"{ROOT}/_run/units.parquet") is None


def manifest(unit: int, statuses: dict[str, str]) -> bytes:
    rows: list[EpisodeOutcome] = [
        EpisodeOutcome(unit, episode, "ok", '"e"', 1, 1, 0, 0)
        if status == "ok"
        else EpisodeOutcome(unit, episode, "quarantined", None, 0, 0, 0, 0, failed_stage="convert", error="x")
        for episode, status in statuses.items()
    ]
    return parquet_bytes(outcomes_table(rows))


def test_a_rerun_takes_only_the_episodes_no_manifest_of_their_unit_has_ok() -> None:
    fake, writer = fake_writer()
    units: list[Unit] = [
        Unit(0, (row("ep_a", 1), row("ep_b", 1), row("ep_c", 1)), "etag"),
        Unit(1, (row("ep_d", 1),), "etag"),
        Unit(2, (row("ep_e", 1),), "etag"),
    ]
    writer.put(f"{ROOT}/{unit_manifest_key(0)}", manifest(0, {"ep_a": "ok", "ep_b": "quarantined", "ep_c": "quarantined"}))
    writer.put(f"{ROOT}/{unit_manifest_key(0, 1)}", manifest(0, {"ep_b": "ok", "ep_c": "quarantined"}))
    writer.put(f"{ROOT}/{unit_manifest_key(1)}", manifest(1, {"ep_d": "ok"}))
    reruns: list[Unit] = quarantined_units(writer, units)
    assert [(unit.number, unit.retry, [r.episode_id for r in unit.rows]) for unit in reruns] == [(0, 2, ["ep_c"])], (
        "unit 2 is not committed: a normal launch runs it"
    )
    assert "unit 00000 retry 2: 1 episodes" in describe(reruns, ("base",))


def test_a_rerun_never_replaces() -> None:
    with pytest.raises(ValueError, match="retry-quarantined"):
        Config(retry_quarantined=True, worker=WorkerConfig(overwrite=True))


def points_layer(path: Path, value: float, run: str) -> None:
    """A pose-like layer: one point, and a run record whose text changes the bytes but not the content."""
    recording = rr.RecordingStream("dataforge", recording_id="ep_a", send_properties=False)
    recording.save(path)
    rr.log("/world/x", rr.Points3D([[value, value, value]]), static=True, recording=recording)
    recording.send_property("run_pose", rr.AnyValues(started_at=run))
    recording.flush()
    recording.disconnect()


def test_an_existing_object_counts_when_its_content_is_this_runs_and_is_kept_as_a_conflict_when_not(tmp_path: Path) -> None:
    fake, writer = fake_writer()
    for episode, held in (("ep_a", 0.0), ("ep_b", 9.0)):
        points_layer(tmp_path / f"held-{episode}.rrd", held, "an earlier attempt")
        writer.put(f"{ROOT}/pose/{episode}.rrd", (tmp_path / f"held-{episode}.rrd").read_bytes())
    publisher: BucketPublisher = BucketPublisher(writer, WorkerConfig(layers=("pose",)))
    for episode in ("ep_a", "ep_b"):
        files: dict[str, Path] = layer_files(tmp_path / episode, episode)
        points_layer(files["pose"], 0.0, "this run")
        publisher.publish_episode(episode, files)
    same, other = publisher.published["ep_a"], publisher.published["ep_b"]
    assert same.complete and same.conflicts == [] and not same.objects[0].created, "same content, other bytes: the bucket's object is the episode's"
    assert other.conflicts == ["pose"] and fake.objects[f"{ROOT}/pose/ep_b.rrd"][0] == (tmp_path / "held-ep_b.rrd").read_bytes(), (
        "a conflict is never overwritten"
    )
    unit: Unit = Unit(0, (row("ep_a", 1), row("ep_b", 1)), "etag")
    done: IngestRecord = IngestRecord("gsi-robocap", "ep_a", 1, {}, "host")
    assert outcome(unit, unit.rows[0], done, None, same).status == "ok"
    assert (outcome(unit, unit.rows[1], done, None, other).failed_stage, outcome(unit, unit.rows[1], done, None, other).objects[0].key) == (
        "conflict",
        f"{ROOT}/pose/ep_b.rrd",
    )


def test_a_register_failure_after_an_episodes_puts_leaves_it_ok_with_its_objects() -> None:
    unit: Unit = Unit(0, (row("ep_a", 1),), "etag")
    failed: IngestRecord = IngestRecord("gsi-robocap", "ep_a", 1, {}, "host", error="RuntimeError: can't start new thread", failed_stage="register")
    objects: list[LayerObject] = [LayerObject("base", f"{ROOT}/rig/ep_a.rrd", 1, "a" * 64, True)]
    assert outcome(unit, unit.rows[0], failed, None, Published(objects=objects, complete=True)).status == "ok"
    partial: EpisodeOutcome = outcome(unit, unit.rows[0], failed, None, Published(objects=objects))
    assert (partial.status, partial.objects) == ("quarantined", objects), "a half-published episode keeps its objects in the record"


def test_a_failed_fit_error_read_puts_nothing(tmp_path: Path) -> None:
    fake, writer = fake_writer()
    files: dict[str, Path] = layer_files(tmp_path, "ep_a")
    files["hand_mesh"].write_bytes(b"not an rrd")
    publisher: BucketPublisher = BucketPublisher(writer, WorkerConfig())
    publisher.publish_episode("ep_a", files)
    assert publisher.published["ep_a"].error is not None and fake.objects == {}


def hand_layer(path: Path, layer: str, run: str, *, metres: float = 0.0, radians: float = 0.0, millimetres: float = 0.0, other: float = 0.0) -> None:
    """A hand_mesh-like layer whose fitted quantities move by the given amounts, each in its own unit."""
    recording = rr.RecordingStream("dataforge", recording_id="ep_a", send_properties=False)
    recording.save(path)
    rr.log("/world/gt/hands/left/soma_x/joints", rr.Points3D([[0.1 + metres, 0.2, 0.3]]), recording=recording)
    rr.log(
        "/world/gt/hands/left/soma_x/params",
        rr.AnyValues(rotations=[0.5 + radians, -0.25], fit_error_mm=[1.5 + millimetres], betas=[0.75 + other]),
        recording=recording,
    )
    recording.send_property("hand_mesh", rr.AnyValues(left_fit_error_mm_median=1.5 + millimetres))
    recording.send_property(f"run_{layer}", rr.AnyValues(started_at=run))
    recording.flush()
    recording.disconnect()


def test_a_hand_mesh_fit_matches_within_each_quantitys_own_tolerance(tmp_path: Path) -> None:
    # ep_3e1ee117181c1d5302aab01e, fitted on an L4 and again on the dl-server: joints 3.3e-6 m, rotations 7.6e-4 rad, fit error 4.7e-4 mm
    # and its median property 1.4e-4 mm apart (CONFLICTS-408.md).
    measured: dict[str, float] = {"metres": 3.3e-6, "radians": 7.6e-4, "millimetres": 4.7e-4}
    for name, amounts, layer, same in (
        ("as measured", measured, "hand_mesh", True),
        ("as measured, another layer", measured, "pose", False),
        ("a joint 0.2 mm off", {"metres": 2e-4}, "hand_mesh", False),
        ("a rotation 0.02 rad off", {"radians": 2e-2}, "hand_mesh", False),
        ("a fit error 0.02 mm off", {"millimetres": 2e-2}, "hand_mesh", False),
        ("an unlisted column 1e-5 off", {"other": 1e-5}, "hand_mesh", False),
    ):
        held, fresh = tmp_path / f"{name}-held.rrd", tmp_path / f"{name}.rrd"
        hand_layer(held, layer, "an L4")
        hand_layer(fresh, layer, "a refit", **amounts)
        assert same_content(held.read_bytes(), fresh, layer) is same, name
