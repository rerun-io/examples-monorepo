"""Size tiers: the one selection rule every dataset's smoke, small and budget tiers go through."""

from __future__ import annotations

import random
from pathlib import Path

import pytest


def listing() -> list:
    from dataforge.datasets.base import RemoteSequence

    return [
        *(RemoteSequence(f"a{i}", 1_000_000_000 + i, (), group="a") for i in range(40)),
        *(RemoteSequence(f"b{i}", 2_000_000_000 + i, (), group="b") for i in range(40)),
        *(RemoteSequence(f"long{i}", 60_000_000_000 - i, (), group="long") for i in range(5)),
    ]


def test_selection_ignores_listing_order() -> None:
    """download and convert each list the source; a listing that comes back reordered must pick the same segments, or convert
    misses what download fetched."""
    from dataforge.tiers import select

    rows = listing()
    shuffled = random.Random(0).sample(rows, len(rows))
    for tier in ("bench", "small", "500gb"):
        assert [row.key for row in select(rows, tier, 1.0)] == [row.key for row in select(shuffled, tier, 1.0)]


def test_every_dataset_pins_smoke_segments_matching_contract() -> None:
    """Every dataset config pins either ``SMOKE_SEGMENTS`` distinct segments or none (no fixed corpus)."""
    from dataforge.datasets.registry import dataset_defaults
    from dataforge.tiers import SMOKE_SEGMENTS

    for name, config in sorted(dataset_defaults.items()):
        smoke = config.smoke_segments
        assert len(smoke) in (0, SMOKE_SEGMENTS), f"{name}: expected 0 or {SMOKE_SEGMENTS} smoke segments, got {smoke}"
        assert len(set(smoke)) == len(smoke), f"{name}: duplicate smoke segments {smoke}"


def test_small_contains_the_smoke_segments() -> None:
    """small must hold the pinned smoke ids, even one inside a listed archive (``<key>/...``) or past the budget."""
    from dataforge.tiers import select

    keys = {row.key for row in select(listing(), "small", 1.0, smoke=("long4", "b3/inside"))}
    assert {"long4", "b3"} <= keys


def test_budget_counts_final_bytes_not_raw() -> None:
    """Raw is deleted after convert; a dataset whose rrds are a tenth of its raw fits ten times the raw in the budget."""
    from dataforge.tiers import select

    rows = [row for row in listing() if row.group != "long"]
    raw_10gb = sum(row.size_bytes for row in select(rows, "10gb", 1.0))
    raw_10gb_at_tenth = sum(row.size_bytes for row in select(rows, "10gb", 0.1))
    assert raw_10gb <= 10e9 < raw_10gb_at_tenth <= 100e9


def test_bench_takes_the_stratified_order_up_to_the_first_row_past_25_gb_or_32_segments() -> None:
    from dataforge.tiers import BENCH_RAW_BYTES, BENCH_SEGMENTS, select, stratified_order

    rows = [*listing()[:80], *listing()[80:81]]  # 40 x 1 GB, 40 x 2 GB, one 60 GB row
    picked = select(rows, "bench", 1.0)
    order = stratified_order(rows)
    assert [row.key for row in picked] == [row.key for row in order[: len(picked)]]  # a prefix: no row skipped
    after = order[len(picked)]
    assert sum(row.size_bytes for row in picked) + after.size_bytes > BENCH_RAW_BYTES or len(picked) + 1 > BENCH_SEGMENTS
    assert [row.key for row in select(random.Random(7).sample(rows, len(rows)), "bench", 1.0)] == [row.key for row in picked]
    # Archives of ~10 segments: at most 3 whole archives; when the first archive already passes 25 GB, the smallest one alone.
    assert len(select(rows, "bench", 1.0, segments_per_row=10.0)) <= 3
    assert [row.key for row in select(listing()[80:], "bench", 1.0)] == ["long4"]


def test_a_tier_refuses_another_tiers_output_root(tmp_path: Path) -> None:
    from dataforge.tiers import catalog_name, require_tier_root

    require_tier_root("smoke", tmp_path / "dataforge-smoke" / "hocap")
    require_tier_root("bench", tmp_path / "dataforge-bench" / "harmony4d")
    require_tier_root("full", tmp_path / "local")  # a root outside the NAS tier folders is the caller's choice
    with pytest.raises(ValueError, match="dataforge-rrd"):
        require_tier_root("smoke", tmp_path / "dataforge-rrd" / "hocap")
    with pytest.raises(ValueError, match="dataforge-bench"):
        require_tier_root("small", tmp_path / "dataforge-bench" / "harmony4d")
    with pytest.raises(ValueError, match="dataforge-smoke"):
        require_tier_root("full", tmp_path / "dataforge-smoke" / "hocap")
    assert (
        catalog_name("gsi-robocap", "full"),
        catalog_name("gsi-robocap", "bench"),
        catalog_name("gsi-robocap", "small"),
        catalog_name("gsi-robocap", "1000gb"),
    ) == (
        "dataforge.full.gsi-robocap",
        "dataforge.bench.gsi-robocap",
        "dataforge.small.gsi-robocap",
        "dataforge.1000gb.gsi-robocap",
    )


def test_arkitscenes_download_restates_the_full_tier_catalog_name() -> None:
    """arkitscenes-download cannot import dataforge (dataforge imports it), so it restates the name; a rename must reach it."""
    from arkitscenes_download import paths as contract

    from dataforge.tiers import catalog_name

    assert catalog_name(contract.DATASET, "full") == contract.CATALOG_NAME


def test_a_budget_tier_row_selects_every_segment_it_holds() -> None:
    """A budget tier names listed rows; a Harmony4D row (one zip) holds several segments, and register / preview found none of
    them (``No sequence matches 'test/01_hugging'``), so ``dataforge-tier --tier small`` stopped at register."""
    from dataforge.datasets.base import select_recordings

    files: list[Path] = [Path(f"harmony4d__test__{stem}.rrd") for stem in ("01_hugging__002_hugging", "05_sword2__009_sword2", "05_sword2__010_sword2")]
    assert select_recordings(files, "harmony4d", ("test/05_sword2",)) == files[1:]
    assert select_recordings(files, "harmony4d", ("harmony4d__test__01_hugging__002_hugging",)) == files[:1]


def test_rows_without_files_of_their_own_keep_their_group_in_one_batch() -> None:
    """EuRoC lists each sequence as a row with no files: the room archive is shared, so a room never spans two batches."""
    from dataforge.apis.tier import batches
    from dataforge.datasets.base import RemoteSequence

    rows = [RemoteSequence(f"MH_0{i}", 3, (), group="machine_hall") for i in range(5)] + [RemoteSequence("V1_01", 3, (), group="vicon_room1")]
    assert [[row.key for row in batch] for batch in batches(rows, 7.0)] == [[f"MH_0{i}" for i in range(5)], ["V1_01"]]
    own = [RemoteSequence(f"s{i}", 3, (f"s{i}.zip",), group="g") for i in range(3)]
    assert [len(batch) for batch in batches(own, 7.0)] == [2, 1]


def test_stream_order_lands_the_smallest_row_first_then_goes_largest_first() -> None:
    from dataforge.apis.tier import stream_order

    assert stream_order({"a": 5, "b": 1, "c": 9, "d": 3, "e": 7}) == ["b", "c", "e", "a", "d"]
    # Harmony4D bench: 10.7 GB first, then the 44.1 GB zip (35 segments) before the 29.6 GB one, so the run ends on 10 segments.
    assert stream_order({"max": 44_100, "heavy": 29_600, "ramp": 10_700}) == ["ramp", "max", "heavy"]


def test_raw_budget_is_three_largest_rows_plus_two_waves_capped_by_free_disk() -> None:
    from dataforge.apis.tier import DISK_FLOOR_BYTES, raw_budget

    rows = {"a": 40_000, "b": 10_000, "c": 10_000}
    segments = {"a": 4, "b": 1, "c": 1}  # 10,000 bytes per segment
    assert raw_budget(rows, segments, processes=8, free_bytes=10**15) == 3 * 40_000 + 2 * 8 * 10_000
    assert raw_budget(rows, segments, processes=8, free_bytes=DISK_FLOOR_BYTES + 50_000) == 50_000
    assert raw_budget(rows, segments, processes=8, free_bytes=DISK_FLOOR_BYTES // 2) == 0  # RawBudget then runs one row at a time


def test_raw_budget_admits_within_bytes_or_when_idle_and_times_the_hold() -> None:
    from concurrent.futures import ThreadPoolExecutor

    from dataforge.apis.tier import RawBudget

    budget = RawBudget(100)
    assert budget.admit("a", 60) and budget.admit("a", 60)  # idempotent for an active row
    assert not budget.admit("b", 50)  # 60 + 50 > 100
    assert budget.admit("c", 40)
    budget.release("a")
    assert budget.admit("b", 50)
    assert budget.held_s > 0.0

    idle = RawBudget(50)
    assert idle.admit("huge", 200)  # larger than the budget, but nothing else is active
    assert not idle.admit("tiny", 1)

    shared = RawBudget(100)
    over: list[int] = []

    def hammer(tid: int) -> None:
        for step in range(150):
            if shared.admit(f"t{tid}_{step}", 20 + (tid * 13 + step * 7) % 45):
                with shared._lock:
                    total = sum(shared._active.values())
                if len(shared._active) > 1 and total > 100:
                    over.append(total)
                shared.release(f"t{tid}_{step}")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(hammer, range(8)))
    assert over == [] and shared._active == {}


def test_the_stream_engine_converts_each_row_as_it_lands_and_isolates_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real hedged pool on a loopback server: a two-file row lands once both files have; a 404 fails its row alone; a row's
    raw (what it fetched and what its unpack step extracted) goes after its segments convert and a file the rows share (a
    manifest) after the last; a timing-write failure still releases its row, so the one-row-at-a-time budget never stalls."""
    import hashlib
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import dataclass, field

    from conftest import serve
    from simplecv.run_record import start_run

    from dataforge import transports
    from dataforge.apis import tier as tier_api
    from dataforge.datasets.base import RUN_ENVIRONMENT, DataforgeDataset, DataforgeDatasetConfig
    from dataforge.identity import SequenceIdentity
    from dataforge.timing import ConvertRecord, append_record

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "manifest.txt").write_text("shared")
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    bodies = {f"/{name}": f"bytes of {name}".encode() * 1000 for name in ("rowa/1.bin", "rowa/2.bin", "rowb/1.bin", "timing/1.bin")}
    landed_at_convert: list[set[str]] = []

    with serve(bodies) as cdn:

        def job(name: str, size: int | None = None) -> transports.FetchJob:
            body = bodies.get(f"/{name}", b"x")
            integrity = transports.FileIntegrity(size or len(body), "sha256", hashlib.sha256(body).hexdigest())
            return transports.FetchJob(f"{cdn.base_url}/{name}", raw / name, integrity)

        def unpack(key: str) -> list[Path]:
            (raw / f"unpacked_{key}").mkdir()
            (raw / f"unpacked_{key}/data.txt").write_text(key)
            return [raw / f"unpacked_{key}"]

        @dataclass
        class FakeConfig(DataforgeDatasetConfig):
            command = "fake"
            _target: type = field(default_factory=lambda: FakeDataset)
            root: Path = raw

        class FakeDataset(DataforgeDataset[FakeConfig, str]):
            selects_in_discover = True
            download_selects = True
            layers = ("base",)

            def download(self) -> None:
                raise AssertionError("a streamed dataset never batches")

            def remote_files(self) -> transports.RemoteFiles:
                plan = {"rowa": [job("rowa/1.bin"), job("rowa/2.bin")], "rowb": [job("rowb/1.bin")], "gone": [job("gone/1.bin", 5)], "timing": [job("timing/1.bin")]}
                return transports.RemoteFiles({key: plan[key] for key in self.config.sequences or ()}, streams=4, unpack=unpack)

            def discover(self) -> list[tuple[SequenceIdentity, str]]:
                return [(SequenceIdentity("fake", (key,)), key) for key in self.config.sequences or ()]

            def raw_files(self, identity: SequenceIdentity, source: str) -> tuple[Path, ...]:
                return (*sorted((raw / source).glob("*.bin")), *sorted((raw / f"unpacked_{source}").glob("*")), raw / "manifest.txt")

            def convert(self, identity: SequenceIdentity, source: str, *, force: bool) -> Path:
                raise AssertionError("convert_in_batch is replaced")

            def default_blueprint(self) -> object:
                raise NotImplementedError

            def table_blueprint(self) -> object:
                raise NotImplementedError

        def fake_convert(narrowed: object, run_start: object, identity: SequenceIdentity, source: str, version: str) -> ConvertRecord:
            landed_at_convert.append({path.name for path in (raw / source).glob("*.bin")} | {path.name for path in raw.glob("*.txt")} | {path.parent.name for path in raw.glob("unpacked_*/*")})
            return ConvertRecord("fake", identity.recording_id, version, "2026-12-08T00:00:00+00:00", {}, 0.01, 1.0, {}, "test", False)

        def flaky_append(path: Path, record: ConvertRecord) -> None:
            if record.recording_id == "fake__timing":
                raise PermissionError("NFS EACCES")
            append_record(path, record)

        class InProcessPool(ThreadPoolExecutor):
            def __init__(self, max_workers: int, **_: object) -> None:
                super().__init__(max_workers=max_workers)

        monkeypatch.setattr(tier_api, "ProcessPoolExecutor", InProcessPool)
        monkeypatch.setattr(tier_api, "convert_in_batch", fake_convert)
        monkeypatch.setattr(tier_api, "append_record", flaky_append)
        monkeypatch.setattr(tier_api, "raw_budget", lambda *_: 0)  # one row at a time: a leaked release would hang the run
        cfg = tier_api.Config(catalog_url="rerun+http://127.0.0.1:1", tier="smoke", processes=2)
        run_start = start_run(cfg, source=Path(__file__), environment=RUN_ENVIRONMENT)
        overlap = tier_api.convert_overlapped(FakeConfig(sequences=("rowa", "rowb", "gone", "timing")), [], cfg, run_start)

    assert sorted(overlap.failed) == ["fake__timing", "gone"]
    # rowa (after rowb) converted with both its files and the shared manifest, and rowb's unpacked folder already gone
    assert {"1.bin", "2.bin", "manifest.txt", "unpacked_rowa"} in landed_at_convert
    assert not (raw / "rowa").exists() and not (raw / "rowb").exists()  # unlinked after convert, directories pruned at the end
    assert not (raw / "manifest.txt").exists()  # the shared file went after the last row
    assert (raw / "timing/1.bin").is_file()  # a failed timing write keeps its row's raw


def test_a_half_failed_row_releases_its_budget_a_file_outside_the_raw_root_lands_and_an_empty_plan_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``broken``'s first file is missing (404) and its second lands: the row fails, its landed file goes and its budget is
    released, so ``after`` still runs under a one-row budget. ``outside`` fetches a file outside the raw root (EPFL's
    ``--video-root``): the row converts and that file stays. A selection with no row streams nothing and returns."""
    import hashlib
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import dataclass, field

    from conftest import serve
    from simplecv.run_record import start_run

    from dataforge import transports
    from dataforge.apis import tier as tier_api
    from dataforge.datasets.base import RUN_ENVIRONMENT, DataforgeDataset, DataforgeDatasetConfig
    from dataforge.identity import SequenceIdentity
    from dataforge.timing import ConvertRecord

    raw, videos = tmp_path / "raw", tmp_path / "videos"
    raw.mkdir()
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    bodies = {f"/{name}": f"bytes of {name}".encode() * 1000 for name in ("broken/2.bin", "after/1.bin", "outside/1.bin")}
    converted: list[str] = []

    with serve(bodies) as cdn:

        def job(name: str, root: Path = raw) -> transports.FetchJob:
            body = bodies.get(f"/{name}", b"missing")
            return transports.FetchJob(f"{cdn.base_url}/{name}", root / name, transports.FileIntegrity(len(body), "sha256", hashlib.sha256(body).hexdigest()))

        @dataclass
        class FakeConfig(DataforgeDatasetConfig):
            command = "fake"
            _target: type = field(default_factory=lambda: FakeDataset)
            root: Path = raw

        class FakeDataset(DataforgeDataset[FakeConfig, str]):
            selects_in_discover = True
            download_selects = True
            layers = ("base",)

            def download(self) -> None:
                raise AssertionError("a streamed dataset never batches")

            def remote_files(self) -> transports.RemoteFiles:
                plan = {"broken": [job("broken/1.bin"), job("broken/2.bin")], "after": [job("after/1.bin")], "outside": [job("outside/1.bin", videos)]}
                return transports.RemoteFiles({key: plan[key] for key in self.config.sequences or () if key in plan}, streams=1)

            def discover(self) -> list[tuple[SequenceIdentity, str]]:
                return [(SequenceIdentity("fake", (key,)), key) for key in self.config.sequences or ()]

            def raw_files(self, identity: SequenceIdentity, source: str) -> tuple[Path, ...]:
                return tuple(sorted((raw / source).glob("*.bin")))

            def convert(self, identity: SequenceIdentity, source: str, *, force: bool) -> Path:
                raise AssertionError("convert_in_batch is replaced")

            def default_blueprint(self) -> object:
                raise NotImplementedError

            def table_blueprint(self) -> object:
                raise NotImplementedError

        def fake_convert(narrowed: object, run_start: object, identity: SequenceIdentity, source: str, version: str) -> ConvertRecord:
            converted.append(source)
            return ConvertRecord("fake", identity.recording_id, version, "2026-12-09T00:00:00+00:00", {}, 0.01, 1.0, {}, "test", False)

        class InProcessPool(ThreadPoolExecutor):
            def __init__(self, max_workers: int, **_: object) -> None:
                super().__init__(max_workers=max_workers)

        monkeypatch.setattr(tier_api, "ProcessPoolExecutor", InProcessPool)
        monkeypatch.setattr(tier_api, "convert_in_batch", fake_convert)
        monkeypatch.setattr(tier_api, "stream_order", lambda row_bytes: [key for key in ("broken", "after", "outside") if key in row_bytes])
        monkeypatch.setattr(tier_api, "raw_budget", lambda *_: 0)  # one row at a time: a leaked row would hang the run
        cfg = tier_api.Config(catalog_url="rerun+http://127.0.0.1:1", tier="smoke", processes=1)
        run_start = start_run(cfg, source=Path(__file__), environment=RUN_ENVIRONMENT)
        outcome: list[object] = []

        def run(sequences: tuple[str, ...]) -> None:
            try:
                outcome.append(tier_api.convert_overlapped(FakeConfig(sequences=sequences), [], cfg, run_start))
            except Exception as error:  # noqa: BLE001 - the assertion below names it
                outcome.append(error)

        worker = threading.Thread(target=run, args=(("broken", "after", "outside"),), daemon=True)
        worker.start()
        worker.join(timeout=60)
        assert not worker.is_alive(), "the run hung: the failed row's budget was never released"
        overlap = outcome.pop()
        assert isinstance(overlap, tier_api.Overlap), overlap
        run(("unlisted",))  # every selected capture missing upstream (ARKitScenes' MISSING_3DOD_VIDEO_IDS): no row
        assert isinstance(outcome.pop(), tier_api.Overlap)

    assert list(overlap.failed) == ["broken"] and sorted(converted) == ["after", "outside"]
    assert not (raw / "broken").exists() or not any((raw / "broken").iterdir())  # the half-landed row left no raw file
    assert (videos / "outside/1.bin").is_file()  # outside the raw root: not the run's to delete


def test_lazy_sizing_selects_what_eager_sizing_selects_and_sizes_only_the_rows_it_reaches() -> None:
    from dataclasses import replace

    from dataforge.datasets.base import RemoteSequence
    from dataforge.tiers import select

    eager = listing()
    lazy = [replace(row, size_bytes=None) for row in eager]
    sizes = {row.key: row.size_bytes for row in eager}
    asked: list[str] = []

    def size(row: RemoteSequence) -> int:
        asked.append(row.key)
        return sizes[row.key]

    for tier, smoke in (("bench", ()), ("small", ("a3", "long1"))):
        asked.clear()
        picked = select(lazy, tier, 0.5, smoke, size=size)
        assert [(row.key, row.size_bytes) for row in picked] == [(row.key, row.size_bytes) for row in select(eager, tier, 0.5, smoke)]
        assert len(asked) <= len(picked) + 1 < len(eager)  # the picked rows and the one that stopped the walk, never the listing
    assert all(row.size_bytes is None for row in select(lazy, "full", 0.5))  # full sizes nothing


def test_a_tier_retries_failed_downloads_once_then_registers_what_converted_and_warns_about_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """TUM-VI small, 2026-12-09: 3 of 28 tars timed out and the tier registered nothing. Now ``flaky``, whose server recovers
    while ``good`` converts, lands on the retry after the other rows; ``gone`` stays missing and is a warning at the end, not a
    failure; the rows that converted are registered and previewed. A tier where no row converts still stops before register."""
    import hashlib
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import dataclass, field

    from conftest import serve

    from dataforge import transports
    from dataforge.apis import tier as tier_api
    from dataforge.datasets.asl_tumvi import TumViConfig
    from dataforge.datasets.base import DataforgeDataset
    from dataforge.identity import SequenceIdentity
    from dataforge.timing import ConvertRecord

    raw = tmp_path / "raw"
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    body: bytes = b"tar bytes" * 1000
    bodies: dict[str, bytes] = {"/good.tar": body}  # flaky.tar is served once good converts; gone.tar never
    converted: list[str] = []
    steps: list[str] = []

    with serve(bodies) as cdn:
        integrity = transports.FileIntegrity(len(body), "sha256", hashlib.sha256(body).hexdigest())

        @dataclass
        class FakeConfig(TumViConfig):  # a registered config, so register's and preview's configs take it
            _target: type = field(default_factory=lambda: FakeDataset)
            root: Path = raw

        class FakeDataset(DataforgeDataset[FakeConfig, str]):
            selects_in_discover = True
            layers = ("base",)

            def remote_files(self) -> transports.RemoteFiles:
                keys = self.config.sequences or ()
                return transports.RemoteFiles(
                    {key: [transports.FetchJob(f"{cdn.base_url}/{key}.tar", raw / f"{key}.tar", integrity)] for key in keys},
                    streams=1,
                    config=transports.RangeFetchConfig(attempts=1),  # a 404 fails at once, not after the hedged retry waits
                )

            def discover(self) -> list[tuple[SequenceIdentity, str]]:
                return [(SequenceIdentity(self.config.name, (key,)), key) for key in self.config.sequences or ()]

            def raw_files(self, identity: SequenceIdentity, source: str) -> tuple[Path, ...]:
                return (raw / f"{source}.tar",)

            def download(self) -> None:
                raise AssertionError("a streamed dataset never batches")

            def convert(self, identity: SequenceIdentity, source: str, *, force: bool) -> Path:
                raise AssertionError("convert_in_batch is replaced")

            def default_blueprint(self) -> object:
                raise NotImplementedError

            def table_blueprint(self) -> object:
                raise NotImplementedError

        def fake_convert(narrowed: object, run_start: object, identity: SequenceIdentity, source: str, version: str) -> ConvertRecord:
            converted.append(source)
            bodies["/flaky.tar"] = body  # the server recovers
            return ConvertRecord(identity.dataset, identity.recording_id, version, "2026-12-09T00:00:00+00:00", {}, 0.01, 1.0, {}, "test", False)

        class InProcessPool(ThreadPoolExecutor):
            def __init__(self, max_workers: int, **_: object) -> None:
                super().__init__(max_workers=max_workers)

        monkeypatch.setattr(tier_api, "ProcessPoolExecutor", InProcessPool)
        monkeypatch.setattr(tier_api, "convert_in_batch", fake_convert)
        monkeypatch.setattr(tier_api, "stream_order", lambda row_bytes: [key for key in ("flaky", "good", "gone") if key in row_bytes])
        monkeypatch.setattr(tier_api, "raw_budget", lambda *_: 0)  # one row at a time: flaky fails before good starts
        registered: list[tuple[str, ...] | None] = []

        def fake_register(config: tier_api.register.Config) -> None:
            steps.append("register blueprints" if config.blueprints else "register")
            registered.append(config.dataset.sequences)

        monkeypatch.setattr(tier_api.register, "main", fake_register)
        monkeypatch.setattr(tier_api.preview, "main", lambda config: steps.append("preview"))

        def run(sequences: tuple[str, ...]) -> None:
            tier_api.main(tier_api.Config(catalog_url="rerun+http://127.0.0.1:1", dataset=FakeConfig(sequences=sequences), tier="full", processes=1))

        run(("flaky", "good", "gone"))
        assert converted == ["good", "flaky"] and steps == ["register", "preview", "register blueprints"]
        assert set(registered) == {("tum-vi__good", "tum-vi__flaky")}  # gone would match no layer file
        warning: str = capsys.readouterr().out.split("WARNING")[-1]
        assert "gone" in warning and "flaky" not in warning and "Rerun the same command" in warning

        steps.clear()
        with pytest.raises(SystemExit, match="gone"):
            run(("gone",))
        assert steps == []


def test_a_tier_of_a_dataset_that_lists_nothing_names_the_root_it_listed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Insta360 small, 2026-12-09, run without --root: the default root held no clip, and the tier failed with
    "--sequences names no sequence", which no one had passed."""
    from dataforge.datasets.insta360 import Insta360Config
    from dataforge.tiers import pick

    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    with pytest.raises(ValueError, match=rf"lists no segment \(raw root {tmp_path / 'empty'}; a local source takes --root\)"):
        pick(Insta360Config(root=tmp_path / "empty"), "small")
