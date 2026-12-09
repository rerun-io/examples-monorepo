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
        "dataforge-gsi-robocap",
        "dataforge-gsi-robocap-bench",
        "dataforge-gsi-robocap-small",
        "dataforge-gsi-robocap-1000gb",
    )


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


def test_stream_order_ramps_from_medium_archives_then_small_tail() -> None:
    from dataforge.apis.tier import stream_order
    from dataforge.datasets.base import RemoteSequence

    rows = [
        RemoteSequence("mid", 12, ("mid.zip",)),
        RemoteSequence("big", 40, ("big.zip",)),
        RemoteSequence("tiny", 2, ("tiny.zip",)),
        RemoteSequence("small", 5, ("small.zip",)),
        RemoteSequence("large", 25, ("large.zip",)),
    ]
    assert [row.key for row in stream_order(rows)] == ["mid", "large", "big", "small", "tiny"]

    # Skewed histogram (one giant archive, rest < max/4): must promote largest smaller archive first, not the giant.
    skewed = [
        RemoteSequence("giant", 60, ("giant.zip",)),
        RemoteSequence("small_a", 2, ("a.zip",)),
        RemoteSequence("small_b", 5, ("b.zip",)),
    ]
    assert [row.key for row in stream_order(skewed)] == ["small_b", "giant", "small_a"]

    # Bench-shaped histogram (10.7 / 29.6 / 44.1 GB): smallest >= max/4 exceeds max/2, so promote 10.7 GB first.
    bench = [
        RemoteSequence("max_zip", 44, ("max.zip",)),
        RemoteSequence("heavy_zip", 30, ("heavy.zip",)),
        RemoteSequence("ramp_zip", 10, ("ramp.zip",)),
    ]
    assert [row.key for row in stream_order(bench)] == ["ramp_zip", "heavy_zip", "max_zip"]


def test_raw_budget_enforces_bytes_idle_admit_archive_cap_and_thread_safety() -> None:
    """``RawBudget`` prevents byte overshoot, enforces the archive count cap, admits one archive when idle, and holds under contention."""
    from concurrent.futures import ThreadPoolExecutor

    from dataforge.apis.tier import RawBudget

    # Byte overshoot and release
    budget = RawBudget(100, max_active=4)
    assert budget.admit("a", 60)
    assert budget.admit("a", 60)  # idempotent for active key
    assert not budget.admit("b", 50)  # 60 + 50 > 100
    assert budget.admit("c", 40)  # 60 + 40 <= 100
    budget.release("a")
    assert budget.admit("b", 50)  # 40 + 50 <= 100

    # Archive count cap independent of bytes
    capped = RawBudget(10_000, max_active=2)
    assert capped.admit("k0", 10)
    assert capped.admit("k1", 10)
    assert not capped.admit("k2", 10)
    capped.release("k0")
    assert capped.admit("k2", 10)

    # Idle admit allows a single archive larger than budget_bytes, then blocks others until release
    idle = RawBudget(50, max_active=2)
    assert idle.admit("huge", 200)
    assert not idle.admit("tiny", 1)
    idle.release("huge")
    assert idle.admit("tiny", 1)

    # Multi-threaded contention hammer: active count and multi-item byte sum never exceed limits
    shared = RawBudget(100, max_active=3)
    violations: list[str] = []

    def worker(tid: int) -> None:
        for step in range(150):
            key = f"t{tid}_{step}"
            size = 20 + ((tid * 13 + step * 7) % 45)
            if shared.admit(key, size):
                with shared._lock:
                    count = len(shared._active)
                    total = sum(shared._active.values())
                if count > 3 or (count > 1 and total > 100):
                    violations.append(f"count={count} total={total}")
                shared.release(key)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for future in [pool.submit(worker, tid) for tid in range(8)]:
            future.result()
    assert violations == []
    assert shared._active == {}


def test_convert_overlapped_isolates_failures_prunes_safely_and_releases_on_callback_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``convert_overlapped`` isolates archive download/discover failures, prunes only removed files' parents without
    following symlinks or deleting unrelated empty dirs, and still releases budget/semaphore when a callback raises."""
    import threading
    import time
    from collections.abc import Callable, Generator
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import dataclass, field

    from simplecv.run_record import start_run

    from dataforge import paths
    from dataforge.apis import tier as tier_api
    from dataforge.datasets.base import RUN_ENVIRONMENT, DataforgeDataset, DataforgeDatasetConfig, RemoteSequence
    from dataforge.identity import SequenceIdentity
    from dataforge.timing import ConvertRecord, append_record

    raw = tmp_path / "raw"
    outside_empty = tmp_path / "outside_empty"
    unrelated_empty = raw / "unrelated_empty"
    outside_empty.mkdir(parents=True)
    unrelated_empty.mkdir(parents=True)
    (raw / "symlink_to_empty").symlink_to(outside_empty)
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))

    @dataclass
    class FakeConfig(DataforgeDatasetConfig):
        command = "fake"
        _target: type = field(default_factory=lambda: FakeDataset)
        root: Path = raw
        use_stream: bool = True

    class FakeDataset(DataforgeDataset[FakeConfig, Path]):
        selects_in_discover = True
        download_selects = True
        layers = ("base",)

        def download(self) -> None:
            for key in self.config.sequences or ():
                archive = raw / f"{key}.zip"
                archive.parent.mkdir(parents=True, exist_ok=True)
                archive.write_bytes(b"zip")

        def download_stream(
            self,
            *,
            admit: Callable[[str], bool] | None = None,
            on_failure: Callable[[str, Exception], None] | None = None,
        ) -> Generator[tuple[str, float], None, None] | None:
            if not self.config.use_stream:
                return None

            def stream() -> Generator[tuple[str, float], None, None]:
                for key in self.config.sequences or ():
                    deadline = time.monotonic() + 2.0
                    while admit is not None and not admit(key):
                        if time.monotonic() > deadline:
                            raise TimeoutError(f"admit deadlocked waiting to admit {key}")
                        time.sleep(0.005)
                    if key == "bad_dl":
                        assert on_failure is not None
                        on_failure(key, RuntimeError("cdn 500"))
                        continue
                    archive = raw / f"{key}.zip"
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    archive.write_bytes(b"zip")
                    yield key, 0.1

            return stream()

        def discover(self) -> list[tuple[SequenceIdentity, Path]]:
            keys = self.config.sequences or ()
            if keys == ("bad_zip",):
                raise RuntimeError("corrupt zip")
            if keys == ("empty/row",):
                return []
            return [(SequenceIdentity("fake", (k.replace("/", "_"),)), raw / f"{k}.zip") for k in keys]

        def raw_files(self, identity: SequenceIdentity, source: Path) -> tuple[Path, ...]:
            return (source,)

        def convert(self, identity: SequenceIdentity, source: Path, *, force: bool) -> Path:
            return tmp_path / "out" / f"{identity.recording_id}.rrd"

        def default_blueprint(self) -> object:
            raise NotImplementedError

        def table_blueprint(self) -> object:
            raise NotImplementedError

    def fake_convert_in_batch(narrowed: object, run_start: object, identity: SequenceIdentity, source: object, version: str) -> ConvertRecord:
        return ConvertRecord(
            dataset="fake",
            recording_id=identity.recording_id,
            converter_version=version,
            started_at="2026-12-08T00:00:00+00:00",
            stage_s={},
            total_s=0.01,
            capture_s=1.0,
            layer_bytes={},
            host="test",
            skipped=False,
            error=None,
        )

    class InProcessPool(ThreadPoolExecutor):
        def __init__(self, max_workers: int, **_: object) -> None:
            super().__init__(max_workers=max_workers)

    real_unlink = paths.unlink_raw

    def flaky_append(path: Path, record: ConvertRecord) -> None:
        if "fail_timing" in record.recording_id:
            raise PermissionError("NFS EACCES")
        append_record(path, record)

    def flaky_unlink(path: Path, *, root: Path) -> Path:
        if path.name == "fail_unlink.zip":
            raise PermissionError("unlink EACCES")
        return real_unlink(path, root=root)

    monkeypatch.setattr(tier_api, "ProcessPoolExecutor", InProcessPool)
    monkeypatch.setattr(tier_api, "convert_in_batch", fake_convert_in_batch)
    monkeypatch.setattr(tier_api, "append_record", flaky_append)
    monkeypatch.setattr(paths, "unlink_raw", flaky_unlink)

    # Streamed path with ahead=0 (1 archive at a time): any leaked release after callback errors deadlocks admit.
    rows = [
        RemoteSequence("fail_timing", 20, ("fail_timing.zip",)),
        RemoteSequence("fail_unlink", 20, ("fail_unlink.zip",)),
        RemoteSequence("bad_dl", 20, ("bad_dl.zip",)),
        RemoteSequence("bad_zip", 20, ("bad_zip.zip",)),
        RemoteSequence("empty/row", 20, ("empty/row.zip",)),
        RemoteSequence("good/a", 20, ("good/a.zip",)),
    ]
    cfg = tier_api.Config(catalog_url="rerun+http://127.0.0.1:1", tier="small", processes=2, ahead=0, batch_gb=1.0)
    run_start = start_run(cfg, source=Path(__file__), environment=RUN_ENVIRONMENT)
    overlap = tier_api.convert_overlapped(FakeConfig(use_stream=True), rows, cfg, run_start)

    assert sorted(overlap.failed) == ["bad_dl", "bad_zip", "fail_unlink", "fake__fail_timing"]
    assert not (raw / "good/a.zip").exists()
    assert not (raw / "good").exists()  # removed archive's own empty parent was pruned
    assert (raw / "fail_timing.zip").is_file()  # failed timing record keeps its raw file
    assert unrelated_empty.is_dir()  # pre-existing unrelated empty dir stays intact
    assert (raw / "symlink_to_empty").is_symlink() and outside_empty.is_dir()  # symlink untouched

    # Batched path with ahead=0 (Semaphore(1)): a callback exception on batch 1 must still release batch 2.
    batched_rows = [
        RemoteSequence("fail_timing", 2_000_000_000, ("fail_timing.zip",)),
        RemoteSequence("good/b", 2_000_000_000, ("good/b.zip",)),
    ]
    batched_out: list[tier_api.Overlap] = []
    thread = threading.Thread(
        target=lambda: batched_out.append(tier_api.convert_overlapped(FakeConfig(use_stream=False), batched_rows, cfg, run_start)),
        daemon=True,
    )
    thread.start()
    thread.join(timeout=5.0)
    assert not thread.is_alive(), "batched convert_overlapped deadlocked after callback exception"
    assert batched_out[0].failed == ["fake__fail_timing"]
    assert not (raw / "good/b.zip").exists() and not (raw / "good").exists()
