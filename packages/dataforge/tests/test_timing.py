"""Timing persistence at the public JSONL boundary."""

import subprocess
from pathlib import Path

import pytest
import rerun as rr
from conftest import read_back, recording_properties

from dataforge import paths, writing
from dataforge.apis import convert
from dataforge.datasets.robocap import RobocapConfig, RobocapDataset
from dataforge.identity import SequenceIdentity
from dataforge.timing import ConvertRecord, RegisterRecord, SequenceTimer, append_record, load_records


def test_round_trip_and_accumulated_stages(tmp_path: Path) -> None:
    timer = SequenceTimer()
    with timer.stage("fetch"):
        pass
    with timer.stage("fetch"):
        pass
    record = ConvertRecord("show3d", "show3d__a", "1", timer.started_at, timer.stage_s, timer.total_s, 2.0, {"base": 12}, "host", False)
    path = tmp_path / "timing/convert.jsonl"
    append_record(path, record)
    append_record(path, record)
    assert load_records(path, ConvertRecord) == [record, record]
    assert set(record.stage_s) == {"fetch"}
    assert record.total_s >= record.stage_s["fetch"] >= 0.0


def test_convert_records_written_and_skipped_sequences(tmp_path: Path, monkeypatch) -> None:
    identity = SequenceIdentity("robocap", ("a",))
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(RobocapDataset, "discover", lambda self: [(identity, tmp_path)])

    def fake_convert(self, identity, source, *, force):
        target = paths.rrd_path(tmp_path, layer="base", identity=identity)
        if not writing.should_skip(target, force=force):
            with self.timer.stage("write:base"), writing.atomic_recording(target, recording_id=identity.recording_id, send_properties=False) as recording:
                rr.send_columns(
                    "/value",
                    indexes=[rr.TimeColumn("video_time", duration=[2.0, 5.0])],
                    columns=rr.Scalars.columns(scalars=[0.0, 1.0]),
                    recording=recording,
                )
            self.timer.capture_s = 3.0
        return target

    monkeypatch.setattr(RobocapDataset, "convert", fake_convert)
    convert.main(convert.Config(dataset=RobocapConfig()))

    convert.main(convert.Config(dataset=RobocapConfig()))
    first, second = load_records(tmp_path / "timing/convert.jsonl", ConvertRecord)
    assert first.capture_s == 3.0
    assert second.capture_s is None
    assert first.layer_bytes["base"] > 0
    assert set(first.stage_s) == {"write:base"}
    assert not first.skipped
    assert second.skipped and second.layer_bytes == {} and second.stage_s == {}


def test_failed_conversion_has_a_timing_record(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(RobocapDataset, "discover", lambda self: [(SequenceIdentity("robocap", ("bad",)), tmp_path)])

    def fail(self, identity, source, *, force):
        raise ValueError("broken source")

    monkeypatch.setattr(RobocapDataset, "convert", fail)
    with pytest.raises(SystemExit, match="1 of 1"):
        convert.main(convert.Config(dataset=RobocapConfig()))
    record = load_records(tmp_path / "timing/convert.jsonl", ConvertRecord)[0]
    assert record.error == "ValueError: broken source"
    assert not record.skipped
    assert record.capture_s is None


def test_converter_version_fallback(monkeypatch) -> None:
    for error in (FileNotFoundError("git"), subprocess.CalledProcessError(128, "git")):
        def fail(*_args, error=error, **_kwargs):
            raise error

        monkeypatch.setattr(subprocess, "check_output", fail)
        assert convert.converter_version() == "2"



def test_register_record_round_trip(tmp_path: Path) -> None:
    record = RegisterRecord("sample", "2026-09-25T00:00:00+00:00", {"base": 1.0}, 2.0, 3, 4.0, "host")
    path = tmp_path / "register.jsonl"
    append_record(path, record)
    assert load_records(path, RegisterRecord) == [record]


def test_converter_without_capture_report(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path))
    identity = SequenceIdentity("robocap", ("unreported",))
    monkeypatch.setattr(RobocapDataset, "discover", lambda self: [(identity, tmp_path)])

    def fake_convert(self, identity, source, *, force):
        target = self.targets(identity)["base"]
        with writing.atomic_recording(target, recording_id=identity.recording_id):
            pass
        return target

    monkeypatch.setattr(RobocapDataset, "convert", fake_convert)
    convert.main(convert.Config(dataset=RobocapConfig()))
    record = load_records(tmp_path / "timing/convert.jsonl", ConvertRecord)[0]
    assert not record.skipped
    assert record.capture_s is None


def test_one_scene_prefetch_overlaps_and_failure_is_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from threading import Event

    started = Event()
    first_done = Event()
    prefetched = Event()
    identities = [SequenceIdentity("robocap", (name,)) for name in ("a", "b", "c")]
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(RobocapDataset, "discover", lambda self: [(i, tmp_path) for i in identities])

    def prefetch(self: RobocapDataset, identity: SequenceIdentity, source: Path, *, force: bool) -> None:
        assert force
        if identity == identities[1]:
            started.set()
            assert first_done.wait(3)
            raise OSError("prefetch failed")
        assert identity == identities[2]
        prefetched.set()

    def write(self: RobocapDataset, identity: SequenceIdentity, source: Path, *, force: bool) -> Path:
        if identity == identities[0]:
            assert started.wait(3), "next fetch did not overlap conversion"
            first_done.set()
        else:
            assert identity == identities[2]
            assert prefetched.is_set(), "conversion did not await fetch"
        target = self.targets(identity)["base"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"converted")
        return target

    monkeypatch.setattr(RobocapDataset, "prefetch", prefetch, raising=False)
    monkeypatch.setattr(RobocapDataset, "convert", write)
    with pytest.raises(SystemExit, match="1 of 3"):
        convert.main(convert.Config(dataset=RobocapConfig(), force=True))
    records = load_records(tmp_path / "timing/convert.jsonl", ConvertRecord)
    assert [r.error for r in records] == [None, "OSError: prefetch failed", None]
    assert "prefetch" not in records[0].stage_s
    for record in records[1:]:
        assert record.stage_s["prefetch"] > 0.0
        assert record.stage_s["prefetch_wait"] >= 0.0


@pytest.mark.parametrize("failed", [False, True])
def test_conversion_waits_for_prefetch_completion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed: bool) -> None:
    from concurrent.futures import Future, ThreadPoolExecutor
    from threading import Event

    entered = Event()
    called = Event()
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path))
    dataset = RobocapConfig().setup()
    identity = SequenceIdentity("robocap", ("a",))
    pending = Future()

    def write(self: RobocapDataset, identity: SequenceIdentity, source: Path, *, force: bool) -> Path:
        called.set()
        target = self.targets(identity)["base"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"done")
        return target

    monkeypatch.setattr(RobocapDataset, "convert", write)

    def run() -> ConvertRecord:
        entered.set()
        return convert.convert_one(dataset, identity, tmp_path, force=False, version="test", prefetched=pending)

    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(run)
        try:
            assert entered.wait(2)
            assert not called.wait(0.1)
        finally:
            if failed:
                pending.set_exception(OSError("fetch failed"))
            else:
                pending.set_result(None)
        record = result.result(timeout=3)
    assert called.is_set() is not failed
    assert record.error == ("OSError: fetch failed" if failed else None)
    assert "prefetch_wait" in record.stage_s


@pytest.mark.parametrize("failed", [False, True])
def test_finished_prefetch_has_no_fetch_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed: bool) -> None:
    from concurrent.futures import Future

    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path))
    dataset: RobocapDataset = RobocapDataset(RobocapConfig())
    identity: SequenceIdentity = SequenceIdentity("robocap", ("ready",))
    pending: Future[None] = Future()
    target: Path = dataset.targets(identity)["base"]
    target.parent.mkdir(parents=True)
    target.write_bytes(b"existing")
    monkeypatch.setattr(RobocapDataset, "convert", lambda self, identity, source, *, force: target)
    if failed:
        pending.set_exception(OSError("fetch failed"))
    else:
        pending.set_result(None)
    record: ConvertRecord = convert.convert_one(dataset, identity, tmp_path, force=False, version="test", prefetched=pending)
    assert "fetch" not in record.stage_s
    assert record.error == ("OSError: fetch failed" if failed else None)


def test_parallel_jobs_convert_every_selected_sequence_with_its_own_timer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time

    identities = [SequenceIdentity("robocap", (f"s{i}",)) for i in range(5)]
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(RobocapDataset, "discover", lambda self: [(i, tmp_path) for i in identities])
    running: list[int] = []
    peak: list[int] = [0]
    guard = threading.Lock()

    def slow_convert(self, identity, source, *, force):
        with guard:
            running.append(1)
            peak[0] = max(peak[0], len(running))
        with self.timer.stage("transcode"):
            time.sleep(0.2)
        self.timer.capture_s = float(identity.parts[0][1:])  # each record must keep its own sequence's timer
        with guard:
            running.pop()
        target = paths.rrd_path(tmp_path, layer="base", identity=identity)
        with self.layer_recording(identity, "base", target) as recording:
            rr.send_columns("/value", indexes=[rr.TimeColumn("video_time", duration=[0.0])], columns=rr.Scalars.columns(scalars=[0.0]), recording=recording)
        return target

    monkeypatch.setattr(RobocapDataset, "convert", slow_convert)
    config = convert.Config(dataset=RobocapConfig(), jobs=2, max_sequences=4)
    convert.main(config)
    records = load_records(tmp_path / "timing/convert.jsonl", ConvertRecord)
    assert [r.error for r in records] == [None] * 4
    assert sorted(r.recording_id for r in records) == sorted(i.recording_id for i in identities[:4])
    # Every worker's layers carry the one run identity the command took before dispatching (simplecv.run_record).
    for identity in identities[:4]:
        record = recording_properties(read_back(paths.rrd_path(tmp_path, layer="base", identity=identity)), "run_base")
        assert record["config"] == repr(config) and record["segment"] == identity.recording_id
    assert all(r.capture_s == float(r.recording_id.rsplit("s", 1)[1]) for r in records)
    assert all(r.stage_s["transcode"] >= 0.2 for r in records)
    assert peak[0] == 2


def test_a_forced_rebuild_records_the_new_version_it_wrote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Under ``--force`` the converter writes ``v<stamp>/``; the record names that file's bytes, not a skip."""
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path))
    dataset: RobocapDataset = RobocapDataset(RobocapConfig())
    identity: SequenceIdentity = SequenceIdentity("robocap", ("rebuilt",))
    registered: Path = dataset.targets(identity)["base"]
    registered.parent.mkdir(parents=True)
    registered.write_bytes(b"registered")

    def rebuild(self: RobocapDataset, identity: SequenceIdentity, source: Path, *, force: bool) -> Path:
        target: Path = self.targets(identity, force=force)["base"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"rebuilt")
        return target

    monkeypatch.setattr(RobocapDataset, "convert", rebuild)
    record: ConvertRecord = convert.convert_one(dataset, identity, tmp_path, force=True, version="test")
    assert (record.skipped, record.layer_bytes, record.error) == (False, {"base": len(b"rebuilt")}, None)
    assert registered.read_bytes() == b"registered"
