"""Tests for the ``RerunTyroConfig.__post_init__`` sink selection logic.

The ``live`` + ``save`` combination must fan out to both a spawned viewer and a
``.rrd`` file via ``set_sinks`` (the realtime-logging use case), while every
pre-existing mode (save-only, plain spawn, connect, serve, headless) keeps its
prior behavior. All Rerun side effects are spied so no viewer is launched.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import rerun as rr
from rerun.chunk import RrdReader

from simplecv.rerun_log_utils import RerunTyroConfig, file_batcher_config


@pytest.fixture
def rr_spy(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    calls: dict[str, list[Any]] = {
        "spawn": [],
        "set_sinks": [],
        "save": [],
        "connect_grpc": [],
        "serve_grpc": [],
        "grpc_sink": [],
        "file_sink": [],
    }
    monkeypatch.setattr(rr, "init", lambda **kw: None)
    # __post_init__ stores this in a `rr.RecordingStream`-typed attr (beartype-checked).
    monkeypatch.setattr(rr, "get_global_data_recording", lambda: MagicMock(spec=rr.RecordingStream))
    monkeypatch.setattr(rr, "spawn", lambda **kw: calls["spawn"].append(kw))
    monkeypatch.setattr(rr, "set_sinks", lambda *sinks, **kw: calls["set_sinks"].append(list(sinks)))
    monkeypatch.setattr(rr, "save", lambda path, *a, **kw: calls["save"].append(path))
    monkeypatch.setattr(rr, "connect_grpc", lambda *a, **kw: calls["connect_grpc"].append(kw))
    monkeypatch.setattr(rr, "serve_grpc", lambda *a, **kw: calls["serve_grpc"].append(kw))
    monkeypatch.setattr(rr, "serve_web_viewer", lambda *a, **kw: None)
    monkeypatch.setattr(rr, "GrpcSink", lambda url=None: calls["grpc_sink"].append(url) or ("grpc", url))
    monkeypatch.setattr(rr, "FileSink", lambda path: calls["file_sink"].append(path) or ("file", path))
    return calls


def test_live_and_save_fans_out_to_both_sinks(rr_spy: dict[str, list[Any]], tmp_path: Path) -> None:
    save = tmp_path / "out.rrd"
    RerunTyroConfig(save=save, live=True, port=9999)

    assert len(rr_spy["spawn"]) == 1
    assert rr_spy["spawn"][0]["connect"] is False
    assert rr_spy["spawn"][0]["port"] == 9999
    assert len(rr_spy["set_sinks"]) == 1
    assert rr_spy["grpc_sink"] == ["rerun+http://127.0.0.1:9999/proxy"]
    assert rr_spy["file_sink"] == [str(save)]
    assert rr_spy["save"] == []  # not the file-only path


def test_save_only_stays_file_only(rr_spy: dict[str, list[Any]], tmp_path: Path) -> None:
    save = tmp_path / "out.rrd"
    RerunTyroConfig(save=save, live=False)

    assert rr_spy["save"] == [save]
    assert rr_spy["set_sinks"] == []
    assert rr_spy["spawn"] == []


def test_live_without_save_spawns_plain_viewer(rr_spy: dict[str, list[Any]]) -> None:
    RerunTyroConfig(live=True, port=4321)  # no save -> ordinary viewer, no sinks

    assert len(rr_spy["spawn"]) == 1
    assert rr_spy["spawn"][0]["port"] == 4321
    assert "connect" not in rr_spy["spawn"][0]
    assert rr_spy["set_sinks"] == []


def test_headless_save_live_is_file_only(rr_spy: dict[str, list[Any]], tmp_path: Path) -> None:
    save = tmp_path / "out.rrd"
    RerunTyroConfig(save=save, live=True, headless=True)

    assert rr_spy["save"] == [save]
    assert rr_spy["set_sinks"] == []
    assert rr_spy["spawn"] == []


def test_new_fields_have_backwards_compatible_defaults() -> None:
    field_defaults = {f.name: f.default for f in RerunTyroConfig.__dataclass_fields__.values()}
    assert field_defaults["live"] is False
    assert field_defaults["port"] == 9876


def test_save_only_writes_few_large_chunks(tmp_path: Path) -> None:
    """A file holds a steady per-frame log in a few chunks, not one per 200 ms batcher tick: the viewer walks every
    chunk of a file it opens by path on every frame (re_viewer 0.42 prefetch), so tiny chunks cost frame time."""
    save = tmp_path / "out.rrd"
    config = RerunTyroConfig(application_id="tyro-file-batcher", save=save)
    for i in range(120):  # ~1.2 s of a 100 Hz log: six default ticks
        rr.set_time("frame", sequence=i)
        rr.log("/stats/value", rr.Scalars(float(i)))
        time.sleep(0.01)
    config.rec_stream.disconnect()

    chunks = [chunk for chunk in RrdReader(save).stream().to_chunks() if str(chunk.entity_path) == "/stats/value"]
    assert [chunk.num_rows for chunk in chunks] == [120], "one chunk, and it holds every row logged before the disconnect"


def test_the_file_batcher_keeps_a_flush_tick_set_in_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """``RERUN_FLUSH_TICK_SECS`` is the user's own answer to the same question, so the file default must not replace it."""
    monkeypatch.delenv("RERUN_FLUSH_TICK_SECS", raising=False)
    assert file_batcher_config().flush_tick.total_seconds() == 30.0
    monkeypatch.setenv("RERUN_FLUSH_TICK_SECS", "0.05")
    assert file_batcher_config().flush_tick.total_seconds() == 0.05


def test_save_only_without_recording_id_uses_the_default_recording_id(tmp_path: Path) -> None:
    """With no ``recording_id``, a file-only save logs to the id ``rr.init`` picks (derived from the multiprocessing
    authkey), so ``multiprocessing`` workers that save files keep sharing one recording."""
    config = RerunTyroConfig(application_id="tyro-default-id", save=tmp_path / "out.rrd")
    file_recording_id = config.rec_stream.get_recording_id()
    config.rec_stream.disconnect()

    rr.init("tyro-default-id")
    assert file_recording_id == rr.get_recording_id()


def test_save_only_inside_another_recording_keeps_its_own_id_and_file(tmp_path: Path) -> None:
    """Built while another recording is the thread's active one, a file-only save still pins its ``recording_id`` and
    writes what its own stream logs: the id lookup and ``rr.save`` both resolve the active recording first."""
    save = tmp_path / "out.rrd"
    with rr.RecordingStream("tyro-outer", recording_id="OUTER"):
        config = RerunTyroConfig(application_id="tyro-nested", recording_id="PINNED", save=save)
        config.rec_stream.set_time("frame", sequence=0)
        config.rec_stream.log("/stats/value", rr.Scalars(1.0))
        config.rec_stream.disconnect()

    assert config.rec_stream.get_recording_id() == "PINNED"
    assert [chunk.num_rows for chunk in RrdReader(save).stream().to_chunks() if str(chunk.entity_path) == "/stats/value"] == [1]



@pytest.mark.parametrize("installed", [True, False])
def test_spawn_prefers_rerun_canonical_on_path(rr_spy: dict[str, list[Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, installed: bool) -> None:
    if installed:
        viewer = tmp_path / "rerun-canonical"
        viewer.write_text("#!/bin/sh\n")
        viewer.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    RerunTyroConfig()

    assert rr_spy["spawn"][0]["executable_name"] == ("rerun-canonical" if installed else "rerun")


@pytest.mark.parametrize("live", [False, True])
def test_a_save_under_a_missing_directory_gets_its_directory(rr_spy: dict[str, list[Any]], tmp_path: Path, live: bool) -> None:
    """Tools build this config while tyro parses their CLI, before they make any output directory (person_to_4d's
    fdanyone-run failed with "Failed to create file" on a fresh output root)."""
    save = tmp_path / "fresh" / "runs" / "out.rrd"
    RerunTyroConfig(save=save, live=live, port=9999)

    assert save.parent.is_dir()


def test_rebind_moves_the_file_to_the_new_recording_id(tmp_path: Path) -> None:
    """A run that learns its id after the flags are parsed (fdanyone-run's segment id) rebinds: the saved file holds only
    the new recording, with what was logged after the rebind."""
    save = tmp_path / "out.rrd"
    previous = rr.get_global_data_recording()
    config = RerunTyroConfig(application_id="tyro-rebind", recording_id="PARSED", save=save)
    try:
        stream = config.rebind("segment-abc123")
        stream.set_time("frame", sequence=0)
        stream.log("/stats/value", rr.Scalars(1.0))
        stream.disconnect()
    finally:
        rr.set_global_data_recording(previous)  # rebind makes its stream the global default; later tests expect none

    reader = RrdReader(save)
    assert [store.recording_id for store in reader.recordings()] == ["segment-abc123"]
    assert config.rec_stream is stream and config.recording_id == "segment-abc123"
    assert [chunk.num_rows for chunk in reader.stream().to_chunks() if str(chunk.entity_path) == "/stats/value"] == [1]


@pytest.mark.parametrize(("flags", "expected"), [
    ({"live": True}, ["grpc"]),
    ({"save": "x.rrd", "live": True}, ["grpc", "file"]),
    ({"save": "x.rrd"}, ["file"]),
    ({"connect": True, "headless": True}, ["grpc"]),
    ({"connect": True, "save": "x.rrd"}, ["grpc"]),  # __post_init__ connects and ignores save: rebind keeps that
    ({"save": "x.rrd", "live": True, "headless": True}, ["file"]),
    ({"serve": True}, ["serve"]),
])  # fmt: skip
def test_rebind_keeps_the_config_sinks(rr_spy: dict[str, list[Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: dict[str, Any], expected: list[str]) -> None:
    sinks: list[list[Any]] = []
    monkeypatch.setattr(rr.RecordingStream, "set_sinks", lambda self, *given: sinks.append(list(given)))
    monkeypatch.setattr(rr.RecordingStream, "serve_grpc", lambda self, **_: sinks.append([("serve", None)]))
    if "save" in flags:
        flags = {**flags, "save": tmp_path / flags["save"]}
    RerunTyroConfig(port=9999, **flags).rebind("segment-abc123")

    assert [kind for kind, _ in sinks[0]] == expected
