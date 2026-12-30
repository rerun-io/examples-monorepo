"""The app without a GPU: what the page says before a run, and how a run starts, waits, stops and fails."""

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import pytest
import torch

from h3_edit.gradio_ui import app as module
from h3_edit.gradio_ui.app import build, release_when_idle, request_stop, run_app, show_plan
from h3_edit.gradio_ui.files import AppFiles
from h3_edit.video import VideoWriter


def page(name: str) -> gr.Request:
    request: gr.Request = gr.Request()
    request.session_hash = name
    return request


PAGE: gr.Request = page("page")


@pytest.fixture(autouse=True)
def folders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> AppFiles:
    """No test touches the home folder."""
    files: AppFiles = AppFiles(tmp_path / "results", tmp_path / "cache")
    monkeypatch.setattr(module, "FILES", files)
    return files


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> str:
    path: Path = tmp_path_factory.mktemp("clip") / "in.mp4"
    with VideoWriter(path, (640, 360), fps=24.0) as writer:
        writer.write(torch.full((30, 3, 360, 640), 200, dtype=torch.uint8))
    return str(path)


SETTINGS: tuple[Any, ...] = ("1:1", 0.5, 0, 0, 0, 0, "", 1, "fast")


def test_the_page_builds() -> None:
    assert isinstance(build(), gr.Blocks)


def test_the_plan_shows_the_shape_and_the_time(clip: str) -> None:
    picture, line = show_plan(clip, *SETTINGS)
    assert isinstance(picture, np.ndarray) and picture.shape == (640, 640, 3)
    assert picture[320, 320].tolist() == pytest.approx([200] * 3, abs=4) and picture[20, 20].max() < 90
    assert "640 × 640" in line and "30 frames" in line


def test_a_shape_that_adds_nothing_is_said_in_words(clip: str) -> None:
    _, line = show_plan(clip, "16:9", *SETTINGS[1:])
    assert "margin" in line


def last(updates: Iterator[Any]) -> Any:
    return list(updates)[-1]


def test_a_finished_run_gives_the_file(clip: str, monkeypatch: pytest.MonkeyPatch, folders: AppFiles) -> None:
    """The result stays in a private folder of its own; the page gets a copy, because Gradio shows files of its cache only."""

    def fake(config: Any, _models: Any, _on_stage: Any) -> Path:
        (config.output_dir / "video.mp4").write_bytes(b"made up")
        return config.output_dir / "video.mp4"

    monkeypatch.setattr(module, "run", fake)
    values: list[Any] = [update[2].get("value") for update in run_app(clip, *SETTINGS, request=PAGE)]
    (shown,) = [Path(value) for value in values if value]
    assert shown.read_bytes() == b"made up" and shown.name == "video.mp4" and shown.is_relative_to(folders.cache)
    (run,) = folders.results.iterdir()
    assert (run / "video.mp4").is_file() and run.stat().st_mode & 0o777 == 0o700 and folders.results.stat().st_mode & 0o777 == 0o700


def test_an_upload_that_is_gone_is_said_in_words(tmp_path: Path) -> None:
    """The page was open for more than a day."""
    gone: str = str(tmp_path / "cache/gone.mp4")
    assert "again" in show_plan(gone, *SETTINGS)[1] and "again" in last(run_app(gone, *SETTINGS, request=PAGE))[1]


def test_an_error_reaches_the_page_and_leaves_no_folder(clip: str, monkeypatch: pytest.MonkeyPatch, folders: AppFiles) -> None:
    """Also when the clean-up after it fails."""

    def broken(*_: Any) -> Path:
        monkeypatch.setattr(AppFiles, "used", lambda *_: Path("no/such/file").touch())
        raise ValueError("no good")

    monkeypatch.setattr(module, "run", broken)
    assert last(run_app(clip, *SETTINGS, request=PAGE))[1] == "Failed: no good"
    assert not list(folders.results.iterdir())


def endless(_config: Any, _models: Any, on_stage: Any) -> Path:
    while True:
        on_stage("drawing")
        time.sleep(0.01)


def test_stop_ends_the_run(clip: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "run", endless)
    updates = run_app(clip, *SETTINGS, request=PAGE)
    next(updates)
    request_stop(PAGE)
    assert "Stopped" in last(updates)[1]


def test_no_video_is_said_in_words() -> None:
    assert "video first" in last(run_app(None, *SETTINGS, request=PAGE))[1]


def test_other_programs_see_when_the_app_is_used(clip: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, folders: AppFiles) -> None:
    """From the first step to the last, also when the user changes a setting meanwhile."""
    state: Path = tmp_path / "state"
    monkeypatch.setenv("H3_APP_STATE", str(state))
    seen: list[str] = []

    def look(*_: Any) -> Path:
        show_plan(None, *SETTINGS)
        seen.append(state.read_text())
        return tmp_path / "result.mp4"

    monkeypatch.setattr(AppFiles, "used", look)
    monkeypatch.setattr(AppFiles, "for_page", look)
    monkeypatch.setattr(module, "run", look)
    list(run_app(clip, *SETTINGS, request=PAGE))
    assert seen == ["running"] * 4 and state.read_text() == "idle"


def test_idle_models_leave_the_ram_but_not_during_a_run(monkeypatch: pytest.MonkeyPatch) -> None:
    released: list[bool] = []
    monkeypatch.setattr(module.Models, "release", lambda _self: released.append(True))
    release_when_idle(0.0).join()
    assert released == [True]
    old, new = release_when_idle(0.02), release_when_idle(0.05)  # another run came and went: its own timer counts now
    old.join()
    assert released == [True]
    new.join()
    assert released == [True, True]
    with module.RUNNER.open_run("page"):
        release_when_idle(0.0).join()
    with module.RUNNER.lock:  # the last step of a closed page
        timer = release_when_idle(0.0)
        time.sleep(0.05)
        assert released == [True, True]
    timer.join()
    assert released == [True, True, True]


def test_a_run_that_cannot_start_is_not_counted_as_open(clip: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("H3_APP_STATE", str(tmp_path / "no/such/folder/state"))
    with pytest.raises(FileNotFoundError):
        list(run_app(clip, *SETTINGS, request=PAGE))
    assert not module.RUNNER.open_runs


def test_a_closed_page_does_not_keep_the_models_in_the_ram(clip: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The step that still runs can take longer than the wait for the release; so the wait begins again when the worker ends."""
    waits: list[bool] = []
    monkeypatch.setattr(module, "run", endless)
    monkeypatch.setattr(module, "release_when_idle", lambda: waits.append(bool(module.RUNNER.open_runs)))
    updates = run_app(clip, *SETTINGS, request=PAGE)
    next(updates)
    updates.close()
    assert waits[0] and not module.RUNNER.open_runs  # the new wait begins before the run is no longer open: no older one can end in between
    assert module.RUNNER.lock.acquire(timeout=5)
    module.RUNNER.lock.release()
    assert waits == [True, False]
