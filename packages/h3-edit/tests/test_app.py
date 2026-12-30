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
    def broken(*_: Any) -> Path:
        raise ValueError("no good")

    monkeypatch.setattr(module, "run", broken)
    assert "no good" in last(run_app(clip, *SETTINGS, request=PAGE))[1]
    assert not list(folders.results.iterdir())


def endless(_config: Any, _models: Any, on_stage: Any) -> Path:
    while True:
        on_stage("drawing")
        time.sleep(0.01)


def test_stop_ends_the_run_of_its_own_page_only(clip: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "run", endless)
    updates = run_app(clip, *SETTINGS, request=PAGE)
    next(updates)
    request_stop(page("another"))
    next(updates)
    assert "Stopped" not in str(next(updates)[1])
    request_stop(PAGE)
    assert "Stopped" in last(updates)[1]


def test_no_video_is_said_in_words() -> None:
    assert "video first" in last(run_app(None, *SETTINGS, request=PAGE))[1]


def test_other_programs_see_when_the_app_is_used(clip: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    state: Path = tmp_path / "state"
    monkeypatch.setenv("H3_APP_STATE", str(state))
    seen: list[str] = []
    (tmp_path / "result.mp4").touch()
    monkeypatch.setattr(module, "run", lambda *_: seen.append(state.read_text()) or tmp_path / "result.mp4")
    list(run_app(clip, *SETTINGS, request=PAGE))
    assert seen == ["running"] and state.read_text() == "idle"


def test_idle_models_leave_the_ram_but_not_during_a_run(monkeypatch: pytest.MonkeyPatch) -> None:
    released: list[bool] = []
    monkeypatch.setattr(module.Models, "release", lambda _self: released.append(True))
    release_when_idle(0.0).join()
    assert released == [True]
    timer = release_when_idle(0.05)
    module.RUNNER.ended += 1  # another run came and went: its own timer counts now
    timer.join()
    with module.RUNNER.lock:  # the last step of a closed page can take longer than the wait
        release_when_idle(0.02).join()
        time.sleep(0.05)
        assert released == [True]
    deadline: float = time.monotonic() + 5
    while released != [True, True]:
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_a_run_that_cannot_start_is_not_counted_as_open(clip: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("H3_APP_STATE", str(tmp_path / "no/such/folder/state"))
    with pytest.raises(FileNotFoundError):
        list(run_app(clip, *SETTINGS, request=PAGE))
    assert not module.RUNNER.open_runs


def test_a_closed_page_ends_its_run_and_starts_the_wait_for_the_release(clip: str, monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[bool] = []
    monkeypatch.setattr(module, "run", endless)
    monkeypatch.setattr(module, "release_when_idle", lambda: waits.append(True))
    updates = run_app(clip, *SETTINGS, request=PAGE)
    next(updates)
    updates.close()
    assert waits == [True] and not module.RUNNER.open_runs
    assert module.RUNNER.lock.acquire(timeout=5)
    module.RUNNER.lock.release()
