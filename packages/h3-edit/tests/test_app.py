"""The app without a GPU: what the page says before a run, and how a run starts, waits, stops and fails."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import pytest
import torch

from h3_edit.gradio_ui import app as module
from h3_edit.gradio_ui.app import build, release_when_idle, request_stop, run_app, show_plan
from h3_edit.video import VideoWriter


def page(name: str) -> gr.Request:
    request: gr.Request = gr.Request()
    request.session_hash = name
    return request


PAGE: gr.Request = page("page")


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


def test_a_finished_run_gives_the_file(clip: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    result: Path = tmp_path / "result.mp4"
    result.touch()
    monkeypatch.setattr(module, "run", lambda config, models, on_stage: result)
    files: list[Any] = [update[2].get("value") for update in run_app(clip, *SETTINGS, request=PAGE)]
    assert str(result) in files


def test_an_error_reaches_the_page(clip: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: Any) -> Path:
        raise ValueError("no good")

    monkeypatch.setattr(module, "run", broken)
    assert "no good" in last(run_app(clip, *SETTINGS, request=PAGE))[1]


def test_stop_ends_the_run_of_its_own_page_only(clip: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def endless(_config: Any, _models: Any, on_stage: Any) -> Path:
        while True:
            on_stage("drawing")

    monkeypatch.setattr(module, "run", endless)
    updates = run_app(clip, *SETTINGS, request=PAGE)
    next(updates)
    request_stop(page("another"))
    next(updates)
    assert "Stopped" not in str(next(updates)[1])
    request_stop(PAGE)
    assert "Stopped" in last(updates)[1]
    assert not module.SLOT.lock.locked()


def test_no_video_is_said_in_words() -> None:
    assert "video first" in last(run_app(None, *SETTINGS, request=PAGE))[1]


def test_other_programs_see_when_the_app_is_used(clip: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    state: Path = tmp_path / "state"
    monkeypatch.setenv("H3_APP_STATE", str(state))
    seen: list[str] = []
    monkeypatch.setattr(module, "run", lambda *_: seen.append(state.read_text()) or tmp_path / "result.mp4")
    list(run_app(clip, *SETTINGS, request=PAGE))
    assert seen == ["running"] and state.read_text() == "idle"


def test_idle_models_leave_the_ram_but_not_during_a_run(monkeypatch: pytest.MonkeyPatch) -> None:
    released: list[bool] = []
    monkeypatch.setattr(module.Models, "release", lambda _self: released.append(True))
    release_when_idle(0.0).join()
    assert released == [True]
    timer = release_when_idle(0.05)
    module.SLOT.ended += 1  # another run came and went: its own timer counts now
    timer.join()
    with module.SLOT.lock:
        release_when_idle(0.0).join()
    assert released == [True]
