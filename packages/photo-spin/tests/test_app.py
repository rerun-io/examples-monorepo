"""The Gradio app without a GPU: it shows progress, offers the files, and reports stopped and failed runs."""

import time
from collections.abc import Generator
from pathlib import Path

import gradio as gr
import pytest
import rerun as rr
from gradio_rerun import Rerun

from photo_spin.apis.run import RunResult, SpinConfig
from photo_spin.gradio_ui import app
from photo_spin.h3 import OnStage
from photo_spin.results import Results
from photo_spin.spin import Models
from photo_spin.steps import Steps


class QuickRun:
    """Stands for the run: logs one image, then ends, holds until it is stopped, or fails."""

    def __init__(self, hold: bool = False, error: Exception | None = None) -> None:
        self.hold: bool = hold
        self.error: Exception | None = error
        self.seen: list[SpinConfig] = []

    def __call__(self, config: SpinConfig, _models: Models, _results: Results, on_stage: OnStage) -> RunResult:
        self.seen.append(config)
        rr.log("photo", rr.Points2D([[0.0, 0.0]]))
        on_stage("Drawing, step 1 of 4")
        time.sleep(0.1)
        if self.error is not None:
            raise self.error
        while self.hold:
            on_stage("Drawing, step 2 of 4")
            time.sleep(0.01)
        return RunResult([config.output_dir / "a.mp4"], ["video"])


def page(name: str) -> gr.Request:
    """The request of one open page."""
    return gr.Request(session_hash=name)


def start(monkeypatch: pytest.MonkeyPatch, quick: QuickRun, name: str = "mine") -> Generator[app.RunYield, None, None]:
    monkeypatch.setattr(app, "run", quick)
    monkeypatch.setattr("simplecv.app_runner.PUMP_SECONDS", 0.02)
    return app.run_app("person.jpg", 7, "landscape", False, True, False, False, True, Results(), page(name))


def test_the_app_has_one_streaming_viewer() -> None:
    viewers: list[Rerun] = [block for block in app.build(examples=[]).blocks.values() if isinstance(block, Rerun)]
    assert len(viewers) == 1 and viewers[0].streaming


def test_a_run_without_a_photo_asks_for_one() -> None:
    (step,) = list(app.run_app(None, 7, "auto", True, True, True, False, True, Results(), page("mine")))
    assert step[1] == "Choose a photo first."


def test_a_run_takes_the_settings_shows_progress_and_offers_the_files(monkeypatch: pytest.MonkeyPatch) -> None:
    quick: QuickRun = QuickRun()
    *progress, done, play = list(start(monkeypatch, quick))
    (config,) = quick.seen
    assert (config.image, config.seed, config.orientation, config.steps) == (Path("person.jpg"), 7, "landscape", Steps(False, True, False, False))
    assert any(str(step[1]).startswith("Drawing, step 1 of 4") for step in progress)
    assert any(isinstance(step[0], bytes) and step[0] for step in [*progress, done])
    assert str(done[1]).startswith("Done in")
    files = done[3]
    assert isinstance(files, dict) and isinstance(files["value"], list)
    assert [Path(path).name for path in files["value"]] == ["a.mp4"]
    assert isinstance(play[0], dict)


def test_a_run_with_everything_off_says_so() -> None:
    (step,) = list(app.run_app("person.jpg", 7, "auto", False, False, False, False, True, Results(), page("mine")))
    assert step[1] == "Switch on at least one part."


def test_switching_3d_on_brings_what_it_needs_and_switching_the_video_off_takes_it_away() -> None:
    assert app.fit_switches(None, 7, "auto", False, False, False, True, True, Results(), switched_off=False)[:4] == (False, True, True, True)
    assert app.fit_switches(None, 7, "auto", True, False, True, True, True, Results(), switched_off=True)[:4] == (True, False, False, False)


def test_stop_ends_the_runs_of_its_own_page(monkeypatch: pytest.MonkeyPatch) -> None:
    run = start(monkeypatch, QuickRun(hold=True))
    next(run)
    app.request_stop(page("other"))
    assert all(not str(next(run)[1]).startswith("Stop") for _ in range(10))
    app.request_stop(page("mine"))
    assert [str(value).split(" after")[0] for value in list(run)[-1][1:3]] == ["Stopped", "Stopped."]


def test_waiting_runs_and_stop_do_not_stand_in_gradios_queue() -> None:
    """A run that waits there has no stop event yet, and a Stop that waits there comes too late."""
    events = {function.name: function for function in app.build(examples=[]).fns.values()}
    assert not events["request_stop"].queue
    assert events["run_app"].concurrency_limit is None


def test_results_cannot_be_fetched_by_path() -> None:
    assert not any(app.RUNS_DIR.is_relative_to(path) for path in app.SERVED)
    assert any(app.EXAMPLES_DIR.is_relative_to(path) for path in app.SERVED)


def test_a_failed_run_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    steps: list[app.RunYield] = list(start(monkeypatch, QuickRun(error=ValueError("No person found in the photo."))))
    assert steps[-1][1] == steps[-1][2] == "Failed: No person found in the photo."
