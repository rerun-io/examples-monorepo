"""The Gradio app without a GPU: it shows progress, offers the files, and reports stopped and failed runs."""

import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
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
    monkeypatch.setattr(app, "PUMP_SECONDS", 0.02)
    return app.run_app("person.jpg", 7, "landscape", False, True, False, False, True, Results(), page(name))


def slot_is_free() -> bool:
    free: bool = app.SLOT.lock.acquire(timeout=5.0)
    if free:
        app.SLOT.lock.release()
    return free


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


def test_stop_ends_the_run_and_frees_the_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    run = start(monkeypatch, QuickRun(hold=True))
    next(run)
    app.request_stop(page("mine"))
    assert str(list(run)[-1][1]).startswith("Stopped after")
    assert slot_is_free()


def test_stop_on_another_page_does_not_end_this_run(monkeypatch: pytest.MonkeyPatch) -> None:
    run = start(monkeypatch, QuickRun(hold=True))
    next(run)
    app.request_stop(page("other"))
    assert all(not str(next(run)[1]).startswith("Stop") for _ in range(10))
    run.close()
    assert slot_is_free()


def test_stop_on_a_waiting_page_ends_only_its_own_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    quick: QuickRun = QuickRun(hold=True)
    running, waiting = start(monkeypatch, quick, "first"), start(monkeypatch, quick, "second")
    next(running)
    assert str(next(waiting)[1]).startswith("Waiting")
    app.request_stop(page("second"))
    assert list(waiting)[-1][1] == "Stopped."
    assert not str(next(running)[1]).startswith("Stop")
    running.close()
    assert slot_is_free()
    assert app.SLOT.stops == set()


def test_stop_ends_every_run_of_its_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """Spin pressed twice: one run works, one waits."""
    quick: QuickRun = QuickRun(hold=True)
    running, waiting = start(monkeypatch, quick), start(monkeypatch, quick)
    next(running)
    next(waiting)
    app.request_stop(page("mine"))
    assert list(waiting)[-1][1] == "Stopped."
    assert str(list(running)[-1][1]).startswith("Stopped after")


def test_waiting_runs_and_stop_do_not_stand_in_gradios_queue() -> None:
    """A run that waits there has no stop event yet, and a Stop that waits there comes too late."""
    events = {function.name: function for function in app.build(examples=[]).fns.values()}
    assert not events["request_stop"].queue
    assert events["run_app"].concurrency_limit is None


def test_one_run_too_many_is_told_so_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    quick: QuickRun = QuickRun(hold=True)
    runs = [start(monkeypatch, quick, str(number)) for number in range(app.MAX_RUNS)]
    for run in runs:
        next(run)
    (step,) = list(start(monkeypatch, quick, "late"))
    assert "Too many" in str(step[1])
    for run in reversed(runs):
        run.close()
    assert slot_is_free()


def test_runs_that_come_at_the_same_moment_are_counted_one_by_one(monkeypatch: pytest.MonkeyPatch) -> None:
    class SlowSet(set[object]):
        def __len__(self) -> int:
            count: int = super().__len__()
            time.sleep(0.05)  # the other pages look now
            return count

    monkeypatch.setattr(app.SLOT, "stops", SlowSet())
    quick: QuickRun = QuickRun(hold=True)
    runs = [start(monkeypatch, quick, str(number)) for number in range(app.MAX_RUNS + 3)]
    with ThreadPoolExecutor(len(runs)) as pool:
        lines: list[str] = [str(step[1]) for step in pool.map(next, runs)]
    for run in runs:
        run.close()
    assert sum("Too many" in line for line in lines) == 3
    assert slot_is_free()


@pytest.mark.parametrize("broken", ["threading.Thread.start", "photo_spin.gradio_ui.app.free_gpu"])
def test_an_error_around_the_run_frees_the_slot(monkeypatch: pytest.MonkeyPatch, broken: str) -> None:
    def fail(*_: object) -> None:
        raise RuntimeError("broken")

    run = start(monkeypatch, QuickRun())
    with monkeypatch.context() as patch:
        patch.setattr(broken, fail)
        if broken.endswith("start"):
            with pytest.raises(RuntimeError, match="broken"):
                list(run)
        else:
            assert list(run)[-1][1] == "Failed: broken"
    assert slot_is_free()
    assert app.SLOT.stops == set()


def test_results_cannot_be_fetched_by_path() -> None:
    assert not any(app.RUNS_DIR.is_relative_to(path) for path in app.SERVED)
    assert any(app.EXAMPLES_DIR.is_relative_to(path) for path in app.SERVED)


def test_a_failed_run_says_why_and_frees_the_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    steps: list[app.RunYield] = list(start(monkeypatch, QuickRun(error=ValueError("No person found in the photo."))))
    assert steps[-1][1] == "Failed: No person found in the photo."
    assert slot_is_free()


def test_a_closed_page_ends_its_run(monkeypatch: pytest.MonkeyPatch) -> None:
    run = start(monkeypatch, QuickRun(hold=True))
    next(run)
    run.close()  # what Gradio does when the page goes
    assert slot_is_free()
