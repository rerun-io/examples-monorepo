"""A stopped run leaves nothing behind: the next run starts only after it ended, and Stop stops a run Gradio left open."""

import logging
import threading
import time
from pathlib import Path

import pytest

from fdanyone.errors import RunCancelled
from fdanyone.model.denoise import STEP_HOOKS
from fdanyone_rerun.core import RunConfig, observers
from fdanyone_rerun.gradio_ui import app
from fdanyone_rerun.gradio_ui.camera_layouts import DEFAULT_LAYOUT


def test_a_run_after_a_stop_waits_for_the_stopped_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fdanyone_rerun.core import _ProgressHandler

    runs: list[tuple[float, float]] = []

    class BlockingStreamer:
        """A run that holds upstream's observers until it is stopped, then takes a while to clean up."""

        def __init__(self, _config: RunConfig, _recording: object, previews: bool, person: object = None) -> None:
            self.stop: threading.Event = threading.Event()
            self.messages: list[str] = []
            self.person_summary: None = None
            self.person_error: None = None
            self.views_kept: int = 0
            self.final_layout: None = None

        def on_stage(self, *_args: object) -> None:
            if self.stop.is_set():
                raise RunCancelled("stopped")

        def run(self) -> None:
            start: float = time.perf_counter()
            if runs:  # a second run: the first run's observers must be gone by now
                progress: logging.Logger = logging.getLogger("fdanyone.progress")
                assert STEP_HOOKS == [] and not any(isinstance(handler, _ProgressHandler) for handler in progress.handlers)
            else:
                with observers(self.on_stage, lambda *_: None):
                    self.stop.wait(10)
                    time.sleep(0.3)  # cleanup after the stop, longer than one slot wait: the slot must stay taken
            runs.append((start, time.perf_counter()))

    monkeypatch.setattr(app, "RunStreamer", BlockingStreamer)
    monkeypatch.setattr(app, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(app, "PUMP_SECONDS", 0.05)
    video: str = str(tmp_path / "clip.mp4")
    first = app.run_app(video, DEFAULT_LAYOUT, 42, False, 100, False)
    assert str(next(first)[1]).endswith(" s)")
    first.close()  # a closed page ends the request, which closes its generator
    statuses: list[str] = [str(step[1]) for step in app.run_app(video, DEFAULT_LAYOUT, 42, False, 100, False)]
    assert statuses[0] == "Waiting for the previous run to stop…"
    assert statuses[-1].startswith("Done")
    (_, first_end), (second_start, _) = runs
    assert second_start >= first_end  # no overlap
    assert list(app.stop_status()) == ["Stopped."]


def test_stop_stops_a_run_whose_generator_gradio_left_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Gradio's cancel does not close the run's generator: the Stop handler must set the run's stop event itself."""

    class WaitingStreamer:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.stop: threading.Event = threading.Event()
            self.messages: list[str] = []
            self.person_summary: None = None
            self.person_error: None = None
            self.views_kept: int = 0
            self.final_layout: None = None

        def run(self) -> None:
            if not self.stop.wait(10):
                raise AssertionError("never stopped")
            raise RunCancelled("stopped")

    monkeypatch.setattr(app, "RunStreamer", WaitingStreamer)
    monkeypatch.setattr(app, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(app, "PUMP_SECONDS", 0.05)
    run = app.run_app(str(tmp_path / "clip.mp4"), DEFAULT_LAYOUT, 42, True, 100, False)
    assert str(next(run)[1]).endswith(" s)")  # the newest progress line and the seconds so far
    # The generator stays suspended, as after a Gradio cancel: only the Stop handler's event can stop the worker.
    started: float = time.perf_counter()
    assert list(app.stop_status())[-1] == "Stopped."
    assert time.perf_counter() - started < 5.0
    run.close()
