"""The runs of a Gradio app without Gradio and without a GPU: one works, the others wait, and each page stops its own."""

import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from typing import TypeAlias

import pytest
import rerun as rr

from simplecv import app_runner as module
from simplecv.app_runner import MAX_RUNS, AppRunner, Finished, OnStage

Run: TypeAlias = Generator[tuple[bytes | None, str, str | None], None, Finished[str] | None]


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> Generator[AppRunner, None, None]:
    """However a run ends, the next one can begin."""
    monkeypatch.setattr(module, "PUMP_SECONDS", 0.02)
    runner: AppRunner = AppRunner("test")
    yield runner
    assert runner.lock.acquire(timeout=5.0) and not runner.open_runs


def start(runner: AppRunner, work: str = "endless", page: str = "mine") -> Run:
    """What an app does for one press of its button."""

    def run(on_stage: OnStage) -> str:
        rr.log("photo", rr.Points2D([[0.0, 0.0]]))
        on_stage("Drawing, step 1 of 4")
        time.sleep(0.1)
        while work == "endless":
            on_stage("Drawing, step 2 of 4")
            time.sleep(0.01)
        if work == "broken":
            raise ValueError("No person found.")
        return "a.mp4"

    with runner.open_run(page) as stop:
        return (yield from runner.stream(stop, run, lambda data, status, summary: (data, status, summary)))


def test_a_run_shows_its_progress_and_its_recording_and_gives_the_result(runner: AppRunner) -> None:
    run, steps = start(runner, "good"), []
    with pytest.raises(StopIteration) as end:
        while True:
            steps.append(next(run))
    assert any(status.startswith("Drawing, step 1 of 4 (") for _, status, _ in steps)
    assert end.value.value.result == "a.mp4" and end.value.value.seconds >= 0.1
    assert end.value.value.rest or any(data for data, _, _ in steps)


def test_stop_ends_every_run_of_its_own_page_and_no_other(runner: AppRunner) -> None:
    """The button pressed twice on one page, where one run works and one waits, and once on another page."""
    running, waiting, other = start(runner), start(runner), start(runner, page="other")
    next(running)
    assert next(waiting)[1].startswith("Waiting") and next(other)[1].startswith("Waiting")
    runner.stop_page("other")
    assert list(other)[-1][1] == "Stopped."
    assert all(not next(run)[1].startswith("Stop") for run in [running, waiting] * 5)
    runner.stop_page("mine")
    assert list(waiting)[-1][1] == "Stopped."
    last: tuple[bytes | None, str, str | None] = list(running)[-1]
    assert last[1].startswith("Stopped after") and last[2] == "Stopped."


def test_a_waiting_run_that_was_stopped_never_starts(runner: AppRunner) -> None:
    """The run before it ends between the Stop and the next look at the slot."""
    waiting: Run = start(runner, "good")
    with runner.lock:
        assert next(waiting)[1].startswith("Waiting")
        runner.stop_page("mine")
    assert [status for _, status, _ in waiting] == ["Stopped."]


def test_runs_that_come_at_the_same_moment_are_counted_one_by_one(runner: AppRunner) -> None:
    """Those that are too many are told so at once. A closed page ends its run."""

    class SlowSet(set[object]):
        def __len__(self) -> int:
            count: int = super().__len__()
            time.sleep(0.05)  # the other pages look now
            return count

    runner.open_runs = SlowSet()  # type: ignore[assignment]
    runs: list[Run] = [start(runner, page=str(number)) for number in range(MAX_RUNS + 3)]
    with ThreadPoolExecutor(len(runs)) as pool:
        lines: list[str] = [status for _, status, _ in pool.map(next, runs)]
    for run in runs:
        run.close()  # what Gradio does when the page goes
    assert sum("Too many" in line for line in lines) == 3


def test_an_error_in_the_run_or_after_it_is_said_in_words(runner: AppRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object, **__: object) -> None:
        raise RuntimeError("no memory")

    assert list(start(runner, "broken"))[-1][1:] == ("Failed: No person found.",) * 2
    with monkeypatch.context() as patch:
        patch.setattr(module, "free_gpu", fail)
        assert list(start(runner, "good"))[-1][1] == "Failed: no memory"
    for broken in ("threading.Thread.start", "rerun.RecordingStream", "rerun.RecordingStream.binary_stream"):
        with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="no memory"):
            patch.setattr(broken, fail)
            list(start(runner, "good"))
        assert not runner.lock.locked()
