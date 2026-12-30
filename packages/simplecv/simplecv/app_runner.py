"""The runs of a Gradio app: one worker thread at a time, whose Rerun recording streams into the page while it works.

Nothing here knows Gradio: an app gives a function that arranges the three things a page shows (the recording's bytes, the
status and the summary) into its own outputs.
"""

import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import Generic, TypeAlias, TypeVar

import rerun as rr

from simplecv.gpu_memory import free_gpu

# Beartype runs only under pytest; its violations must not become a message in the page.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()

MAX_RUNS: int = 8
"""Runs that are open at once: one works, the others wait in :meth:`AppRunner.stream`, where they show it and Stop reaches them."""
PUMP_SECONDS: float = 0.2
"""How often new recording bytes go to the viewer."""

OnStage: TypeAlias = Callable[[str], None]
"""Called with one line at every step of a run; what it raises ends the run."""
Result = TypeVar("Result")
Shown = TypeVar("Shown")


class RunStopped(Exception):
    """The user pressed Stop, or closed the page."""


@dataclass(frozen=True, slots=True)
class Finished(Generic[Result]):
    """A run that came to its end."""

    result: Result
    """What the work returned."""
    seconds: float
    """How long it took, without the wait for other runs."""
    rest: bytes | None
    """The last bytes of the recording, for the viewer."""


class AppRunner:
    """One run at a time. The worker frees the slot when it has really ended, which can be after its page has gone."""

    def __init__(self, name: str) -> None:
        self.name: str = name
        """Of the app: the recordings' application id."""
        self.lock: threading.Lock = threading.Lock()
        """Held by the run that works."""
        self.open_runs: set[tuple[str | None, threading.Event]] = set()
        """The page and the stop event of every open run, so that Stop ends only runs of the page that pressed it."""
        self.ended: int = 0
        """Runs that are no longer open."""
        self._open_lock: threading.Lock = threading.Lock()

    def stop_page(self, page: str | None) -> None:
        """Ask all runs of a page to stop, the waiting ones too. A run reports it itself, at its next step."""
        with self._open_lock:
            for owner, stop in self.open_runs:
                if owner == page:
                    stop.set()

    def stream(
        self, page: str | None, work: Callable[[OnStage], Result], show: Callable[[bytes | None, str, str | None], Shown]
    ) -> Generator[Shown, None, Finished[Result] | None]:
        """Wait for the slot, do the work in a thread, and show its progress until it ends.

        Args:
            page: Whose run this is.
            work: Does the run. What it logs to the current recording goes to the page; its calls of ``on_stage`` end it after a Stop.
            show: Arranges the recording's new bytes, the status and the summary (None: no change) for the page.

        Yields:
            What ``show`` returns.

        Returns:
            The end of the run; None when it was stopped, failed or did not start. The page knows why then.
        """
        stop: threading.Event = threading.Event()
        with self._open_lock:
            is_open: bool = len(self.open_runs) < MAX_RUNS
            if is_open:
                self.open_runs.add((page, stop))
        if not is_open:
            yield show(None, "Too many runs are waiting. Try again in a few minutes.", None)
            return None
        try:
            while not self.lock.acquire(timeout=PUMP_SECONDS):
                if stop.is_set():
                    yield show(b"", "Stopped.", None)
                    return None
                yield show(b"", "Waiting for the previous run to end…", None)
            return (yield from self._pump(stop, work, show))
        finally:
            stop.set()  # a closed page ends this generator: its worker stops at the next step and frees the slot
            with self._open_lock:
                self.open_runs.discard((page, stop))
                self.ended += 1

    def _pump(
        self, stop: threading.Event, work: Callable[[OnStage], Result], show: Callable[[bytes | None, str, str | None], Shown]
    ) -> Generator[Shown, None, Finished[Result] | None]:
        """Do the run of :meth:`stream` that holds the slot."""
        results: list[Result] = []
        errors: list[Exception] = []
        stage: str = "Starting"
        recording: rr.RecordingStream = rr.RecordingStream(self.name, recording_id=uuid.uuid4())
        viewer_bytes: rr.BinaryStream = recording.binary_stream()

        def on_stage(line: str) -> None:
            nonlocal stage
            if stop.is_set():
                raise RunStopped
            stage = line

        def failed(error: Exception) -> None:
            """Hand an error to the generator below, beartype violations included."""
            traceback.print_exc()
            errors.append(error.with_traceback(None))  # the frames would keep a whole video on the GPU

        def run() -> None:
            try:
                try:
                    with recording:
                        results.append(work(on_stage))
                except RunStopped:
                    pass
                except Exception as error:
                    failed(error)
                free_gpu()  # after the except blocks: a live error holds on to what its frames hold
                recording.flush()
            except Exception as error:
                failed(error)
            finally:
                self.lock.release()

        worker: threading.Thread = threading.Thread(target=run, name=self.name, daemon=True)
        started: float = time.perf_counter()
        try:
            worker.start()
        except BaseException:
            self.lock.release()  # only a worker that runs can do it
            raise
        while worker.is_alive():
            worker.join(PUMP_SECONDS)
            yield show(
                viewer_bytes.read(), "Stopping after this step…" if stop.is_set() else f"{stage} ({time.perf_counter() - started:.0f} s)", None
            )
        seconds: float = time.perf_counter() - started
        rest: bytes | None = viewer_bytes.read()
        if errors:
            if BeartypeException and isinstance(errors[0], BeartypeException):
                raise errors[0]
            yield show(rest, f"Failed: {errors[0]}", f"Failed: {errors[0]}")
            return None
        if not results:
            yield show(rest, f"Stopped after {seconds:.0f} s.", "Stopped.")
            return None
        return Finished(results[0], seconds, rest)
