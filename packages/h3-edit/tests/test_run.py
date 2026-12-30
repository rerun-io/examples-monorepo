"""The command line's settings, and turns on a shared GPU."""

import fcntl
import threading
import time
from pathlib import Path

import pytest

from h3_edit.apis.outpaint import OutpaintConfig
from h3_edit.canvas import Margins
from h3_edit.models import gpu_turn


@pytest.mark.parametrize(
    ("config", "size", "expected"),
    [
        (OutpaintConfig(Path("a.mp4"), shape="1:1", place=0.0), (1280, 720), Margins(0, 0, 0, 560)),
        (OutpaintConfig(Path("a.mp4"), shape="margins", left=100, bottom=21), (640, 480), Margins(100, 0, 0, 22)),  # even sides
        (OutpaintConfig(Path("a.mp4"), shape="margins", left=101), (640, 480), Margins(102, 0, 0, 0)),
        (OutpaintConfig(Path("a.mp4"), shape="margins", top=7, right=5), (640, 481), Margins(0, 7, 6, 0)),
    ],
)
def test_the_settings_give_the_margins(config: OutpaintConfig, size: tuple[int, int], expected: Margins) -> None:
    assert config.margins(size) == expected


def is_free(path: Path) -> bool:
    with path.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def test_a_run_waits_for_the_lock_and_can_be_stopped_there(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path: Path = tmp_path / "gpu.lock"
    monkeypatch.setenv("H3_GPU_LOCK", str(path))

    def stop(line: str) -> None:
        raise InterruptedError(line)

    with gpu_turn(lambda _line: None):
        assert not is_free(path)
        with pytest.raises(InterruptedError, match="Waiting"), gpu_turn(stop):
            pass
        assert not is_free(path)
    deadline: float = time.monotonic() + 5
    while not is_free(path):  # the stopped run's place in the line passes on
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_the_gpu_goes_to_who_waited_first(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Between two windows another program gets its turn."""
    monkeypatch.setenv("H3_GPU_LOCK", str(tmp_path / "gpu.lock"))
    order: list[str] = []
    waiting: threading.Event = threading.Event()

    def other() -> None:
        with gpu_turn(lambda _line: waiting.set()):
            order.append("other")

    with gpu_turn(lambda _line: None):
        thread: threading.Thread = threading.Thread(target=other)
        thread.start()
        assert waiting.wait(5)
        order.append("first window")
    with gpu_turn(lambda _line: None):
        order.append("second window")
    thread.join()
    assert order == ["first window", "other", "second window"]


def test_a_lock_that_fails_ends_the_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Some network folders have no locks; to wait for one there would never end."""

    def broken(*_: object) -> None:
        raise OSError("No locks available")

    monkeypatch.setenv("H3_GPU_LOCK", str(tmp_path / "gpu.lock"))
    monkeypatch.setattr(fcntl, "flock", broken)
    waited: list[str] = []

    def patience(line: str) -> None:
        waited.append(line)
        assert len(waited) < 6, "waits forever"

    with pytest.raises(OSError, match="No locks"), gpu_turn(patience):
        pytest.fail("the lock is not held")
