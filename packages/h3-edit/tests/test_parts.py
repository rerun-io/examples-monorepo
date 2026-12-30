"""Writing a run's parts when other programs use the GPU too."""

from collections.abc import Iterator
from pathlib import Path

import pytest
import rerun as rr
import torch

from h3_edit import parts as module
from h3_edit.models import GpuBusyError
from h3_edit.parts import Part, gpu_parts, write_parts
from h3_edit.video import Video, read_video

FRAMES: torch.Tensor = torch.full((30, 3, 48, 64), 90, dtype=torch.uint8)


def write(path: Path, free: list[float], lines: list[str]) -> None:
    """Two parts; before each try the GPU has the next of the ``free`` GB, and the last one from then on."""

    def drawn() -> Iterator[Part]:
        yield Part(0, FRAMES[:20])
        yield Part(20, FRAMES[20:])

    with pytest.MonkeyPatch.context() as patch, rr.RecordingStream("test"):
        patch.setattr(module, "free_gpu_gb", lambda: free.pop(0) if len(free) > 1 else free[0])
        patch.setattr(module, "RETRY_SECONDS", 0.01)
        write_parts(gpu_parts(drawn(), lines.append), path, (64, 48), Video(FRAMES, 24.0), path, lines.append)


@pytest.fixture(autouse=True)
def no_sound(monkeypatch: pytest.MonkeyPatch) -> None:
    writer = module.VideoWriter
    monkeypatch.setattr(module, "VideoWriter", lambda path, size, fps, sound: writer(path, size, fps))


def test_a_run_that_has_begun_waits_for_the_memory(tmp_path: Path) -> None:
    lines: list[str] = []
    write(tmp_path / "out.mp4", [30.0, 5.0, 5.0, 30.0], lines)
    assert len(read_video(tmp_path / "out.mp4").frames) == 30
    assert sum("memory" in line for line in lines) == 2


def test_a_run_that_does_not_fit_ends_before_it_begins(tmp_path: Path) -> None:
    with pytest.raises(GpuBusyError):
        write(tmp_path / "out.mp4", [5.0], [])


def test_it_does_not_wait_forever(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "PATIENCE_SECONDS", 0.05)
    with pytest.raises(GpuBusyError):
        write(tmp_path / "out.mp4", [30.0, 5.0], [])
