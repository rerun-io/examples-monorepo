"""From H3's windows to a file and a recording: the end of every run."""

import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from jaxtyping import UInt8
from simplecv.gpu_memory import free_gpu_gb
from torch import Tensor

from h3_edit.models import GPU_NEED_GB, GpuBusyError, OnStage, gpu_turn
from h3_edit.rerun_log import log_frames
from h3_edit.video import Video, VideoWriter

PATIENCE_SECONDS: float = 600.0
"""How long a run that has begun waits for GPU memory that another program holds."""
RETRY_SECONDS: float = 5.0
"""How long the others have the GPU before the next try."""


@dataclass(frozen=True, slots=True)
class Part:
    """Finished frames."""

    start: int
    """The first one's number."""
    frames: UInt8[Tensor, "n 3 h w"]
    """In the size of the result, in RAM."""


def gpu_parts(parts: Iterator[Part], on_stage: OnStage) -> Iterator[Part]:
    """Compute each part in its own turn on the GPU; between two parts other programs have it.

    Raises:
        GpuBusyError: If the GPU is too full: at once before the first part, and later only when it stays so.
    """
    deadline: float = 0.0
    while True:
        part: Part | None = None
        with gpu_turn(on_stage):
            free_gb: float = free_gpu_gb()
            if free_gb >= GPU_NEED_GB:
                part = next(parts)
            elif time.monotonic() > deadline:
                raise GpuBusyError(
                    f"The GPU is too full: this run needs {GPU_NEED_GB:.0f} GB and {free_gb:.1f} GB are free. Close other GPU programs and try again."
                )
        if part is None:  # not in our turn: the other program may need one to end
            on_stage("Waiting for GPU memory that another program holds")
            time.sleep(RETRY_SECONDS)
            continue
        yield part
        deadline = time.monotonic() + PATIENCE_SECONDS


def write_parts(parts: Iterator[Part], path: Path, size: tuple[int, int], video: Video, sound: Path, on_stage: OnStage) -> None:
    """Write and show every part as soon as it is there.

    Args:
        parts: The frames in their order, as many as the source has.
        path: The file to write.
        size: Its width and height.
        video: The source.
        sound: The file whose sound the result keeps.
        on_stage: Told about the progress; what it raises ends the run.
    """
    count: int = len(video.frames)
    ready: int = 0
    with VideoWriter(path, size, video.fps, sound=sound) as writer:
        while ready < count:  # to ask for a part after the last one would take another turn on the GPU
            part: Part = next(parts)
            writer.write(part.frames)
            log_frames("result", part.frames, part.start, video.fps)
            ready = part.start + len(part.frames)
            on_stage(f"{ready} of {count} frames are ready")
