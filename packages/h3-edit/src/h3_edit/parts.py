"""From finished parts to a file and a recording: the end of every run."""

import time
from collections.abc import Iterator
from pathlib import Path

from h3_edit.models import GpuBusyError, free_gpu_gb, gpu_turn, require_free_gpu
from h3_edit.outpaint import OnStage, Part
from h3_edit.rerun_log import log_frames
from h3_edit.video import Video, VideoWriter

PATIENCE_SECONDS: float = 600.0
"""How long a run that has begun waits for GPU memory that another program holds."""
RETRY_SECONDS: float = 5.0
"""How long the others have the GPU before the next try."""


def write_parts(parts: Iterator[Part], path: Path, size: tuple[int, int], video: Video, sound: Path, on_stage: OnStage) -> None:
    """Compute part after part, each in its own turn on the GPU, and write and show it at once.

    Args:
        parts: The generator that draws them.
        path: The file to write.
        size: Its width and height.
        video: The source; the result has as many frames.
        sound: The file whose sound the result keeps.
        on_stage: Told about the progress; what it raises ends the run.

    Raises:
        GpuBusyError: If the GPU is too full: at once before the first part, and later only when it stays so.
    """
    count: int = len(video.frames)
    ready: int = 0
    with VideoWriter(path, size, video.fps, sound=sound) as writer:
        last: float = time.monotonic()
        while ready < count:
            with gpu_turn(on_stage):
                part: Part | None = None
                try:
                    require_free_gpu(free_gpu_gb())
                except GpuBusyError:
                    if not ready or time.monotonic() - last > PATIENCE_SECONDS:
                        raise
                else:
                    part = next(parts)
            if part is None:  # not in our turn: the other program may need one to end
                on_stage("Waiting for GPU memory that another program holds")
                time.sleep(RETRY_SECONDS)
                continue
            writer.write(part.frames)
            log_frames("result", part.frames, part.start, video.fps)
            ready = part.start + len(part.frames)
            last = time.monotonic()
            on_stage(f"{ready} of {count} frames are ready")
