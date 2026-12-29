"""From finished parts to a file and a recording: the end of every run."""

from collections.abc import Iterator
from pathlib import Path

from h3_edit.models import free_gpu_gb, gpu_turn, require_free_gpu
from h3_edit.outpaint import OnStage, Part
from h3_edit.rerun_log import log_frames
from h3_edit.video import Video, VideoWriter


def write_parts(parts: Iterator[Part], path: Path, size: tuple[int, int], video: Video, sound: Path, on_stage: OnStage) -> None:
    """Compute part after part, each in its own turn on the GPU, and write and show it at once.

    Args:
        parts: The generator that draws them.
        path: The file to write.
        size: Its width and height.
        video: The source; the result has as many frames.
        sound: The file whose sound the result keeps.
        on_stage: Told about the progress; what it raises ends the run.
    """
    count: int = len(video.frames)
    ready: int = 0
    with VideoWriter(path, size, video.fps, sound=sound) as writer:
        while ready < count:
            with gpu_turn(on_stage):
                require_free_gpu(free_gpu_gb())
                part: Part = next(parts)
            writer.write(part.frames)
            log_frames("result", part.frames, part.start, video.fps)
            ready = part.start + len(part.frames)
            on_stage(f"{ready} of {count} frames are ready")
