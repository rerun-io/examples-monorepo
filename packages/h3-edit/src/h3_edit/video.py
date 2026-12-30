"""Video files: all frames in RAM, and back to a file with the sound of the source."""

import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import IO, Self

import torch
from jaxtyping import UInt8
from minimax_h3.layout import CLIP_FRAMES
from simplecv.video_io import open_decoder
from torch import Tensor

MAX_FRAMES: int = 1500
"""A minute at 24 fps."""
MAX_BYTES: int = 12 * 10**9
"""Largest video in RAM: 80 seconds of 1080p or 16 seconds of 4K, at 24 and 30 fps."""
QUALITY: int = 14
"""x264's constant rate factor; 18 is called visually lossless."""


@dataclass(frozen=True, slots=True)
class Video:
    """A video in RAM."""

    frames: UInt8[Tensor, "n 3 h w"]
    """RGB, upright."""
    fps: float
    """Frames per second, the mean of a video whose rate varies."""


def _read(path: Path, only: int | None) -> tuple[Video, int]:
    """The first ``only`` frames of a file (None: all), and how many it has."""
    try:
        decoder = open_decoder(path, "cpu")
        count: int = len(decoder)
        if count > MAX_FRAMES:
            raise ValueError(f"The video has {count} frames; at most {MAX_FRAMES} are possible.")
        height, width = decoder.metadata.height or 0, decoder.metadata.width or 0
        if only is None and count * height * width * 3 > MAX_BYTES:
            raise ValueError(f"The video is too large: {count} frames of {width}x{height}. Cut it, or make it smaller.")
        batch = decoder.get_frames_in_range(0, count if only is None else min(only, count))
    except RuntimeError as error:
        raise ValueError(f"Cannot read {path.name} as a video: {error}") from error
    read: int = len(batch.data)
    seconds: float = float(batch.pts_seconds[-1] - batch.pts_seconds[0])
    fps: float = (read - 1) / seconds if read > 1 and seconds > 0 else float(decoder.metadata.average_fps or 24.0)
    return Video(batch.data.permute(0, 3, 1, 2), fps), count


def read_video(path: Path) -> Video:
    """All frames of a file.

    Raises:
        ValueError: If the file is no video, is too large, or has more than :data:`MAX_FRAMES` frames.
    """
    return _read(path, None)[0]


def read_start(path: Path) -> tuple[Video, int]:
    """The first frame of a file, and how many it has.

    Raises:
        ValueError: If the file is no video, or has more than :data:`MAX_FRAMES` frames.
    """
    return _read(path, 1)


def resized(frames: UInt8[Tensor, "n 3 h w"], height: int, width: int, device: torch.device) -> UInt8[Tensor, "n 3 h2 w2"]:
    """Frames in another size, in RAM."""
    if frames.shape[2:] == (height, width):
        return frames
    parts: list[Tensor] = [
        torch.nn.functional.interpolate(part.to(device).float(), (height, width), mode="bicubic", antialias=True).clamp(0, 255).round().byte().cpu()
        for part in frames.split(CLIP_FRAMES)
    ]
    return torch.cat(parts)


class VideoWriter:
    """Writes an MP4 frame by frame (``with VideoWriter(...) as writer``). The file appears only when all went well."""

    def __init__(self, path: Path, size: tuple[int, int], fps: float, sound: Path | None = None) -> None:
        """Prepare a file.

        Args:
            path: The file to write.
            size: Width and height; even.
            fps: Frames per second.
            sound: A file whose sound goes in, if it has any.
        """
        self.path: Path = path
        self.partial: Path = path.with_name(f".{path.stem}.{uuid.uuid4().hex[:8]}.partial.mp4")  # two runs can have the same name
        self.command: list[str] = [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:.6f}", "-i", "-",
            *(["-i", str(sound), "-map", "0:v", "-map", "1:a?"] if sound is not None else []),
            # Name the colours that are written: a player that guesses gets them wrong.
            "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-c:v", "libx264", "-preset", "fast", "-crf", str(QUALITY), "-pix_fmt", "yuv420p", "-threads", "8",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(self.partial),
        ]  # fmt: skip

    def __enter__(self) -> Self:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.errors: IO[bytes] = tempfile.TemporaryFile()  # noqa: SIM115 (closed in __exit__)
        self.process: subprocess.Popen[bytes] = subprocess.Popen(self.command, stdin=subprocess.PIPE, stderr=self.errors)
        return self

    def write(self, frames: UInt8[Tensor, "n 3 h w"]) -> None:
        """Add frames.

        Raises:
            OSError: If ffmpeg has ended.
        """
        assert self.process.stdin is not None
        self.process.stdin.write(frames.permute(0, 2, 3, 1).contiguous().numpy().tobytes())

    def __exit__(self, kind: type[BaseException] | None, _error: BaseException | None, _trace: TracebackType | None) -> None:
        assert self.process.stdin is not None
        failed: bool = kind is not None
        if failed:
            self.process.kill()
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            failed = True
        code: int = self.process.wait()
        self.errors.seek(0)
        message: str = self.errors.read().decode(errors="replace").strip()
        self.errors.close()
        if failed or code:
            self.partial.unlink(missing_ok=True)
            if kind is None or issubclass(kind, BrokenPipeError):
                raise OSError(f"Could not write {self.path.name}: {message}")
            return
        self.partial.replace(self.path)
