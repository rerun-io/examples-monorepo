"""PTS-aware canonical clip decoding (NVDEC, once per run) and the remaining CPU video encoding."""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

import av
import numpy as np

from fdanyone.config import INFERENCE
from fdanyone.errors import VideoContractError

LOGGER = logging.getLogger("fdanyone")

if TYPE_CHECKING:
    from simplecv.video_io import TorchCodecVideoReader
    from torch import Tensor

AUTO_DOWNSAMPLE_FPS = tuple(
    Fraction(numerator, denominator) for numerator, denominator in INFERENCE.auto_downsample_fps
)
INTEGER_RATIO_TOLERANCE = 1e-3


def validate_required_video_codecs() -> None:
    missing = []
    for codec in ("libx264",):
        try:
            av.codec.Codec(codec, "w")
        except (ValueError, av.FFmpegError):
            missing.append(codec)
    if missing:
        raise VideoContractError(
            f"The installed FFmpeg/PyAV build lacks required video encoders: {missing}. "
            "Install a PyAV build with libx264 support."
        )


def choose_canonical_fps(input_rate: Fraction) -> Fraction:
    """Keep the source rate unless it supports clean integer downsampling.

    High-frame-rate sources may be reduced to an exact 24/25/30-family
    divisor (48 -> 24, 50 -> 25, 60 -> 30, 120 -> 30). Rates without such a
    divisor, including 40 FPS, are preserved exactly.
    """

    if input_rate <= 0:
        raise VideoContractError(f"Input frame rate must be positive, got {input_rate}.")

    divisible: list[tuple[Fraction, int]] = []
    for candidate in AUTO_DOWNSAMPLE_FPS:
        ratio = float(input_rate / candidate)
        multiple = round(ratio)
        if multiple >= 2 and abs(ratio - multiple) <= INTEGER_RATIO_TOLERANCE:
            divisible.append((candidate, multiple))
    if divisible:
        _, multiple = max(divisible, key=lambda match: float(match[0]))
        return input_rate / multiple

    return input_rate


@dataclass(frozen=True)
class CanonicalFrame:
    """Where canonical frame k came from in the source (its pixels are ``CanonicalClip.pixels[k]``)."""

    source_index: int
    source_pts: int | None
    """Always None: NVDEC reports presentation times in seconds (``source_timestamp``), not stream ticks."""
    source_timestamp: Fraction
    canonical_timestamp: Fraction


@dataclass(frozen=True)
class ClipInfo:
    """Input provenance and raster information without decoded pixel storage."""

    source_path: Path
    fps: Fraction
    start_time: Fraction
    num_frames: int
    height: int
    width: int

    @property
    def fps_num(self) -> int:
        return self.fps.numerator

    @property
    def fps_den(self) -> int:
        return self.fps.denominator


@dataclass(frozen=True)
class CanonicalClip:
    """The 121 canonical frames, decoded once (NVDEC) and kept where they were decoded: every stage reads ``pixels``."""

    source_path: Path
    source_size_bytes: int
    source_mtime_ns: int
    fps: Fraction
    input_rate: Fraction
    start_time: Fraction
    frames: tuple[CanonicalFrame, ...]
    pixels: Tensor
    """RGB uint8 ``[frames, 3, height, width]`` on the decode device (the GPU when there is one), display rotation
    applied (torchcodec turns a rotated stream as upstream's PyAV path did: CCW quarter turns)."""

    @property
    def info(self) -> ClipInfo:
        return ClipInfo(
            source_path=self.source_path,
            fps=self.fps,
            start_time=self.start_time,
            num_frames=len(self.frames),
            height=self.height,
            width=self.width,
        )

    @property
    def height(self) -> int:
        return int(self.pixels.shape[2])

    @property
    def width(self) -> int:
        return int(self.pixels.shape[3])

    @property
    def fps_num(self) -> int:
        return self.fps.numerator

    @property
    def fps_den(self) -> int:
        return self.fps.denominator


def validate_clip_options(
    *,
    start_time: float,
    fps: str | int | float | Fraction | None,
) -> Fraction | None:
    """Validate clip options without video I/O and normalize the requested FPS."""

    if not math.isfinite(start_time) or start_time < 0:
        raise VideoContractError(f"start_time must be non-negative, got {start_time}.")
    if fps is None:
        return None
    try:
        rate = Fraction(str(fps))
    except (ValueError, ZeroDivisionError) as exc:
        raise VideoContractError(f"Cannot parse target fps {fps!r} as a rational frame rate.") from exc
    if rate <= 0:
        raise VideoContractError(f"Target fps must be positive, got {rate}.")
    return rate


DECODE_CHUNK_FRAMES: int = 16
"""Source frames NVDEC decodes per call; only the selected ones are kept."""
TIME_DENOMINATOR_LIMIT: int = 1_000_000
"""NVDEC times are float seconds: the nearest fraction with a denominator up to this recovers the exact stream time
(every MP4/MOV time base divides it or is far finer than a frame), so the sampler's ties resolve as with exact ticks."""


def _exact(seconds: float) -> Fraction:
    return Fraction(seconds).limit_denominator(TIME_DENOMINATOR_LIMIT)


def _source_frames(reader: TorchCodecVideoReader) -> Iterator[tuple[int, Fraction, Tensor]]:
    """``(source index, presentation time, RGB [3, h, w])`` of every source frame, decoded in chunks on the reader's device."""

    for start in range(0, len(reader), DECODE_CHUNK_FRAMES):
        chunk, times = reader.get_frames_in_range_with_pts(start, start + DECODE_CHUNK_FRAMES)
        for offset in range(chunk.shape[0]):
            yield start + offset, _exact(float(times[offset])), chunk[offset]


def decode_canonical_clip(
    video_path: str | Path,
    *,
    num_frames: int = 121,
    start_time: float = 0.0,
    fps: str | int | float | Fraction | None = None,
    device: str | None = None,
) -> CanonicalClip:
    """Decode one canonical clip once, on NVDEC (``device`` None: the GPU when there is one), selecting frames by source
    presentation time (upstream's nearest-frame policy); the selected frames stay on the device."""

    import torch
    from simplecv.video_io import TorchCodecVideoReader

    path = Path(video_path).expanduser().resolve()
    if not path.is_file():
        raise VideoContractError(f"Input video does not exist: {path}")
    if num_frames <= 0:
        raise VideoContractError(f"num_frames must be positive, got {num_frames}.")
    fps = validate_clip_options(start_time=start_time, fps=fps)
    source_stat = path.stat()
    decode_device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")

    try:
        reader = TorchCodecVideoReader(path, device=decode_device, seek_mode="exact")
        if reader.backend == "NVDEC 4:4:4":
            # The 4:4:4 decoder reports no presentation times, which the sampler needs: decode on the CPU, frames uploaded.
            LOGGER.warning("%s is 4:4:4: the CPU decodes it (no NVDEC presentation times), slower", path)
            reader.close()
            reader = TorchCodecVideoReader(path, device="cpu", seek_mode="exact")
    except (RuntimeError, ValueError) as exc:
        raise VideoContractError(f"Cannot decode {path}: {exc}") from exc
    try:
        if len(reader) == 0:
            raise VideoContractError(f"Input video contains no decodable frames: {path}")
        input_rate = _exact(reader.fps)
        if input_rate <= 0:
            raise VideoContractError("The input video does not declare a usable frame rate.")
        output_rate = choose_canonical_fps(input_rate) if fps is None else fps
        pixels = torch.empty((num_frames, 3, reader.height, reader.width), dtype=torch.uint8, device=decode_device)
        selected: list[tuple[int, Fraction]] = []

        def keep(index: int, timestamp: Fraction, frame: Tensor) -> None:
            if selected and index < selected[-1][0]:
                raise VideoContractError("Temporal sampling produced non-monotonic source-frame order.")
            pixels[len(selected)].copy_(frame)
            selected.append((index, timestamp))

        decoded = _source_frames(reader)
        previous = next(decoded)
        origin = previous[1]
        start_offset = Fraction(str(start_time))
        start = origin + start_offset
        targets = [start + Fraction(index, 1) / output_rate for index in range(num_frames)]
        current = previous
        for current in decoded:
            if current[1] < previous[1]:
                raise VideoContractError(
                    f"Input presentation timestamps are not monotonic at source frame {current[0]}: "
                    f"{float(current[1]):.6f}s < {float(previous[1]):.6f}s."
                )
            while len(selected) < num_frames and targets[len(selected)] <= current[1]:
                target = targets[len(selected)]
                keep(*(previous if abs(previous[1] - target) <= abs(current[1] - target) else current))
            if len(selected) >= num_frames:
                break
            previous = current

        max_error = Fraction(3, 4) / output_rate
        # A faster canonical clock can legitimately select the final source frame more than once, as it may reuse frames
        # in the middle of the clip; stop once the nearest-frame error exceeds the gap bound enforced below.
        while len(selected) < num_frames and abs(current[1] - targets[len(selected)]) <= max_error:
            keep(*current)
        if len(selected) != num_frames:
            duration = float(current[1] - origin)
            required = float(Fraction(num_frames - 1, 1) / output_rate + start_offset)
            raise VideoContractError(
                f"Input is too short for {num_frames} frames at {float(output_rate):.6f} FPS from "
                f"start_time={start_time}: decoded duration={duration:.3f}s, required={required:.3f}s."
            )
        errors = [abs(timestamp - target) for (_, timestamp), target in zip(selected, targets, strict=True)]
        if max(errors) > max_error:
            raise VideoContractError(
                "Input timestamps contain a gap too large for stable sampling: "
                f"max error={float(max(errors)):.6f}s, limit={float(max_error):.6f}s."
            )
    finally:
        reader.close()
    final_stat = path.stat()
    if (final_stat.st_size, final_stat.st_mtime_ns) != (source_stat.st_size, source_stat.st_mtime_ns):
        raise VideoContractError(f"Input video changed while it was being decoded: {path}")
    return CanonicalClip(
        source_path=path,
        source_size_bytes=source_stat.st_size,
        source_mtime_ns=source_stat.st_mtime_ns,
        fps=output_rate,
        input_rate=input_rate,
        start_time=start_offset,
        frames=tuple(
            CanonicalFrame(
                source_index=index,
                source_pts=None,
                source_timestamp=timestamp,
                canonical_timestamp=Fraction(position, 1) / output_rate,
            )
            for position, (index, timestamp) in enumerate(selected)
        ),
        pixels=pixels,
    )


def write_video(
    frames: Iterator[np.ndarray] | tuple[np.ndarray, ...],
    path: str | Path,
    fps: Fraction,
    *,
    crf: int = 18,
    preset: str = "medium",
    b_frames: bool = True,
    threads: int = 0,
) -> Path:
    """Encode RGB frames as a broadly playable H.264 MP4; without ``b_frames`` a Rerun ``VideoStream`` takes its packets
    as they are (no transcode). ``threads`` caps the encoder's threads (0: as many as it likes)."""

    output_path = Path(path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    iterator = iter(frames)
    try:
        first = next(iterator)
    except StopIteration as exc:
        raise VideoContractError("Cannot encode an empty video.") from exc
    height, width = first.shape[:2]
    with av.open(str(output_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": str(crf), "preset": preset, **({"threads": str(threads)} if threads > 0 else {})}
        if not b_frames:
            stream.codec_context.max_b_frames = 0
        for index, rgb in enumerate(itertools.chain((first,), iterator)):
            if rgb.shape != first.shape:
                raise VideoContractError(f"Frame {index} has shape {rgb.shape}, expected {first.shape}.")
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, 1) / fps
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return output_path


def iter_rgb_video(path: str | Path) -> Iterator[np.ndarray]:
    """Stream RGB frames without interpreting or resampling timestamps."""

    video_path = Path(path).expanduser().resolve()
    with av.open(str(video_path), mode="r") as container:
        if not container.streams.video:
            raise VideoContractError(f"Video has no stream: {video_path}")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            yield np.ascontiguousarray(frame.to_ndarray(format="rgb24"))


def read_rgb_video(path: str | Path, *, expected_frames: int | None = None) -> tuple[np.ndarray, ...]:
    """Decode an RGB video without interpreting or resampling its timestamps."""

    frames = tuple(iter_rgb_video(path))
    if expected_frames is not None and len(frames) != expected_frames:
        raise VideoContractError(
            f"{Path(path).expanduser().resolve()} has {len(frames)} frames, expected {expected_frames}."
        )
    return frames
