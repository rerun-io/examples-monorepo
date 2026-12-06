"""Depth layers as ``DepthVideoStream``: 10-bit codes in the luma plane of an AV1 video, drawn by rerun-canonical.

The archetype is out-of-tree scaffolding of the canonical viewer's depth-video extension. Its source of truth is
``packages/depth-video-viewer`` (``depth_video_viewer/log.py`` writes the same descriptors, ``src/archetype.rs`` reads
them); this module repeats the few descriptors so the dataforge environment does not install that package (a PyPI-only
re-lock drops pixi's conda source records, prefix-dev/pixi#7215). Both go once ``DepthVideoStream`` ships in Rerun.
"""

import struct
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path

import rerun as rr
from jaxtyping import Int64, UInt16
from numpy import ndarray

from dataforge.logging_toolkit import frame_index_column, time_column
from dataforge.video_encoding import NVENC_PRESET, require_av1_nvenc, resolve_ffmpeg, run_nvenc, work_dir

ARCHETYPE: str = "rerun.archetypes.DepthVideoStream"
"""Archetype name of every descriptor, as the viewer extension queries it."""
IVF_HEADER_BYTES: int = 32
"""IVF file header; each frame then carries a 12-byte header (size, pts)."""


def described(batch: rr.ComponentBatchMixin, field: str) -> rr.DescribedComponentBatch:
    """``batch`` under the descriptor ``DepthVideoStream:<field>``."""
    return batch.described(rr.ComponentDescriptor(f"DepthVideoStream:{field}", archetype=ARCHETYPE, component_type=batch.component_type()))


def static_components(*, meter: float, color_reference: str | None) -> list[rr.DescribedComponentBatch]:
    """Codec (AV1), codes per metre and, if set, the colour video whose frames colour the 3D cloud; logged once, static.

    The viewer's fallbacks cover the rest: the depth colormap, the full code range, fill ratio 1 and nearest filtering.
    """
    batches: list[rr.DescribedComponentBatch] = [
        described(rr.components.VideoCodecBatch([rr.components.VideoCodec.AV1]), "codec"),
        described(rr.components.DepthMeterBatch([meter]), "meter"),
    ]
    if color_reference is not None:
        batches.append(described(rr.components.EntityPathBatch([color_reference]), "color_reference"))
    return batches


def log_depth_video(
    recording: rr.RecordingStream,
    entity: str,
    samples: list[bytes],
    *,
    times_ns: Int64[ndarray, "n"],
    frame_indices: Int64[ndarray, "n"],
    meter: float,
    color_reference: str | None,
    chunk_frames: int,
) -> None:
    """The static components and one AV1 sample per frame, on ``video_time`` and ``frame_index``, ``chunk_frames`` per chunk.

    A chunk is what the catalog serves and the viewer fetches whole, so a frame should not cost the whole stream. Make
    ``chunk_frames`` a multiple of the GOP: then a seek never needs a second chunk to reach its keyframe.

    Raises:
        ValueError: The sample and timestamp counts differ.
    """
    if not len(samples) == len(times_ns) == len(frame_indices):
        raise ValueError(f"{entity}: {len(samples)} samples for {len(times_ns)} timestamps and {len(frame_indices)} frame indices")
    rr.log(entity, static_components(meter=meter, color_reference=color_reference), static=True, recording=recording)
    for start in range(0, len(samples), chunk_frames):
        rows: slice = slice(start, start + chunk_frames)
        rr.send_columns(
            entity,
            indexes=[time_column(times_ns[rows]), frame_index_column(frame_indices[rows])],
            columns=[described(rr.components.VideoSampleBatch(samples[rows]), "sample").partition()],
            recording=recording,
        )


def split_ivf(ivf: bytes) -> list[bytes]:
    """The frames of an IVF stream, in order: one AV1 temporal unit (a ``VideoStream`` sample) each."""
    frames: list[bytes] = []
    offset: int = IVF_HEADER_BYTES
    while offset < len(ivf):
        size: int = struct.unpack_from("<I", ivf, offset)[0]
        frames.append(ivf[offset + 12 : offset + 12 + size])
        offset += 12 + size
    return frames


def join_ivf(samples: list[bytes], height: int, width: int) -> bytes:
    """An IVF stream of ``samples`` (for decoding checks); the inverse of ``split_ivf``."""
    header: bytes = b"DKIF" + struct.pack("<HH4sHHIIII", 0, IVF_HEADER_BYTES, b"AV01", width, height, 30, 1, len(samples), 0)
    return header + b"".join(struct.pack("<IQ", len(sample), index) + sample for index, sample in enumerate(samples))


def encode_depth_av1(frames: Callable[[], Iterator[UInt16[ndarray, "h w"]]], *, count: int, width: int, height: int, qp: int, gop: int) -> list[bytes]:
    """10-bit codes as AV1 NVENC at constant QP, no B-frames: one sample per frame, the codes in luma, flat chroma.

    Frames stream into the encoder one at a time, so memory stays at one frame per camera whatever the sequence length.
    ``frames`` is called again if the encoder has to retry for a free NVENC session.

    Raises:
        ValueError: A code exceeds 10 bits, or a frame has another size.
        RuntimeError: The encoder fails or returns another sample count than ``count``.
    """
    ffmpeg = resolve_ffmpeg()
    require_av1_nvenc(ffmpeg)
    chroma: bytes = (b"\x00\x02" * (height // 2 * width // 2)) * 2  # 512 = neutral 10-bit chroma, little-endian
    command: list[str] = [
        str(ffmpeg), "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-color_range", "pc",
        "-s", f"{width}x{height}", "-r", "30", "-i", "pipe:0", "-pix_fmt", "p010le", "-c:v", "av1_nvenc", "-preset", NVENC_PRESET,
        "-g", str(gop), "-bf", "0", "-rc", "constqp", "-qp", str(qp), "-color_range", "pc", "-f", "ivf", "-y",
    ]  # fmt: skip

    def encode(fds: tuple[int, ...], work: Path) -> subprocess.CompletedProcess[str]:
        # stderr goes to a file: a pipe nobody reads while frames are written could fill and block the encoder.
        with (work / "stderr.txt").open("w+b") as stderr:
            process: subprocess.Popen[bytes] = subprocess.Popen(
                [*command, str(work / "depth.ivf")], stdin=subprocess.PIPE, stderr=stderr, pass_fds=fds
            )
            assert process.stdin is not None
            try:
                for frame in frames():
                    if frame.shape != (height, width):
                        raise ValueError(f"depth frame {frame.shape}, expected {(height, width)}")
                    if int(frame.max(initial=0)) > 1023:
                        raise ValueError(f"depth codes reach {int(frame.max())}; the video holds 10 bits")
                    process.stdin.write(frame.astype("<u2", copy=False).tobytes())
                    process.stdin.write(chroma)
                process.stdin.close()
            except BrokenPipeError:
                pass  # the encoder exited early; its return code and stderr say why
            finally:
                if not process.stdin.closed:
                    process.stdin.close()
                returncode: int = process.wait()
            stderr.seek(0)
            return subprocess.CompletedProcess(command, returncode, "", stderr.read().decode(errors="replace"))

    with work_dir("depth-") as work:
        result: subprocess.CompletedProcess[str] = run_nvenc(lambda fds: encode(fds, work))
        if result.returncode:
            raise RuntimeError(f"av1_nvenc depth encode failed: {result.stderr[-2000:]}")
        samples: list[bytes] = split_ivf((work / "depth.ivf").read_bytes())
    if len(samples) != count:
        raise RuntimeError(f"av1_nvenc returned {len(samples)} samples for {count} frames")
    return samples
