"""Depth layers as ``DepthVideoStream``: 10-bit codes in the luma plane of an AV1 video, drawn by rerun-canonical.

The archetype is out-of-tree scaffolding of the canonical viewer's depth-video extension. Its source of truth is
``packages/depth-video-viewer`` (``depth_video_viewer/log.py`` writes the same descriptors, ``src/archetype.rs`` reads
them); this module repeats the few descriptors so the dataforge environment does not install that package (a PyPI-only
re-lock drops pixi's conda source records, prefix-dev/pixi#7215); ``ci/tests/test_depth_video_descriptors.py`` keeps the
names in step. Both go once ``DepthVideoStream`` ships in Rerun.
"""

from collections.abc import Sequence

import numpy as np
import rerun as rr
from jaxtyping import Int64, UInt16
from numpy import ndarray

from dataforge.logging_toolkit import frame_index_column, time_column
from dataforge.video_encoding import NVENC_PRESET, encode_raw_to_ivf, require_av1_nvenc, resolve_ffmpeg

ARCHETYPE: str = "rerun.archetypes.DepthVideoStream"
"""Archetype name of every descriptor, as the viewer extension queries it."""
CODE_MAX: int = 1023
"""Largest code: the codes ride in the luma of a 10-bit video."""


def described(batch: rr.ComponentBatchMixin, field: str) -> rr.DescribedComponentBatch:
    """``batch`` under the descriptor ``DepthVideoStream:<field>``."""
    return batch.described(rr.ComponentDescriptor(f"DepthVideoStream:{field}", archetype=ARCHETYPE, component_type=batch.component_type()))


def static_components(*, meter: float, color_reference: str | None, depth_range: tuple[float, float] | None = None) -> list[rr.DescribedComponentBatch]:
    """Codec (AV1), codes per metre and, if set, the colour video whose frames colour the 3D cloud and the colormap's range
    in codes; logged once, static.

    The viewer's fallbacks cover the rest: the depth colormap, the full code range (without ``depth_range``), fill ratio 1
    and nearest filtering.
    """
    batches: list[rr.DescribedComponentBatch] = [
        described(rr.components.VideoCodecBatch([rr.components.VideoCodec.AV1]), "codec"),
        described(rr.components.DepthMeterBatch([meter]), "meter"),
    ]
    if color_reference is not None:
        batches.append(described(rr.components.EntityPathBatch([color_reference]), "color_reference"))
    if depth_range is not None:
        batches.append(described(rr.components.ValueRangeBatch([list(depth_range)]), "depth_range"))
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
    depth_range: tuple[float, float] | None = None,
) -> None:
    """The static components and one AV1 sample per frame, on ``video_time`` and ``frame_index``, ``chunk_frames`` per chunk.

    ``depth_range`` fixes the colormap's range, in codes, for a dataset whose colours must match an earlier fixed scale.

    A chunk is what the catalog serves and the viewer fetches whole, so a frame should not cost the whole stream. Make
    ``chunk_frames`` a multiple of the GOP: then a seek never needs a second chunk to reach its keyframe.

    Raises:
        ValueError: The counts differ, the timestamps decrease (the viewer decodes in time order), the meter is not
            positive or ``color_reference`` is empty: the checks of depth-video-viewer's ``log_depth_video``.
    """
    if not len(samples) == len(times_ns) == len(frame_indices):
        raise ValueError(f"{entity}: {len(samples)} samples for {len(times_ns)} timestamps and {len(frame_indices)} frame indices")
    if (np.diff(times_ns) < 0).any():
        raise ValueError(f"{entity}: timestamps decrease; the viewer would decode the samples out of order")
    if not meter > 0:
        raise ValueError(f"{entity}: meter must be positive, got {meter}")
    if color_reference is not None and not color_reference:
        raise ValueError(f"{entity}: color_reference must name an entity (got an empty path)")
    rr.log(entity, static_components(meter=meter, color_reference=color_reference, depth_range=depth_range), static=True, recording=recording)
    for start in range(0, len(samples), chunk_frames):
        rows: slice = slice(start, start + chunk_frames)
        rr.send_columns(
            entity,
            indexes=[time_column(times_ns[rows]), frame_index_column(frame_indices[rows])],
            columns=[described(rr.components.VideoSampleBatch(samples[rows]), "sample").partition()],
            recording=recording,
        )


def encode_depth_av1(codes: Sequence[UInt16[ndarray, "h w"]], *, qp: int, gop: int) -> list[bytes]:
    """10-bit codes as AV1 NVENC at constant QP, no B-frames: one sample per frame, the codes in luma, flat chroma.

    Raises:
        ValueError: No frames, frames of different sizes, or a code beyond ``CODE_MAX``.
        RuntimeError: The encoder fails or returns another sample count.
    """
    if not codes:
        raise ValueError("no depth frames to encode")
    height, width = codes[0].shape
    if any(frame.shape != (height, width) for frame in codes):
        raise ValueError(f"depth frames of different sizes; the first is {(height, width)}")
    deepest: int = max(int(frame.max(initial=0)) for frame in codes)
    if deepest > CODE_MAX:
        raise ValueError(f"depth codes reach {deepest}; the video holds {CODE_MAX + 1} codes")
    ffmpeg = resolve_ffmpeg()
    require_av1_nvenc(ffmpeg)
    chroma: bytes = (b"\x00\x02" * (height // 2 * width // 2)) * 2  # 512 = neutral 10-bit chroma, little-endian
    command: list[str] = [
        str(ffmpeg), "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-color_range", "pc",
        "-s", f"{width}x{height}", "-r", "30", "-i", "pipe:0", "-pix_fmt", "p010le", "-c:v", "av1_nvenc", "-preset", NVENC_PRESET,
        "-g", str(gop), "-bf", "0", "-rc", "constqp", "-qp", str(qp), "-color_range", "pc", "-f", "ivf", "-y",
    ]  # fmt: skip
    return encode_raw_to_ivf(
        command, lambda: (frame.astype("<u2", copy=False).tobytes() + chroma for frame in codes), count=len(codes), label="depth"
    )
