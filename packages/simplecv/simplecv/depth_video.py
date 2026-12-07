"""Read ``DepthVideoStream`` depth: AV1 samples whose 10-bit luma codes are linear depth, ``depth_m = code / meter``.

The archetype comes from ``packages/depth-video-viewer`` (``depth_video_viewer/log.py`` is its contract; dataforge's
``depth_video.py`` writes the same descriptors): static ``DepthVideoStream:codec`` (AV1) and ``DepthVideoStream:meter``
(codes per metre, viewer default 1000), one ``DepthVideoStream:sample`` per frame. Code 0 means no depth.

The codes are the luma plane exactly as the bitstream decodes it, read straight from the 10-bit plane with no colour
conversion: libdav1d gives the same codes as libaom (checked on an ARKitScenes NVENC layer, 4,891 frames) at five times
the speed. For random access through the Rerun dataloader see :mod:`simplecv.depth_video_dataloader`.
"""

from collections.abc import Buffer, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
from jaxtyping import Float32, Int64, UInt8, UInt16
from numpy import ndarray
from rerun.chunk import RrdReader

from simplecv.catalog_video import packet_views
from simplecv.catalog_video_codec import decode_on_cpu

SAMPLE: str = "DepthVideoStream:sample"
METER: str = "DepthVideoStream:meter"
DEFAULT_METER: float = 1000.0
"""The viewer's ``meter`` when a stream logs none (``archetype.rs`` ``DEFAULT_METER``): one code is one millimetre."""


@dataclass(frozen=True, slots=True)
class DepthVideo:
    """One ``DepthVideoStream`` entity: its encoded samples in time order and how codes map to metres."""

    times_ns: Int64[ndarray, "n"]
    """Index value of each sample on the timeline it was read on (nanoseconds for a temporal timeline)."""
    samples: list[UInt8[ndarray, "n_bytes"]]
    """One AV1 temporal unit per frame; decode with :func:`iter_depth_codes`."""
    meter: float
    """Codes per metre."""


def luma_codes(frame: av.VideoFrame) -> UInt16[ndarray, "h w"]:
    """The 10-bit luma plane of a decoded frame, copied out without its line padding.

    Raises:
        ValueError: The frame is not 10-bit, so it carries no depth codes.
    """
    if frame.format.name not in ("gray10le", "yuv420p10le", "yuv422p10le", "yuv444p10le"):
        raise ValueError(f"expected a 10-bit depth video frame, got {frame.format.name}")
    plane = frame.planes[0]
    codes: UInt16[ndarray, "h w"] = np.frombuffer(plane, dtype="<u2").reshape(plane.height, plane.line_size // 2)[:, : plane.width].copy()
    return codes


def iter_depth_codes(samples: Iterable[Buffer]) -> Iterator[UInt16[ndarray, "h w"]]:
    """Decode a whole stream from its first sample (a keyframe) in order: one code image per sample.

    Raises:
        ValueError: A frame is not 10-bit.
    """
    for frame in decode_on_cpu(samples, "av1"):
        yield luma_codes(frame)


def depth_meters(codes: UInt16[ndarray, "*batch h w"], meter: float) -> Float32[ndarray, "*batch h w"]:
    """Depth in metres, ``code / meter``; code 0 (no depth) stays 0."""
    metres: Float32[ndarray, "*batch h w"] = codes.astype(np.float32) / np.float32(meter)
    return metres


def read_depth_video(path: Path, entity: str, timeline: str = "video_time") -> DepthVideo:
    """The samples and meter of one ``DepthVideoStream`` entity of an ``.rrd``, sorted by ``timeline``.

    For catalog rows, :func:`simplecv.catalog_video.packet_views` on the ``<entity>:DepthVideoStream:sample`` column
    gives the samples to pass to :func:`iter_depth_codes`.

    Raises:
        ValueError: The entity has no ``DepthVideoStream`` samples on ``timeline``.
    """
    entity_path: str = f"/{entity.strip('/')}"
    times: list[pa.Array] = []
    samples: list[UInt8[ndarray, "n_bytes"]] = []
    meter: float = DEFAULT_METER
    for chunk in RrdReader(path).stream().filter(content=entity_path, components=[SAMPLE, METER]).to_chunks():
        batch: pa.RecordBatch = chunk.to_record_batch()
        if chunk.is_static:
            if METER in batch.schema.names:
                meter = float(batch.column(METER).flatten()[0].as_py())
        elif SAMPLE in batch.schema.names and timeline in batch.schema.names:
            times.append(batch.column(timeline))
            samples += packet_views(pa.chunked_array([batch.column(SAMPLE)]))
    if not samples:
        raise ValueError(f"{path}: no {SAMPLE} on {entity_path} along {timeline}")
    times_ns: Int64[ndarray, "n"] = np.concatenate([column.cast(pa.int64()).to_numpy() for column in times])
    order: Int64[ndarray, "n"] = np.argsort(times_ns, kind="stable")
    return DepthVideo(times_ns=times_ns[order], samples=[samples[index] for index in order], meter=meter)
