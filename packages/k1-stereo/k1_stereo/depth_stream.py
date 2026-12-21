"""K1DEP001 depth stream (runtime/k1_stereo_qnn/PROTOCOL.md) to and from Rerun ``DepthImage`` recordings.

The runner has no Rerun SDK on the robot, so it streams depth in K1DEP001 framing (live ``--depth-connect``,
replay ``--depth-out``); ``k1dep_to_rrd`` turns that stream into ``DepthImage`` data in an ``.rrd``, and
``read_depth_rrd`` reads the frames back for evaluation.
"""

from __future__ import annotations

import io
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.chunk as rc
from jaxtyping import Float32, UInt16

from k1_stereo.calib import CAM0_NODE_PATH

K1DEP_MAGIC: bytes = b"K1DEP001"
K1DEP_VERSION: int = 1
FLOAT32_METRES: int = 1
"""Header and frame flag bit 0: the payload is float32 metres (replay ``--depth-out``), not uint16 codes."""

ByteSource = io.BufferedIOBase | io.RawIOBase | BinaryIO
"""A readable binary stream (file, pipe, socket file or BytesIO)."""

_HEADER: struct.Struct = struct.Struct("<8sIII6fI")
_FRAME: struct.Struct = struct.Struct("<qIII")

DEPTH_PINHOLE_PATH: str = f"{CAM0_NODE_PATH}/stereo"
"""Rectified left pinhole of the stereo depth map (its own resolution and intrinsics)."""
DEPTH_PATH: str = f"{DEPTH_PINHOLE_PATH}/depth"
"""``DepthImage`` entity of the stereo runner output."""
FRAME_TIMELINE: str = "frame"
"""Sequence timeline: the runner's output frame index (K1DEP001 ``frame_idx``)."""
TIME_TIMELINE: str = "robot_time"
"""Timestamp timeline: the X5 pair time, shared with the camera data."""


@dataclass(frozen=True, slots=True)
class K1DepHeader:
    """K1DEP001 stream header: depth size, rectified left intrinsics scaled to it, and the payload encoding."""

    width: int
    """Depth width in pixels."""
    height: int
    """Depth height in pixels."""
    fx: float
    """Focal length x in depth pixels."""
    fy: float
    """Focal length y in depth pixels."""
    cx: float
    """Principal point x in depth pixels."""
    cy: float
    """Principal point y in depth pixels."""
    baseline_m: float
    """Stereo baseline in metres."""
    meter: float
    """Codes per metre for uint16 payloads; 1 for float32 metres."""
    flags: int = 0
    """0 (uint16 codes) or ``FLOAT32_METRES``."""

    def __post_init__(self) -> None:
        if min(self.width, self.height) <= 0 or not self.meter > 0:
            raise ValueError(f"Invalid K1DEP001 header: {self}")
        if self.flags not in (0, FLOAT32_METRES):
            raise ValueError(f"Unsupported K1DEP001 flags {self.flags}")

    @property
    def frame_bytes(self) -> int:
        """Payload size of one frame."""
        return self.width * self.height * (4 if self.flags & FLOAT32_METRES else 2)

    def pack(self) -> bytes:
        """Encode the 48-byte header."""
        return _HEADER.pack(
            K1DEP_MAGIC, K1DEP_VERSION, self.width, self.height, self.fx, self.fy, self.cx, self.cy, self.baseline_m, self.meter, self.flags
        )

    @classmethod
    def unpack(cls, data: bytes) -> K1DepHeader:
        """Decode and validate a 48-byte header."""
        if len(data) != _HEADER.size:
            raise ValueError("Truncated K1DEP001 header")
        magic, version, width, height, fx, fy, cx, cy, baseline, meter, flags = _HEADER.unpack(data)
        if magic != K1DEP_MAGIC or version != K1DEP_VERSION:
            raise ValueError(f"Not a K1DEP001 v1 stream: {magic!r} v{version}")
        return cls(width, height, fx, fy, cx, cy, baseline, meter, flags)


@dataclass(frozen=True, slots=True)
class K1DepFrame:
    """One depth frame: X5 pair time, frame index and the depth map as sent."""

    t_ns: int
    """X5 pair time in nanoseconds."""
    index: int
    """Frame index on this stream."""
    depth: UInt16[np.ndarray, "h w"] | Float32[np.ndarray, "h w"]
    """uint16 codes (``meter`` per metre) or float32 metres, 0 meaning invalid."""


def pack_k1dep_frame(header: K1DepHeader, t_ns: int, index: int, depth: UInt16[np.ndarray, "h w"] | Float32[np.ndarray, "h w"]) -> bytes:
    """Encode one frame (20-byte header + payload) in the header's payload encoding."""
    dtype: str = "<f4" if header.flags & FLOAT32_METRES else "<u2"
    payload: bytes = np.ascontiguousarray(depth, dtype=dtype).tobytes()
    if len(payload) != header.frame_bytes:
        raise ValueError(f"Expected {header.frame_bytes} payload bytes, got {len(payload)}")
    return _FRAME.pack(t_ns, index, header.flags, len(payload)) + payload


def _read_exact(stream: ByteSource, n: int) -> bytes | None:
    """Read exactly ``n`` bytes; None at a clean end of stream, ValueError on a partial read."""
    data: bytes = stream.read(n)
    if not data:
        return None
    while len(data) < n:
        more: bytes = stream.read(n - len(data))
        if not more:
            raise ValueError(f"Truncated K1DEP001 stream: wanted {n} bytes, got {len(data)}")
        data += more
    return data


def read_k1dep(stream: ByteSource) -> tuple[K1DepHeader, Iterator[K1DepFrame]]:
    """Read the header, then lazily yield frames until the stream ends."""
    raw: bytes | None = _read_exact(stream, _HEADER.size)
    if raw is None:
        raise ValueError("Empty K1DEP001 stream")
    header: K1DepHeader = K1DepHeader.unpack(raw)
    dtype: str = "<f4" if header.flags & FLOAT32_METRES else "<u2"

    def frames() -> Iterator[K1DepFrame]:
        while (head := _read_exact(stream, _FRAME.size)) is not None:
            t_ns, index, flags, payload_len = _FRAME.unpack(head)
            if flags != header.flags or payload_len != header.frame_bytes:
                raise ValueError(f"K1DEP001 frame {index}: flags {flags} / {payload_len} bytes do not match the header")
            payload: bytes | None = _read_exact(stream, payload_len)
            if payload is None:
                raise ValueError(f"Truncated K1DEP001 frame {index}")
            yield K1DepFrame(t_ns, index, np.frombuffer(payload, dtype=dtype).reshape(header.height, header.width))

    return header, frames()


def k1dep_to_rrd(stream: ByteSource, out_path: Path, *, application_id: str = "k1_stereo_depth") -> int:
    """Write a K1DEP001 stream to ``out_path`` as a static ``Pinhole`` plus one ``DepthImage`` per frame.

    Frames go on the ``robot_time`` (X5 pair time) and ``frame`` timelines. Returns the number of frames.
    """
    header, frames = read_k1dep(stream)
    meter: float = 1.0 if header.flags & FLOAT32_METRES else header.meter
    rec: rr.RecordingStream = rr.RecordingStream(application_id, recording_id=out_path.stem)
    rec.save(out_path)
    rec.log(
        DEPTH_PINHOLE_PATH,
        rr.Pinhole(
            focal_length=[header.fx, header.fy],
            principal_point=[header.cx, header.cy],
            width=header.width,
            height=header.height,
        ),
        static=True,
    )
    count: int = 0
    for frame in frames:
        rec.set_time(TIME_TIMELINE, timestamp=np.datetime64(frame.t_ns, "ns"))
        rec.set_time(FRAME_TIMELINE, sequence=frame.index)
        rec.log(DEPTH_PATH, rr.DepthImage(frame.depth, meter=meter))
        count += 1
    rec.flush()
    rec.disconnect()
    return count


_FIRST: rc.Selector = rc.Selector(".[0]?")
_DTYPES: dict[int, np.dtype] = {
    rr.ChannelDatatype.U16.value: np.dtype("<u2"),
    rr.ChannelDatatype.F32.value: np.dtype("<f4"),
}


def read_depth_rrd(path: Path, entity: str = DEPTH_PATH) -> dict[int, Float32[np.ndarray, "h w"]]:
    """Read every ``DepthImage`` on ``entity`` as float32 metres, keyed by the ``frame`` timeline."""
    out: dict[int, Float32[np.ndarray, "h w"]] = {}
    for chunk in rc.RrdReader(path).stream().filter(content=[entity], is_static=False):
        rb: pa.RecordBatch = chunk.to_record_batch()
        if FRAME_TIMELINE not in rb.schema.names or "DepthImage:buffer" not in rb.schema.names:
            raise ValueError(f"{path}: {entity} has no DepthImage on the {FRAME_TIMELINE!r} timeline")
        buffers: pa.Array | None = _FIRST.execute(rb["DepthImage:buffer"])
        formats: pa.Array | None = _FIRST.execute(rb["DepthImage:format"])
        meters: pa.Array | None = _FIRST.execute(rb["DepthImage:meter"]) if "DepthImage:meter" in rb.schema.names else None
        if buffers is None or formats is None:
            raise ValueError(f"{path}: {entity} DepthImage without buffer or format")
        for row, frame in enumerate(rb[FRAME_TIMELINE].to_pylist()):
            fmt: dict[str, int] = formats[row].as_py()
            dtype: np.dtype | None = _DTYPES.get(fmt["channel_datatype"])
            if dtype is None:
                raise ValueError(f"{path}: frame {frame}: unsupported DepthImage datatype {fmt['channel_datatype']}")
            raw: bytes = buffers[row].values.to_numpy(zero_copy_only=False).tobytes()
            image: np.ndarray = np.frombuffer(raw, dtype=dtype).reshape(fmt["height"], fmt["width"])
            meter: float = float(meters[row].as_py()) if meters is not None and meters[row].is_valid else 1.0
            out[int(frame)] = (image.astype(np.float32) / np.float32(meter)).astype(np.float32)
    return out
