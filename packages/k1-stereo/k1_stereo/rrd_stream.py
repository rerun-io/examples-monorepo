"""Idiomatic Rerun ``RrdReader`` stereo luma extractor and X5 wire stream encoder."""

from __future__ import annotations

import heapq
import io
import struct
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pyarrow as pa
import rerun.chunk as rc
from jaxtyping import Float32, Int, Int64, UInt8

from k1_stereo.calib import (
    CAM0_LUMA_PATH,
    CAM0_NODE_PATH,
    CAM0_PINHOLE_PATH,
    CAM1_LUMA_PATH,
    CAM1_NODE_PATH,
    RectifiedStereoCalib,
    read_rrd_calib,
)

X5_CALIB_MAGIC: int = 0xCA11B42E
X5_CALIB_PAYLOAD_SIZE: int = 490
X5_FRAME_MAGIC: int = 0xC0FFEE42


@dataclass(frozen=True, slots=True)
class StereoLumaPair:
    """One timestamp-matched pair of rectified stereo luma frames."""

    timestamp_ns: int
    """Shared ``robot_time`` timestamp in nanoseconds."""
    left: UInt8[np.ndarray, "h w"]
    """Left camera rectified luma image."""
    right: UInt8[np.ndarray, "h w"]
    """Right camera rectified luma image."""


def pack_x5_calib(calib: RectifiedStereoCalib) -> bytes:
    """Encode rectified stereo calibration into the 8+490 byte X5 calibration header."""
    payload: bytearray = bytearray(X5_CALIB_PAYLOAD_SIZE)
    struct.pack_into(
        "<HH5d",
        payload,
        318,
        calib.width,
        calib.height,
        calib.fx,
        calib.fy,
        calib.cx,
        calib.cy,
        calib.baseline_m,
    )
    header: bytes = struct.pack("<II", X5_CALIB_MAGIC, len(payload))
    return header + bytes(payload)


def pack_x5_frame_header(channel: int, frame_id: int, timestamp_ns: int, width: int, height: int, payload_len: int) -> bytes:
    """Encode a 25-byte X5 frame header (magic, channel, id, timestamp, w, h, length)."""
    return struct.pack("<IBIQHHI", X5_FRAME_MAGIC, channel, frame_id, timestamp_ns, width, height, payload_len)


def _extract_luma_rows(chunk: rc.Chunk, width: int, height: int) -> list[tuple[int, UInt8[np.ndarray, "h w"]]]:
    """Decode ``(robot_time_ns, luma_hw)`` rows from one ``Image`` chunk without per-pixel Python loops."""
    rb: pa.RecordBatch = chunk.to_record_batch()
    names: list[str] = rb.schema.names
    if "robot_time" not in names or "Image:buffer" not in names or rb.num_rows == 0:
        return []

    times_np: Int64[np.ndarray, "n"] = rb["robot_time"].cast(pa.int64()).to_numpy(zero_copy_only=False)
    buf_col: pa.ListArray = rb["Image:buffer"]
    outer_offsets: Int[np.ndarray, "n_plus_1"] = buf_col.offsets.to_numpy(zero_copy_only=False)
    inner: pa.ListArray = buf_col.values
    inner_offsets: Int[np.ndarray, "inner_plus_1"] = inner.offsets.to_numpy(zero_copy_only=False)
    raw_bytes: UInt8[np.ndarray, "m"] = np.asarray(inner.values, dtype=np.uint8)
    expected_len: int = width * height

    rows: list[tuple[int, UInt8[np.ndarray, "h w"]]] = []
    for row_idx in range(rb.num_rows):
        o0: int = int(outer_offsets[row_idx])
        o1: int = int(outer_offsets[row_idx + 1])
        if o1 <= o0:
            continue
        b0: int = int(inner_offsets[o0])
        b1: int = int(inner_offsets[o0 + 1])
        if b1 - b0 != expected_len:
            raise ValueError(f"{chunk.entity_path}: expected {expected_len} luma bytes, got {b1 - b0}")
        frame: UInt8[np.ndarray, "h w"] = np.array(raw_bytes[b0:b1], dtype=np.uint8, copy=True).reshape((height, width))
        rows.append((int(times_np[row_idx]), frame))
    return rows


def iter_rrd_stereo_pairs(
    path: Path,
    calib: RectifiedStereoCalib | None = None,
    *,
    max_pairs: int | None = None,
) -> Iterator[StereoLumaPair]:
    """Stream timestamp-matched stereo luma pairs from an ``exoego:v2`` ``.rrd`` via ``rerun.chunk.RrdReader``."""
    resolved_calib: RectifiedStereoCalib = calib if calib is not None else read_rrd_calib(path)
    if max_pairs is not None and max_pairs <= 0:
        return

    left_pending: dict[int, UInt8[np.ndarray, "h w"]] = {}
    right_pending: dict[int, UInt8[np.ndarray, "h w"]] = {}
    ready: dict[int, tuple[UInt8[np.ndarray, "h w"], UInt8[np.ndarray, "h w"]]] = {}
    ready_heap: list[int] = []
    emitted: int = 0

    def pop_ready() -> StereoLumaPair:
        nonlocal emitted
        t_ns: int = heapq.heappop(ready_heap)
        left_img, right_img = ready.pop(t_ns)
        emitted += 1
        return StereoLumaPair(timestamp_ns=t_ns, left=left_img, right=right_img)

    def can_emit_earliest() -> bool:
        if not ready_heap:
            return False
        t_ns: int = ready_heap[0]
        if left_pending and min(left_pending) < t_ns:
            return False
        return not (right_pending and min(right_pending) < t_ns)

    stream: rc.LazyChunkStream = rc.RrdReader(path).stream().filter(
        content=[CAM0_LUMA_PATH, CAM1_LUMA_PATH],
        is_static=False,
    )
    for chunk in stream:
        is_left: bool = chunk.entity_path == CAM0_LUMA_PATH
        for t_ns, frame in _extract_luma_rows(chunk, resolved_calib.width, resolved_calib.height):
            if is_left:
                mate: UInt8[np.ndarray, "h w"] | None = right_pending.pop(t_ns, None)
                if mate is not None:
                    if t_ns not in ready:
                        heapq.heappush(ready_heap, t_ns)
                    ready[t_ns] = (frame, mate)
                else:
                    left_pending[t_ns] = frame
            else:
                mate = left_pending.pop(t_ns, None)
                if mate is not None:
                    if t_ns not in ready:
                        heapq.heappush(ready_heap, t_ns)
                    ready[t_ns] = (mate, frame)
                else:
                    right_pending[t_ns] = frame

        while can_emit_earliest():
            yield pop_ready()
            if max_pairs is not None and emitted >= max_pairs:
                return

    while ready_heap:
        yield pop_ready()
        if max_pairs is not None and emitted >= max_pairs:
            return


def write_x5_stream(path: Path, out: io.BufferedIOBase | io.RawIOBase | BinaryIO, *, max_pairs: int | None = None) -> int:
    """Write calibration and stereo luma pairs from an ``.rrd`` in X5 wire framing.

    Returns the number of stereo pairs written. Stops cleanly on ``BrokenPipeError``
    when the downstream consumer exits early (for example via ``--max-frames``).
    """
    calib: RectifiedStereoCalib = read_rrd_calib(path)
    frame_bytes: int = calib.width * calib.height
    count: int = 0
    try:
        out.write(pack_x5_calib(calib))
        for frame_id, pair in enumerate(iter_rrd_stereo_pairs(path, calib, max_pairs=max_pairs)):
            if pair.timestamp_ns <= 0:
                raise ValueError(f"{path}: expected positive robot_time timestamp, got {pair.timestamp_ns}")
            out.write(pack_x5_frame_header(0, frame_id, pair.timestamp_ns, calib.width, calib.height, frame_bytes))
            out.write(memoryview(np.ascontiguousarray(pair.left)))
            out.write(pack_x5_frame_header(1, frame_id, pair.timestamp_ns, calib.width, calib.height, frame_bytes))
            out.write(memoryview(np.ascontiguousarray(pair.right)))
            count += 1
        out.flush()
    except BrokenPipeError:
        return count
    return count


def write_stereo_luma_rrd(path: Path, calib: RectifiedStereoCalib, pairs: Sequence[StereoLumaPair]) -> None:
    """Write a minimal ``exoego:v2`` stereo luma ``.rrd`` using the official Rerun SDK."""
    import rerun as rr

    rec: rr.RecordingStream = rr.RecordingStream("k1_stereo_fixture", recording_id=path.stem)
    rec.save(str(path))
    k_mat: Float32[np.ndarray, "3 3"] = np.array(
        [[calib.fx, 0.0, calib.cx], [0.0, calib.fy, calib.cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    rec.log(CAM0_NODE_PATH, rr.Transform3D(translation=[0.0, 0.0, 0.0]), static=True)
    rec.log(CAM1_NODE_PATH, rr.Transform3D(translation=[calib.baseline_m, 0.0, 0.0]), static=True)
    rec.log(
        CAM0_PINHOLE_PATH,
        rr.Pinhole(image_from_camera=k_mat, resolution=[float(calib.width), float(calib.height)]),
        static=True,
    )
    for pair in pairs:
        rec.set_time("robot_time", timestamp=np.datetime64(pair.timestamp_ns, "ns"))
        rec.log(CAM0_LUMA_PATH, rr.Image(pair.left, color_model=rr.ColorModel.L))
        rec.log(CAM1_LUMA_PATH, rr.Image(pair.right, color_model=rr.ColorModel.L))
    rec.flush()
    rec.disconnect()
