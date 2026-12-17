"""Idiomatic Rerun ``RrdReader`` stereo luma extractor and X5 wire stream encoder."""

from __future__ import annotations

import heapq
import io
import itertools
import struct
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pyarrow as pa
import rerun.chunk as rc
from jaxtyping import Bool, Float32, Int, Int64, UInt8

from k1_stereo.calib import (
    CALIB_ENTITY_PATHS,
    CAM0_LUMA_PATH,
    CAM0_NODE_PATH,
    CAM0_PINHOLE_PATH,
    CAM1_LUMA_PATH,
    CAM1_NODE_PATH,
    RectifiedStereoCalib,
    RrdCalibParts,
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


_FIRST_BLOB_SELECTOR: rc.Selector = rc.Selector(".[0]?")


def _extract_luma_rows(chunk: rc.Chunk, width: int, height: int) -> list[tuple[int, UInt8[np.ndarray, "h w"]]]:
    """Decode ``(robot_time_ns, luma_hw)`` rows from one ``Image`` chunk using ``rerun.chunk.Selector``."""
    rb: pa.RecordBatch = chunk.to_record_batch()
    names: list[str] = rb.schema.names
    if "robot_time" not in names or "Image:buffer" not in names or rb.num_rows == 0:
        return []

    times_np: Int64[np.ndarray, "n"] = rb["robot_time"].cast(pa.int64()).to_numpy(zero_copy_only=False)
    # Selector unwraps the outer Rerun component ListArray into one Blob (list<uint8>) per row.
    selected: pa.Array | None = _FIRST_BLOB_SELECTOR.execute(rb["Image:buffer"])
    if not isinstance(selected, pa.ListArray):
        return []
    blobs: pa.ListArray = selected
    valid_mask: Bool[np.ndarray, "n"] = blobs.is_valid().to_numpy(zero_copy_only=False)
    offsets: Int[np.ndarray, "n_plus_1"] = blobs.offsets.to_numpy(zero_copy_only=False)
    raw_bytes: UInt8[np.ndarray, "m"] = np.asarray(blobs.values, dtype=np.uint8)
    expected_len: int = width * height

    rows: list[tuple[int, UInt8[np.ndarray, "h w"]]] = []
    for row_idx in range(rb.num_rows):
        if not valid_mask[row_idx]:
            continue
        b0: int = int(offsets[row_idx])
        b1: int = int(offsets[row_idx + 1])
        if b1 - b0 != expected_len:
            raise ValueError(f"{chunk.entity_path}: expected {expected_len} luma bytes, got {b1 - b0}")
        frame: UInt8[np.ndarray, "h w"] = np.array(raw_bytes[b0:b1], dtype=np.uint8, copy=True).reshape((height, width))
        rows.append((int(times_np[row_idx]), frame))
    return rows


_LUMA_PATHS: tuple[str, str] = (CAM0_LUMA_PATH, CAM1_LUMA_PATH)


def open_rrd_stereo(path: Path, *, max_pairs: int | None = None) -> tuple[RectifiedStereoCalib, Iterator[StereoLumaPair]]:
    """Read the calibration and stream timestamp-matched stereo luma pairs in one pass over an ``.rrd``.

    The static calibration chunks of an ``exoego:v2`` recording come first; luma chunks that arrive before
    the calibration is complete are held until it is.
    """
    chunks: Iterator[rc.Chunk] = iter(rc.RrdReader(path).stream().filter(content=[*CALIB_ENTITY_PATHS, *_LUMA_PATHS]))
    parts: RrdCalibParts = RrdCalibParts()
    held: list[rc.Chunk] = []
    for chunk in chunks:
        if chunk.is_static:
            parts.add(chunk)
        else:
            held.append(chunk)
        if parts.complete:
            break
    calib: RectifiedStereoCalib = parts.finish(path)
    return calib, _pair_luma_chunks(itertools.chain(held, chunks), calib, max_pairs)


def iter_rrd_stereo_pairs(
    path: Path,
    calib: RectifiedStereoCalib | None = None,
    *,
    max_pairs: int | None = None,
) -> Iterator[StereoLumaPair]:
    """Stream timestamp-matched stereo luma pairs from an ``exoego:v2`` ``.rrd`` via ``rerun.chunk.RrdReader``."""
    if calib is None:
        return open_rrd_stereo(path, max_pairs=max_pairs)[1]
    return _pair_luma_chunks(rc.RrdReader(path).stream().filter(content=list(_LUMA_PATHS), is_static=False), calib, max_pairs)


def _pair_luma_chunks(chunks: Iterable[rc.Chunk], calib: RectifiedStereoCalib, max_pairs: int | None) -> Iterator[StereoLumaPair]:
    """Match left and right luma rows by ``robot_time``; non-luma and static chunks are skipped."""
    if max_pairs is not None and max_pairs <= 0:
        return

    # Per side (0 = left, 1 = right): frames still waiting for a mate, and the newest timestamp seen.
    # Each camera's frames arrive in time order, so once both sides have passed time w, a pending frame
    # older than w can never find its mate (a dropped frame) and every ready pair at or before w is final.
    pending: tuple[dict[int, UInt8[np.ndarray, "h w"]], dict[int, UInt8[np.ndarray, "h w"]]] = ({}, {})
    newest: list[int | None] = [None, None]
    ready: dict[int, tuple[UInt8[np.ndarray, "h w"], UInt8[np.ndarray, "h w"]]] = {}
    ready_heap: list[int] = []
    emitted: int = 0

    def pop_ready() -> StereoLumaPair:
        nonlocal emitted
        t_ns: int = heapq.heappop(ready_heap)
        left_img, right_img = ready.pop(t_ns)
        emitted += 1
        return StereoLumaPair(timestamp_ns=t_ns, left=left_img, right=right_img)

    for chunk in chunks:
        if chunk.is_static or chunk.entity_path not in _LUMA_PATHS:
            continue
        side: int = 0 if chunk.entity_path == CAM0_LUMA_PATH else 1
        for t_ns, frame in _extract_luma_rows(chunk, calib.width, calib.height):
            newest_t: int | None = newest[side]
            newest[side] = t_ns if newest_t is None else max(newest_t, t_ns)
            mate: UInt8[np.ndarray, "h w"] | None = pending[1 - side].pop(t_ns, None)
            if mate is None:
                pending[side][t_ns] = frame
                continue
            if t_ns not in ready:
                heapq.heappush(ready_heap, t_ns)
            ready[t_ns] = (frame, mate) if side == 0 else (mate, frame)

        left_newest, right_newest = newest
        if left_newest is None or right_newest is None:
            continue
        watermark: int = min(left_newest, right_newest)
        for side_pending in pending:
            for stale_t in [t for t in side_pending if t < watermark]:
                del side_pending[stale_t]
        while ready_heap and ready_heap[0] <= watermark:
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
    calib, pairs = open_rrd_stereo(path, max_pairs=max_pairs)
    frame_bytes: int = calib.width * calib.height
    count: int = 0
    try:
        out.write(pack_x5_calib(calib))
        for frame_id, pair in enumerate(pairs):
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
    """Write a minimal ``exoego:v2`` stereo luma ``.rrd`` via ``Chunk.from_columns`` and ``LazyChunkStream.write_rrd``."""
    import rerun as rr

    k_mat: Float32[np.ndarray, "3 3"] = np.array(
        [[calib.fx, 0.0, calib.cx], [0.0, calib.fy, calib.cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    chunks: list[rc.Chunk] = [
        rc.Chunk.from_columns(CAM0_NODE_PATH, indexes=[], columns=rr.Transform3D.columns(translation=[[0.0, 0.0, 0.0]])),
        rc.Chunk.from_columns(
            CAM1_NODE_PATH, indexes=[], columns=rr.Transform3D.columns(translation=[[calib.baseline_m, 0.0, 0.0]])
        ),
        rc.Chunk.from_columns(
            CAM0_PINHOLE_PATH,
            indexes=[],
            columns=rr.Pinhole.columns(image_from_camera=[k_mat], resolution=[[float(calib.width), float(calib.height)]]),
        ),
    ]
    if pairs:
        n: int = len(pairs)
        timestamps: np.ndarray = np.array([p.timestamp_ns for p in pairs], dtype="datetime64[ns]")
        time_col: rr.TimeColumn = rr.TimeColumn("robot_time", timestamp=timestamps)
        img_fmt: rr.components.ImageFormat = rr.components.ImageFormat(
            width=calib.width,
            height=calib.height,
            color_model=rr.ColorModel.L,
            channel_datatype=rr.ChannelDatatype.U8,
        )
        formats: list[rr.components.ImageFormat] = [img_fmt] * n
        ones: list[int] = [1] * n
        chunks.append(
            rc.Chunk.from_columns(
                CAM0_LUMA_PATH,
                indexes=[time_col],
                columns=rr.Image.columns(
                    buffer=[np.ascontiguousarray(p.left).tobytes() for p in pairs],
                    format=formats,
                ).partition(ones),
            )
        )
        chunks.append(
            rc.Chunk.from_columns(
                CAM1_LUMA_PATH,
                indexes=[time_col],
                columns=rr.Image.columns(
                    buffer=[np.ascontiguousarray(p.right).tobytes() for p in pairs],
                    format=formats,
                ).partition(ones),
            )
        )
    rc.LazyChunkStream.from_iter(chunks).write_rrd(path, application_id="k1_stereo_fixture", recording_id=path.stem)
