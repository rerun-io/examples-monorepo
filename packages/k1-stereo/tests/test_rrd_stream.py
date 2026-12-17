"""Unit tests for Rerun RrdReader stereo luma extraction and X5 wire stream encoding."""

from __future__ import annotations

import io
import os
import struct
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import rerun.chunk as rc
from jaxtyping import Float32, UInt8

from k1_stereo import rrd_stream
from k1_stereo.calib import (
    CAM0_LUMA_PATH,
    CAM0_NODE_PATH,
    CAM0_PINHOLE_PATH,
    CAM1_LUMA_PATH,
    CAM1_NODE_PATH,
    RectifiedStereoCalib,
    read_rrd_calib,
)
from k1_stereo.rrd_stream import (
    X5_CALIB_MAGIC,
    X5_CALIB_PAYLOAD_SIZE,
    X5_FRAME_MAGIC,
    StereoLumaPair,
    iter_rrd_stereo_pairs,
    pack_x5_calib,
    write_stereo_luma_rrd,
    write_x5_stream,
)


def test_rrd_stereo_pairs_roundtrip_and_out_of_order_pairing(tmp_path: Path) -> None:
    rrd_path: Path = tmp_path / "out_of_order.rrd"

    left0: UInt8[np.ndarray, "2 4"] = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.uint8)
    right0: UInt8[np.ndarray, "2 4"] = np.array([[8, 7, 6, 5], [4, 3, 2, 1]], dtype=np.uint8)
    left1: UInt8[np.ndarray, "2 4"] = np.full((2, 4), 9, dtype=np.uint8)
    right1: UInt8[np.ndarray, "2 4"] = np.full((2, 4), 3, dtype=np.uint8)

    k_mat: Float32[np.ndarray, "3 3"] = np.array([[207.5, 0.0, 2.0], [0.0, 207.5, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    fmt: rr.components.ImageFormat = rr.components.ImageFormat(
        width=4, height=2, color_model=rr.ColorModel.L, channel_datatype=rr.ChannelDatatype.U8
    )
    t0: rr.TimeColumn = rr.TimeColumn("robot_time", timestamp=np.array([1000], dtype="datetime64[ns]"))
    t1: rr.TimeColumn = rr.TimeColumn("robot_time", timestamp=np.array([2000], dtype="datetime64[ns]"))
    chunks: list[rc.Chunk] = [
        rc.Chunk.from_columns(CAM0_NODE_PATH, indexes=[], columns=rr.Transform3D.columns(translation=[[0.0, 0.0, 0.0]])),
        rc.Chunk.from_columns(CAM1_NODE_PATH, indexes=[], columns=rr.Transform3D.columns(translation=[[0.07, 0.0, 0.0]])),
        rc.Chunk.from_columns(
            CAM0_PINHOLE_PATH,
            indexes=[],
            columns=rr.Pinhole.columns(image_from_camera=[k_mat], resolution=[[4.0, 2.0]]),
        ),
        rc.Chunk.from_columns(CAM0_LUMA_PATH, indexes=[t0], columns=rr.Image.columns(buffer=[left0.tobytes()], format=[fmt]).partition([1])),
        rc.Chunk.from_columns(CAM1_LUMA_PATH, indexes=[t0], columns=rr.Image.columns(buffer=[right0.tobytes()], format=[fmt]).partition([1])),
        # Emit right chunk before left chunk on pair 2 to confirm matching by robot_time.
        rc.Chunk.from_columns(CAM1_LUMA_PATH, indexes=[t1], columns=rr.Image.columns(buffer=[right1.tobytes()], format=[fmt]).partition([1])),
        rc.Chunk.from_columns(CAM0_LUMA_PATH, indexes=[t1], columns=rr.Image.columns(buffer=[left1.tobytes()], format=[fmt]).partition([1])),
    ]
    rc.LazyChunkStream.from_iter(chunks).write_rrd(rrd_path, application_id="test_rrd_stream", recording_id="ooo")

    pairs: list[StereoLumaPair] = list(iter_rrd_stereo_pairs(rrd_path))
    assert len(pairs) == 2
    assert pairs[0].timestamp_ns == 1000
    np.testing.assert_array_equal(pairs[0].left, left0)
    np.testing.assert_array_equal(pairs[0].right, right0)
    assert pairs[1].timestamp_ns == 2000
    np.testing.assert_array_equal(pairs[1].left, left1)
    np.testing.assert_array_equal(pairs[1].right, right1)

    capped: list[StereoLumaPair] = list(iter_rrd_stereo_pairs(rrd_path, max_pairs=1))
    assert len(capped) == 1 and capped[0].timestamp_ns == 1000


def test_write_x5_stream_framing_and_broken_pipe(tmp_path: Path) -> None:
    calib: RectifiedStereoCalib = RectifiedStereoCalib(4, 2, 200.0, 201.0, 2.0, 1.0, 0.07)
    pair0: StereoLumaPair = StereoLumaPair(
        timestamp_ns=33_333_333,
        left=np.arange(8, dtype=np.uint8).reshape((2, 4)),
        right=(np.arange(8, dtype=np.uint8) + 10).reshape((2, 4)),
    )
    pair1: StereoLumaPair = StereoLumaPair(
        timestamp_ns=66_666_666,
        left=np.full((2, 4), 42, dtype=np.uint8),
        right=np.full((2, 4), 21, dtype=np.uint8),
    )
    rrd_path: Path = tmp_path / "stereo.rrd"
    write_stereo_luma_rrd(rrd_path, calib, [pair0, pair1])

    buf: io.BytesIO = io.BytesIO()
    written: int = write_x5_stream(rrd_path, buf)
    assert written == 2

    raw: bytes = buf.getvalue()
    # Transform3D stores float32 translations, so compare the X5 header against the round-tripped calib.
    expected_calib: bytes = pack_x5_calib(read_rrd_calib(rrd_path))
    assert raw[: 8 + X5_CALIB_PAYLOAD_SIZE] == expected_calib
    magic, size = struct.unpack_from("<II", raw, 0)
    assert magic == X5_CALIB_MAGIC and size == X5_CALIB_PAYLOAD_SIZE
    w, h, fx, fy, cx, cy, baseline = struct.unpack_from("<HH5d", raw, 8 + 318)
    assert (w, h) == (4, 2)
    assert (fx, fy, cx, cy) == (200.0, 201.0, 2.0, 1.0)
    assert abs(baseline - 0.07) < 1e-6

    offset: int = 8 + X5_CALIB_PAYLOAD_SIZE
    for expected_id, expected_pair in enumerate((pair0, pair1)):
        for ch, expected_img in ((0, expected_pair.left), (1, expected_pair.right)):
            f_magic, f_ch, f_id, f_ts, f_w, f_h, f_len = struct.unpack_from("<IBIQHHI", raw, offset)
            assert (f_magic, f_ch, f_id, f_ts, f_w, f_h, f_len) == (
                X5_FRAME_MAGIC,
                ch,
                expected_id,
                expected_pair.timestamp_ns,
                4,
                2,
                8,
            )
            offset += 25
            assert raw[offset : offset + 8] == expected_img.tobytes()
            offset += 8
    assert offset == len(raw)

    # Closing the read end of a real OS pipe exercises the early-exit BrokenPipeError path.
    r_fd, w_fd = os.pipe()
    os.close(r_fd)
    with os.fdopen(w_fd, "wb", buffering=0) as w_pipe:
        partial: int = write_x5_stream(rrd_path, w_pipe)
    assert partial == 0


def test_rrd_stereo_pairs_stream_past_a_dropped_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """A left frame with no right mate must not hold back later pairs until the end of the file."""
    fmt: rr.components.ImageFormat = rr.components.ImageFormat(
        width=4, height=2, color_model=rr.ColorModel.L, channel_datatype=rr.ChannelDatatype.U8
    )

    def luma_chunk(entity: str, t_ns: int, value: int) -> rc.Chunk:
        frame: UInt8[np.ndarray, "2 4"] = np.full((2, 4), value, dtype=np.uint8)
        index: rr.TimeColumn = rr.TimeColumn("robot_time", timestamp=np.array([t_ns], dtype="datetime64[ns]"))
        return rc.Chunk.from_columns(entity, indexes=[index], columns=rr.Image.columns(buffer=[frame.tobytes()], format=[fmt]).partition([1]))

    chunks: list[rc.Chunk] = [
        luma_chunk(CAM0_LUMA_PATH, 1000, 1),  # right frame at 1000 was dropped
        luma_chunk(CAM0_LUMA_PATH, 2000, 2),
        luma_chunk(CAM1_LUMA_PATH, 2000, 3),
        luma_chunk(CAM0_LUMA_PATH, 3000, 4),
        luma_chunk(CAM1_LUMA_PATH, 3000, 5),
    ]

    def chunks_then_fail() -> Iterator[rc.Chunk]:
        yield from chunks
        raise AssertionError("pairing read to the end of the stream before emitting")

    class FakeReader:
        def __init__(self, _path: Path) -> None:
            pass

        def stream(self) -> rc.LazyChunkStream:
            return rc.LazyChunkStream.from_iter(chunks_then_fail())

    monkeypatch.setattr(rrd_stream.rc, "RrdReader", FakeReader)
    calib: RectifiedStereoCalib = RectifiedStereoCalib(width=4, height=2, fx=207.5, fy=207.5, cx=2.0, cy=1.0, baseline_m=0.07)
    (first,) = iter_rrd_stereo_pairs(Path("unused.rrd"), calib, max_pairs=1)
    assert first.timestamp_ns == 2000
    np.testing.assert_array_equal(first.left, np.full((2, 4), 2, dtype=np.uint8))
    np.testing.assert_array_equal(first.right, np.full((2, 4), 3, dtype=np.uint8))


def test_write_x5_stream_reads_the_rrd_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Calibration and luma pairs come from a single pass over the recording."""
    calib: RectifiedStereoCalib = RectifiedStereoCalib(width=4, height=2, fx=207.5, fy=207.5, cx=2.0, cy=1.0, baseline_m=0.07)
    pairs: list[StereoLumaPair] = [
        StereoLumaPair(timestamp_ns=1000 * (i + 1), left=np.full((2, 4), i, np.uint8), right=np.full((2, 4), 9 - i, np.uint8)) for i in range(3)
    ]
    rrd_path: Path = tmp_path / "once.rrd"
    write_stereo_luma_rrd(rrd_path, calib, pairs)

    opened: list[Path] = []
    real_reader: type[rc.RrdReader] = rc.RrdReader

    def counting_reader(path: Path) -> rc.RrdReader:
        opened.append(path)
        return real_reader(path)

    monkeypatch.setattr(rrd_stream.rc, "RrdReader", counting_reader)
    buf: io.BytesIO = io.BytesIO()
    assert write_x5_stream(rrd_path, buf) == 3
    assert opened == [rrd_path]
    assert buf.getvalue().startswith(pack_x5_calib(read_rrd_calib(rrd_path)))
