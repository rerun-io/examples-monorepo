"""``KeyedBatchNvdecDecoder`` decodes the GOP windows a fetch block holds: each request gets the frame a whole-stream decode gives."""

import numpy as np
import pyarrow as pa
import pytest
import torch

pytest.importorskip("rerun.experimental.dataloader", reason="rerun.experimental.dataloader is required by this test module")
pytest.importorskip("torchcodec", reason="torchcodec is required by this test module")

from rerun.experimental.dataloader import DecodeRequest, FieldBatch  # noqa: E402

from simplecv.catalog_video_codec import wrap_mp4  # noqa: E402
from simplecv.rerun_dataloader import KeyedBatchNvdecDecoder, KeyedFrame  # noqa: E402
from simplecv.testing import encode_h264  # noqa: E402

GOP: int = 10


def _whole_stream(samples: list[tuple[bytes, bool]]) -> torch.Tensor:
    from torchcodec.decoders import VideoDecoder

    mp4: bytes = wrap_mp4([s for s, _ in samples], [k for _, k in samples], 30, codec="h264")
    return VideoDecoder(mp4, device="cpu", seek_mode="exact").get_frames_at(list(range(len(samples)))).data


def test_each_request_decodes_to_its_whole_stream_frame_across_segments_and_overlapping_windows() -> None:
    a: list[tuple[bytes, bool]] = encode_h264(40, GOP, seed=1)
    b: list[tuple[bytes, bool]] = encode_h264(20, GOP, seed=2)
    # A fetch block as the dataloader builds it: segment a's fetched rows (frames 10-15, 20-27, 30-31), then segment b's (0-4).
    rows: list[tuple[str, int]] = [("a", f) for f in [*range(10, 16), *range(20, 28), 30, 31]] + [("b", f) for f in range(5)]
    sample_of = {"a": a, "b": b}
    column = pa.array([[list(sample_of[s][f][0])] for s, f in rows], type=pa.list_(pa.list_(pa.uint8())))
    row_of = {key: position for position, key in enumerate(rows)}

    def request(position: int, segment: str, target: int, keyframe: int, at_keyframe: bool = True) -> DecodeRequest:
        window: tuple[int, ...] = tuple(row_of[(segment, f)] for f in range(keyframe, target + 1))
        return DecodeRequest(position, segment, np.int64(target), window, (row_of[(segment, target)],), at_keyframe)

    # 13 and 15 share a GOP (overlapping windows); 27 and 31 start at other keyframes; 31's window skips the unfetched 28-29 rows
    # because its keyframe is 30; b's 4 is in another segment; the last request does not start at a keyframe.
    requests: list[DecodeRequest] = [request(0, "a", 13, 10), request(1, "a", 15, 10), request(2, "a", 27, 20), request(3, "a", 31, 30),
                                     request(4, "b", 4, 0), request(5, "b", 3, 0, at_keyframe=False)]
    decoder = KeyedBatchNvdecDecoder("h264", torch.device("cpu"), max_frames_per_call=2, transform=lambda frames: frames[:, 0])
    decoded = decoder.decode(FieldBatch(column=column), requests)

    expected_a, expected_b = _whole_stream(a), _whole_stream(b)
    for value, (segment, target, expected) in zip(decoded[:5], [("a", 13, expected_a), ("a", 15, expected_a), ("a", 27, expected_a),
                                                                  ("a", 31, expected_a), ("b", 4, expected_b)], strict=True):
        assert isinstance(value, KeyedFrame)
        assert (value.segment_id, value.index) == (segment, target)
        assert torch.equal(value.image, expected[target, 0])
    assert decoded[5] is None


def test_a_row_without_this_cameras_sample_inside_a_gop_is_skipped_not_taken_for_a_new_window() -> None:
    # All cameras of a block share one fetched table: a row where another camera has a frame and this one has none sits inside this
    # camera's GOP. Its window still decodes from its keyframe to the frame a whole-stream decode gives.
    a: list[tuple[bytes, bool]] = encode_h264(20, GOP, seed=3)
    cells: list[list | None] = [[list(a[f][0])] for f in range(10, 13)] + [None] + [[list(a[f][0])] for f in range(13, 16)]
    column = pa.array(cells, type=pa.list_(pa.list_(pa.uint8())))
    request = DecodeRequest(0, "a", np.int64(15), tuple(range(7)), (6,), True)  # frames 10-15 with the empty row 3 inside
    decoder = KeyedBatchNvdecDecoder("h264", torch.device("cpu"), max_frames_per_call=2, transform=lambda frames: frames[:, 0])
    (value,) = decoder.decode(FieldBatch(column=column), [request])
    assert isinstance(value, KeyedFrame)
    assert torch.equal(value.image, _whole_stream(a)[15, 0])


def test_a_windowed_field_batch_is_refused() -> None:
    a: list[tuple[bytes, bool]] = encode_h264(10, GOP, seed=4)
    column = pa.array([[list(a[f][0])] for f in range(3)], type=pa.list_(pa.list_(pa.uint8())))
    decoder = KeyedBatchNvdecDecoder("h264", torch.device("cpu"))
    with pytest.raises(ValueError, match="windowed"):
        decoder.decode(FieldBatch(column=column, is_windowed=True), [DecodeRequest(0, "a", np.int64(2), (0, 1, 2), (2,), True)])
