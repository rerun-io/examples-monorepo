"""Lossless segmentation media for the canonical viewer."""

from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import rerun as rr
from jaxtyping import UInt8
from numpy import ndarray
from PIL import Image
from rerun.chunk import RrdReader


def test_palette_preserves_sparse_ids_and_unaligned_rows() -> None:
    """Palette quantization can renumber classes or lose the last pixels in a partial byte."""
    from simplecv.segmentation_media import decode_segmentation_png, encode_segmentation_png

    labels: UInt8[ndarray, "2 5"] = np.array([[0, 2, 0, 2, 2], [2, 0, 0, 2, 0]], dtype=np.uint8)
    blob: bytes = encode_segmentation_png(labels)
    assert blob[24:26] == bytes([2, 3])
    with Image.open(BytesIO(blob)) as image:
        np.testing.assert_array_equal(np.asarray(image), labels)
    np.testing.assert_array_equal(decode_segmentation_png(blob), labels)


@pytest.mark.parametrize("preset", ["allintra", "realtime"])
def test_av1_keeps_adjacent_ids_and_one_sample_per_timestamp(tmp_path: Path, preset: Literal["allintra", "realtime"]) -> None:
    """Limited-range luma merges low IDs and reordered samples attach masks to the wrong frames."""
    from simplecv.catalog_video_codec import decode_on_cpu
    from simplecv.segmentation_media import encode_segmentation_av1, log_segmentation_video

    labels: UInt8[ndarray, "3 32 32"] = np.zeros((3, 32, 32), dtype=np.uint8)
    labels[1] = 1
    labels[2, ::2] = 2
    samples: list[bytes] = encode_segmentation_av1(labels, preset=preset, threads=1)
    path: Path = tmp_path / "masks.rrd"
    recording: rr.RecordingStream = rr.RecordingStream("masks")
    recording.save(path)
    log_segmentation_video(recording, "/mask", samples, indexes=[rr.TimeColumn("video_time", duration=[0.0, 0.1, 0.2])])
    recording.disconnect()
    chunks = [c for c in RrdReader(path).stream() if str(c.entity_path) == "/mask"]
    (codec,) = [c.to_record_batch() for c in chunks if c.is_static]
    assert codec.column("SegmentationVideoStream:codec").to_pylist() == [[rr.components.VideoCodec.AV1.value]]
    (batch,) = [c.to_record_batch() for c in chunks if not c.is_static]
    assert batch.column("video_time").cast("int64").to_pylist() == [0, 100_000_000, 200_000_000]
    packets: list[bytes] = [bytes(row[0]) for row in batch.column("SegmentationVideoStream:sample").to_pylist()]
    decoded: UInt8[ndarray, "3 32 32"] = np.stack([frame.to_ndarray() for frame in decode_on_cpu(packets, "av1")])
    np.testing.assert_array_equal(decoded, labels)


def test_png_columns_keep_independent_masks_on_both_clocks(tmp_path: Path) -> None:
    """Concatenating PNGs into one blob or logging MIME only once breaks random frame access."""
    from simplecv.segmentation_media import encode_segmentation_png, log_encoded_segmentation_images

    path: Path = tmp_path / "images.rrd"
    recording: rr.RecordingStream = rr.RecordingStream("images")
    recording.save(path)
    masks: UInt8[ndarray, "4 1 2"] = np.array([[[0, 1]], [[0, 2]], [[0, 15]], [[0, 255]]], dtype=np.uint8)
    blobs: list[bytes] = [encode_segmentation_png(mask) for mask in masks]
    indexes: list[rr.TimeColumn] = [
        rr.TimeColumn("video_time", duration=[0.0, 0.1, 0.2, 0.3]),
        rr.TimeColumn("frame_index", sequence=[1, 3, 5, 7]),
    ]
    log_encoded_segmentation_images(recording, "/mask", blobs, indexes=indexes)
    recording.disconnect()
    (batch,) = [c.to_record_batch() for c in RrdReader(path).stream() if str(c.entity_path) == "/mask"]
    assert batch.column("frame_index").to_pylist() == [1, 3, 5, 7]
    assert batch.column("video_time").cast("int64").to_pylist() == [0, 100_000_000, 200_000_000, 300_000_000]
    assert batch.column("EncodedSegmentationImage:media_type").to_pylist() == [["image/png"]] * 4
    stored: list[bytes] = [bytes(row[0]) for row in batch.column("EncodedSegmentationImage:blob").to_pylist()]
    assert stored == blobs
    assert [png[24] for png in stored] == [1, 2, 4, 8]


def test_changed_png_class_id_aborts_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the mandatory round trip a single corrupted ID reaches the recording."""
    from simplecv import segmentation_media

    labels: UInt8[ndarray, "1 2"] = np.array([[0, 2]], dtype=np.uint8)
    monkeypatch.setattr(segmentation_media, "decode_segmentation_png", lambda blob: np.array([[0, 1]], dtype=np.uint8))
    with pytest.raises(RuntimeError, match="class IDs"):
        segmentation_media.encode_segmentation_png(labels)


@pytest.mark.parametrize("video", [True, False])
@pytest.mark.parametrize(("data", "ticks"), [([], [[]]), ([b""], [[0]]), ([b"a"], []), ([b"a"], [[0], [0, 1]])])
def test_invalid_mask_rows_leave_no_recording(tmp_path: Path, video: bool, data: list[bytes], ticks: list[list[int]]) -> None:
    """Empty payloads and unmatched clocks must fail before writing even a static codec."""
    from simplecv.segmentation_media import log_encoded_segmentation_images, log_segmentation_video

    path: Path = tmp_path / "invalid.rrd"
    indexes: list[rr.TimeColumn] = [rr.TimeColumn(str(i), sequence=values) for i, values in enumerate(ticks)]
    with rr.RecordingStream("invalid") as rec:
        rec.save(path)
        with pytest.raises(ValueError):
            if video:
                log_segmentation_video(rec, "/mask", data, indexes=indexes)
            else:
                log_encoded_segmentation_images(rec, "/mask", data, indexes=indexes)
    assert not any(str(chunk.entity_path) == "/mask" for chunk in RrdReader(path).stream())


@pytest.mark.parametrize("secondary", [True, False])
def test_every_video_clock_preserves_decode_order(tmp_path: Path, secondary: bool) -> None:
    """A decreasing secondary clock reorders delta frames even when the primary clock is sorted."""
    from simplecv.segmentation_media import log_segmentation_video

    path: Path = tmp_path / "order.rrd"
    indexes: list[rr.TimeColumn] = [
        rr.TimeColumn("time", duration=[0.0, 1.0, 1.0] if secondary else [0.0, 2.0, 1.0]),
        rr.TimeColumn("frame", sequence=[0, 2, 1] if secondary else [0, 1, 1]),
    ]
    with rr.RecordingStream("order") as rec:
        rec.save(path)
        with pytest.raises(ValueError, match="decrease"):
            log_segmentation_video(rec, "/mask", [b"a", b"b", b"c"], indexes=indexes)
        log_segmentation_video(rec, "/ties", [b"a", b"b"], indexes=[rr.TimeColumn("frame", sequence=[1, 1])])
    assert {str(chunk.entity_path) for chunk in RrdReader(path).stream() if str(chunk.entity_path) in ("/mask", "/ties")} == {"/ties"}
