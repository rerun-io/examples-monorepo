import subprocess
from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import rerun as rr
import rerun.chunk as rrc
from jaxtyping import Int64, UInt8
from numpy import ndarray
from PIL import Image

from depth_video_viewer import segmentation as seg
from depth_video_viewer.encode import join_ivf


@pytest.mark.parametrize(("maximum", "bits"), [(0, 1), (1, 1), (2, 2), (3, 2), (4, 4), (15, 4), (16, 8), (255, 8)])
def test_png_preserves_packed_indices(maximum: int, bits: int) -> None:
    """Palette expansion, grey scaling and row padding can all change IDs at odd widths."""
    labels: UInt8[ndarray, "2 5"] = np.array([[maximum, 0, 1, 0, 1], [0, maximum, 0, maximum, 0]], dtype=np.uint8).clip(max=maximum)
    blob: bytes = seg.encode_segmentation_png(labels)
    assert blob[24] == bits
    np.testing.assert_array_equal(seg.decode_segmentation_png(blob), labels, strict=True)


@pytest.mark.parametrize("codec", ["allintra", "realtime", "libx265"])
def test_video_preserves_full_range_and_frame_boundaries(codec: Literal["allintra", "realtime", "libx265"]) -> None:
    """Limited range merges IDs 0/1/2 and reordered frames put masks on the wrong timestamps."""
    labels: UInt8[ndarray, "5 32 64"] = np.random.default_rng(42).integers(0, 256, (5, 32, 64), dtype=np.uint8)
    labels[:, :4, :] = np.arange(4, dtype=np.uint8)[None, :, None]
    if codec == "libx265":
        samples: list[bytes] = seg.encode_segmentation_hevc(labels, gop=2)
        decoded: UInt8[ndarray, "5 32 64"] = seg.decode_segmentation_hevc(samples, 32, 64)
    else:
        samples = seg.encode_segmentation_av1(labels, gop=2, preset=codec, threads=1)
        decoded = seg.decode_segmentation_av1(samples, 32, 64)
    # Raw Y can still be byte-exact when the stream misleads a range-aware decoder.
    stream: bytes = b"".join(samples) if codec == "libx265" else join_ivf(samples, 32, 64)
    probe: list[str] = ["ffprobe", "-v", "error", "-show_entries", "stream=color_range,has_b_frames", "-of", "default=nw=1", "pipe:0"]
    metadata: bytes = subprocess.check_output(probe, input=stream)
    assert b"color_range=pc" in metadata
    assert b"has_b_frames=0" in metadata
    assert len(samples) == len(labels)
    np.testing.assert_array_equal(decoded, labels, strict=True)


@pytest.mark.parametrize("codec", [rr.components.VideoCodec.AV1, rr.components.VideoCodec.H265])
def test_wire_contract(tmp_path: Path, codec: rr.components.VideoCodec) -> None:
    """A string codec, stock descriptors or a static sample makes the mask undiscoverable on seek."""
    path: Path = tmp_path / "labels.rrd"
    rec: rr.RecordingStream = rr.RecordingStream("labels")
    rec.save(path)
    times: Int64[ndarray, "2"] = np.array([1_700_000_000_000_000_001, 1_700_000_000_000_000_002], dtype=np.int64)
    seg.log_segmentation_video("video", [b"a", b"b"], times, codec=codec, opacity=0.5, draw_order=1.0, recording=rec)
    png: bytes = seg.encode_segmentation_png(np.array([[1, 2]], np.uint8))
    seg.log_encoded_segmentation_image("png", png, opacity=0.25, draw_order=2.0, recording=rec)
    rec.disconnect()
    batches = [chunk.to_record_batch() for chunk in rrc.RrdReader(path).store().stream()]
    static = next(batch for batch in batches if "SegmentationVideoStream:codec" in batch.schema.names)
    assert "video_time" not in static.schema.names
    assert static.column("SegmentationVideoStream:codec").to_pylist() == [[codec.value]]
    assert static.column("SegmentationVideoStream:opacity").to_pylist() == [[0.5]]
    assert static.column("SegmentationVideoStream:draw_order").to_pylist() == [[1.0]]
    temporal = next(batch for batch in batches if "SegmentationVideoStream:sample" in batch.schema.names)
    assert temporal.column("video_time").cast("int64").to_pylist() == times.tolist()
    assert [bytes(row[0]) for row in temporal.column("SegmentationVideoStream:sample").to_pylist()] == [b"a", b"b"]
    image = next(batch for batch in batches if "EncodedSegmentationImage:blob" in batch.schema.names)
    assert bytes(image.column("EncodedSegmentationImage:blob").to_pylist()[0][0]) == png
    assert image.column("EncodedSegmentationImage:media_type").to_pylist() == [["image/png"]]
    assert image.column("EncodedSegmentationImage:opacity").to_pylist() == [[0.25]]
    assert image.column("EncodedSegmentationImage:draw_order").to_pylist() == [[2.0]]


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "LA"])
def test_reject_color_masks(mode: str) -> None:
    """Dropping channels from color PNGs mislabels pixels with the first color component."""
    blob: BytesIO = BytesIO()
    Image.new(mode, (3, 2)).save(blob, format="PNG")
    with pytest.raises(ValueError, match="indexed or grayscale"):
        seg.decode_segmentation_png(blob.getvalue())


@pytest.mark.parametrize(
    ("samples", "times", "reason"),
    [
        ([b"a"], [1, 2], "samples for"),
        ([b"a", b"b"], [2, 1], "decrease"),
        ([b""], [1], "zero-byte"),
    ],
)
def test_reject_invalid_video_rows(samples: list[bytes], times: list[int], reason: str) -> None:
    """Mismatched, reordered or empty packets would corrupt the reference chain on seek."""
    with pytest.raises(ValueError, match=reason):
        seg.log_segmentation_video("mask", samples, np.array(times, dtype=np.int64))


def test_reject_unsupported_codec() -> None:
    """Tagging a label stream with an unsupported color codec would create an unreadable recording."""
    with pytest.raises(ValueError, match="AV1 or H265"):
        seg.log_segmentation_video("mask", [b"x"], np.array([1], dtype=np.int64), codec=rr.components.VideoCodec.H264)


def test_reject_odd_hevc_dimensions() -> None:
    """4:2:0 chroma planes would overrun the packed frame at odd widths."""
    with pytest.raises(ValueError, match="even dimensions"):
        seg.encode_segmentation_hevc(np.zeros((1, 32, 33), dtype=np.uint8))


@pytest.mark.parametrize("gop", [0, 1001])
def test_reject_unseekable_gops(gop: int) -> None:
    """The viewer gives up before finding the keyframe of a GOP longer than 1000."""
    with pytest.raises(ValueError, match="gop"):
        seg.encode_segmentation_av1(np.zeros((1, 32, 32), dtype=np.uint8), gop=gop, preset="realtime")
