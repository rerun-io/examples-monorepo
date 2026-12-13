from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import rerun.chunk as rrc
from jaxtyping import UInt8
from numpy import ndarray
from PIL import Image

from depth_video_viewer import segmentation as seg


@pytest.mark.parametrize(("maximum", "bits"), [(0, 1), (1, 1), (2, 2), (3, 2), (4, 4), (15, 4), (16, 8), (255, 8)])
def test_png_preserves_packed_indices(maximum: int, bits: int) -> None:
    """Palette expansion, grey scaling and row padding can all change IDs at odd widths."""
    labels: UInt8[ndarray, "2 5"] = np.array([[maximum, 0, 1, 0, 1], [0, maximum, 0, maximum, 0]], dtype=np.uint8).clip(max=maximum)
    blob: bytes = seg.encode_segmentation_png(labels)
    assert blob[24] == bits
    np.testing.assert_array_equal(seg.decode_segmentation_png(blob), labels, strict=True)


def test_wire_contract(tmp_path: Path) -> None:
    """Stock descriptors would route the mask to the color image visualizer."""
    path: Path = tmp_path / "labels.rrd"
    rec: rr.RecordingStream = rr.RecordingStream("labels")
    rec.save(path)
    png: bytes = seg.encode_segmentation_png(np.array([[1, 2]], np.uint8))
    seg.log_encoded_segmentation_image("png", png, opacity=0.25, draw_order=2.0, recording=rec)
    rec.disconnect()
    batches = [chunk.to_record_batch() for chunk in rrc.RrdReader(path).store().stream()]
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
