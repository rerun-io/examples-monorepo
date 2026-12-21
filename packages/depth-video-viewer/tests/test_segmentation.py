import importlib.util
from io import BytesIO
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import rerun as rr
import rerun.chunk as rrc
from jaxtyping import UInt8
from numpy import ndarray
from PIL import Image

from depth_video_viewer import segmentation as seg


def _load_simplecv_codec() -> ModuleType:
    path: Path = Path(__file__).resolve().parents[2] / "simplecv/simplecv/segmentation_media.py"
    spec = importlib.util.spec_from_file_location("_simplecv_segmentation_media", path)
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("maximum", [0, 1, 3, 15, 16, 255])
def test_png_preserves_class_ids_as_8_bit_greyscale(maximum: int) -> None:
    labels: UInt8[ndarray, "2 5"] = np.array([[maximum, 0, 1, 0, 1], [0, maximum, 0, maximum, 0]], dtype=np.uint8).clip(max=maximum)
    blob: bytes = seg.encode_segmentation_png(labels)
    assert blob[24:26] == bytes([8, 0])
    np.testing.assert_array_equal(seg.decode_segmentation_png(blob), labels, strict=True)


@pytest.mark.parametrize("bits", [1, 2, 4, 8])
def test_reader_keeps_palette_indices_of_earlier_indexed_pngs(bits: int) -> None:
    """Masks written before 2026-12 are indexed PNGs at the fewest bits; row padding at odd widths must not leak in."""
    top: int = (1 << bits) - 1
    labels: UInt8[ndarray, "2 5"] = np.array([[top, 0, 1, 0, 1], [0, top, 0, top, 0]], dtype=np.uint8)
    image: Image.Image = Image.fromarray(labels)
    image.putpalette(bytes(i for i in range(1 << bits) for _ in range(3)))
    out: BytesIO = BytesIO()
    image.save(out, format="PNG", bits=bits)
    assert out.getvalue()[24:26] == bytes([bits, 3])
    np.testing.assert_array_equal(seg.decode_segmentation_png(out.getvalue()), labels, strict=True)


@pytest.mark.parametrize("maximum", [15, 16, 255])
def test_both_mask_codecs_interoperate_and_decode_legacy_grayscale(maximum: int) -> None:
    """Each writer's PNGs decode with both readers; Pillow's greyscale PNGs decode too."""
    simplecv_seg: ModuleType = _load_simplecv_codec()
    labels: UInt8[ndarray, "2 5"] = np.array([[maximum, 0, 1, 0, 1], [0, maximum, 0, maximum, 0]], dtype=np.uint8)
    for writer in (seg, simplecv_seg):
        blob: bytes = writer.encode_segmentation_png(labels)
        for reader in (seg, simplecv_seg):
            np.testing.assert_array_equal(reader.decode_segmentation_png(blob), labels, strict=True)
    gray_out: BytesIO = BytesIO()
    Image.fromarray(labels, mode="L").save(gray_out, format="PNG")
    for reader in (seg, simplecv_seg):
        np.testing.assert_array_equal(reader.decode_segmentation_png(gray_out.getvalue()), labels, strict=True)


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
    with pytest.raises(ValueError, match="label PNG"):
        seg.decode_segmentation_png(blob.getvalue())
