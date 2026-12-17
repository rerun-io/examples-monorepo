"""Lossless segmentation media for the canonical viewer."""

import importlib.util
from io import BytesIO
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import rerun as rr
from jaxtyping import UInt8
from numpy import ndarray
from PIL import Image
from rerun.chunk import RrdReader


def _load_viewer_codec() -> ModuleType:
    path: Path = Path(__file__).resolve().parents[2] / "depth-video-viewer/depth_video_viewer/segmentation.py"
    spec = importlib.util.spec_from_file_location("_depth_video_viewer_segmentation", path)
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_writer_emits_8_bit_greyscale_with_sparse_ids_and_unaligned_rows() -> None:
    """Class IDs are stored as 8-bit grey values: no palette to renumber them, no partial byte to lose the row end."""
    from simplecv.segmentation_media import decode_segmentation_png, encode_segmentation_png

    labels: UInt8[ndarray, "2 5"] = np.array([[0, 2, 0, 2, 2], [2, 0, 0, 2, 0]], dtype=np.uint8)
    blob: bytes = encode_segmentation_png(labels)
    assert blob[24:26] == bytes([8, 0])
    with Image.open(BytesIO(blob)) as image:
        np.testing.assert_array_equal(np.asarray(image), labels)
    np.testing.assert_array_equal(decode_segmentation_png(blob), labels, strict=True)


def _pillow_indexed(labels: UInt8[ndarray, "h w"], bits: int, palette: bytes | None = None) -> bytes:
    """A class-ID PNG as the earlier PIL writer stored it (dataforge confidence and masks before depth_png)."""
    image: Image.Image = Image.fromarray(labels)
    image.putpalette(palette if palette is not None else bytes(i for i in range(1 << bits) for _ in range(3)))
    out: BytesIO = BytesIO()
    image.save(out, format="PNG", bits=bits)
    return out.getvalue()


@pytest.mark.parametrize("bits", [1, 2, 4, 8])
def test_reader_keeps_class_ids_of_earlier_indexed_pngs(bits: int) -> None:
    """Registered layers hold indexed PNGs at 1-8 bits; their class IDs must read back exactly."""
    from simplecv.segmentation_media import decode_segmentation_png

    labels: UInt8[ndarray, "3 7"] = (np.arange(21).reshape(3, 7) * 37 % (1 << bits)).astype(np.uint8)
    np.testing.assert_array_equal(decode_segmentation_png(_pillow_indexed(labels, bits)), labels, strict=True)
    colours: bytes = bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 9, 9, 9] + [0] * (3 * 252))
    np.testing.assert_array_equal(decode_segmentation_png(_pillow_indexed(labels, bits, colours[: 3 << bits])), labels, strict=True)


@pytest.mark.parametrize("maximum", [15, 16, 255])
def test_writers_interoperate_and_reader_accepts_greyscale(maximum: int) -> None:
    """simplecv and the viewer's codec read each other's PNGs; plain 8-bit and 1-bit greyscale PNGs decode too."""
    from simplecv import segmentation_media

    viewer_seg: ModuleType = _load_viewer_codec()
    labels: UInt8[ndarray, "2 5"] = np.array([[maximum, 0, 1, 0, 1], [0, maximum, 0, maximum, 0]], dtype=np.uint8)
    for writer in (segmentation_media, viewer_seg):
        blob: bytes = writer.encode_segmentation_png(labels)
        assert blob[24:26] == bytes([8, 0])
        for reader in (segmentation_media, viewer_seg):
            np.testing.assert_array_equal(reader.decode_segmentation_png(blob), labels, strict=True)
    gray_out: BytesIO = BytesIO()
    Image.fromarray(labels, mode="L").save(gray_out, format="PNG")
    np.testing.assert_array_equal(segmentation_media.decode_segmentation_png(gray_out.getvalue()), labels, strict=True)
    mono_labels: UInt8[ndarray, "2 5"] = (labels > 0).astype(np.uint8)
    mono_out: BytesIO = BytesIO()
    Image.fromarray((mono_labels * 255).astype(np.uint8), mode="L").convert("1").save(mono_out, format="PNG")
    np.testing.assert_array_equal(segmentation_media.decode_segmentation_png(mono_out.getvalue()), mono_labels, strict=True)


def test_reader_refuses_colour_pngs() -> None:
    """An RGB image is not a class-ID map; reading it as one would return the wrong numbers."""
    from simplecv.segmentation_media import decode_segmentation_png

    out: BytesIO = BytesIO()
    Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(out, format="PNG")
    with pytest.raises(ValueError, match="label PNG"):
        decode_segmentation_png(out.getvalue())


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
    assert [png[24:26] for png in stored] == [bytes([8, 0])] * 4


def test_changed_png_class_id_aborts_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the mandatory round trip a single corrupted ID reaches the recording."""
    from simplecv import segmentation_media

    labels: UInt8[ndarray, "1 2"] = np.array([[0, 2]], dtype=np.uint8)
    monkeypatch.setattr(segmentation_media, "decode_segmentation_png", lambda blob: np.array([[0, 1]], dtype=np.uint8))
    with pytest.raises(RuntimeError, match="class IDs"):
        segmentation_media.encode_segmentation_png(labels)


@pytest.mark.parametrize(("data", "ticks"), [([], [[]]), ([b""], [[0]]), ([b"a"], []), ([b"a"], [[0], [0, 1]])])
def test_invalid_mask_rows_leave_no_recording(tmp_path: Path, data: list[bytes], ticks: list[list[int]]) -> None:
    """Empty payloads and unmatched clocks must fail before writing a mask."""
    from simplecv.segmentation_media import log_encoded_segmentation_images

    path: Path = tmp_path / "invalid.rrd"
    indexes: list[rr.TimeColumn] = [rr.TimeColumn(str(i), sequence=values) for i, values in enumerate(ticks)]
    with rr.RecordingStream("invalid") as rec:
        rec.save(path)
        with pytest.raises(ValueError):
            log_encoded_segmentation_images(rec, "/mask", data, indexes=indexes)
    assert not any(str(chunk.entity_path) == "/mask" for chunk in RrdReader(path).stream())


@pytest.mark.parametrize("arrow_kind", ["list_binary", "list_list_u8"])
def test_encoded_segmentation_decoder_restores_exact_class_ids(arrow_kind: str) -> None:
    """The dataloader decoder reads both Arrow blob layouts back to exact class IDs; a null row is None."""
    pytest.importorskip("torchcodec", reason="simplecv.rerun_dataloader needs torchcodec")
    import pyarrow as pa
    import torch
    from numpy.testing import assert_array_equal
    from rerun.experimental.dataloader import DecodeRequest, FieldBatch

    from simplecv.rerun_dataloader import EncodedSegmentationDecoder
    from simplecv.segmentation_media import encode_segmentation_png

    masks: list[UInt8[ndarray, "4 5"]] = [np.arange(20, dtype=np.uint8).reshape(4, 5) % 3, np.full((4, 5), 2, dtype=np.uint8)]
    blobs: list[bytes] = [encode_segmentation_png(m) for m in masks]
    column: pa.Array
    if arrow_kind == "list_binary":
        column = pa.array([[blobs[0]], None, [blobs[1]]], type=pa.list_(pa.binary()))
    else:
        column = pa.array([[list(blobs[0])], None, [list(blobs[1])]], type=pa.list_(pa.list_(pa.uint8())))
    requests: list[DecodeRequest] = [DecodeRequest(pos, "seg-0", np.timedelta64(pos, "ns"), (pos,), (pos,), True) for pos in range(3)]

    decoded = EncodedSegmentationDecoder().decode(FieldBatch(column=column), requests)

    assert decoded[0] is not None and decoded[0].dtype == torch.uint8
    assert_array_equal(decoded[0].numpy(), masks[0].reshape(-1), strict=True)
    assert decoded[1] is None
    assert decoded[2] is not None and decoded[2].dtype == torch.uint8
    assert_array_equal(decoded[2].numpy(), masks[1].reshape(-1), strict=True)
