from io import BytesIO

import numpy as np
import rerun as rr
from jaxtyping import UInt8
from numpy import ndarray
from PIL import Image

from depth_video_viewer.encode import require


def decode_segmentation_png(blob: bytes) -> UInt8[ndarray, "h w"]:
    with Image.open(BytesIO(blob), formats=["PNG"]) as image:
        require(image.mode in ("P", "L", "1"), f"expected indexed or grayscale PNG of at most 8 bits, got {image.mode}")
        labels: UInt8[ndarray, "h w"] = np.asarray(image, dtype=np.uint8)
        # Pillow expands sub-byte grayscale to full range.
        return labels >> (8 - blob[24]) if image.mode == "L" and blob[24] < 8 else labels

def encode_segmentation_png(labels: UInt8[ndarray, "h w"]) -> bytes:
    require(labels.dtype == np.uint8 and labels.ndim == 2 and labels.size > 0, "expected a nonempty uint8 mask")
    maximum: int = int(labels.max())
    bits: int = next(b for b in (1, 2, 4, 8) if maximum < 1 << b)
    image: Image.Image = Image.fromarray(labels)
    if bits < 8:
        image.putpalette(bytes(i for i in range(1 << bits) for _ in range(3)))
    output: BytesIO = BytesIO()
    image.save(output, format="PNG", bits=bits)
    blob: bytes = output.getvalue()
    require(np.array_equal(labels, decode_segmentation_png(blob)), "PNG changed class IDs", RuntimeError)
    return blob

def _field(name: str, field: str, batch: rr.ComponentBatchMixin) -> rr.DescribedComponentBatch:
    return batch.described(rr.ComponentDescriptor(f"{name}:{field}", archetype=f"rerun.archetypes.{name}", component_type=batch.component_type()))

def _style(name: str, opacity: float | None, draw_order: float | None) -> list[rr.DescribedComponentBatch]:
    return [_field(name, field, batch([value])) for field, batch, value in (
        ("opacity", rr.components.OpacityBatch, opacity), ("draw_order", rr.components.DrawOrderBatch, draw_order)) if value is not None]

def log_encoded_segmentation_image(
    entity: str, blob: bytes, *, opacity: float | None = None, draw_order: float | None = None,
    static: bool = False, recording: rr.RecordingStream | None = None,
) -> None:
    name: str = "EncodedSegmentationImage"
    data: rr.DescribedComponentBatch = _field(name, "blob", rr.components.BlobBatch([blob]))
    mime: rr.DescribedComponentBatch = _field(name, "media_type", rr.components.MediaTypeBatch(["image/png"]))
    rr.log(entity, [data, mime, *_style(name, opacity, draw_order)], static=static, recording=recording)
