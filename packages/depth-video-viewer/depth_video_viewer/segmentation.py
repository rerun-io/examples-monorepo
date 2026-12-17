import depth_png
import numpy as np
import rerun as rr
from jaxtyping import UInt8
from numpy import ndarray

SEGMENTATION_PNG_LEVEL: int = 9
"""zlib level of class-ID PNGs: 8-bit grey at level 9 is as small as the 1-4-bit indexed PNGs written before (ARKit
confidence: 1,204 vs 1,192 bytes a frame) and still encodes a 256x192 map in about 0.6 ms."""


def decode_segmentation_png(blob: bytes) -> UInt8[ndarray, "h w"]:
    """Class IDs of a greyscale or indexed PNG at 1-8 bits: the stored grey value or the palette index."""
    return depth_png.decode_labels(blob)


def encode_segmentation_png(labels: UInt8[ndarray, "h w"]) -> bytes:
    """Class IDs as an 8-bit greyscale PNG, checked by decoding it again."""
    if labels.dtype != np.uint8 or labels.ndim != 2 or not labels.size:
        raise ValueError("expected a nonempty uint8 mask")
    blob: bytes = depth_png.encode(np.ascontiguousarray(labels), level=SEGMENTATION_PNG_LEVEL, threads=1)
    if not np.array_equal(decode_segmentation_png(blob), labels):
        raise RuntimeError("lossless PNG round trip changed class IDs")
    return blob


def _field(name: str, field: str, batch: rr.ComponentBatchMixin) -> rr.DescribedComponentBatch:
    return batch.described(rr.ComponentDescriptor(f"{name}:{field}", archetype=f"rerun.archetypes.{name}", component_type=batch.component_type()))


def log_encoded_segmentation_image(
    entity: str, blob: bytes, *, opacity: float | None = None, draw_order: float | None = None,
    static: bool = False, recording: rr.RecordingStream | None = None,
) -> None:
    name: str = "EncodedSegmentationImage"
    style = [_field(name, f, b([v])) for f, b, v in (("opacity", rr.components.OpacityBatch, opacity), ("draw_order", rr.components.DrawOrderBatch, draw_order)) if v is not None]
    rr.log(entity, [_field(name, "blob", rr.components.BlobBatch([blob])), _field(name, "media_type", rr.components.MediaTypeBatch(["image/png"])), *style], static=static, recording=recording)
