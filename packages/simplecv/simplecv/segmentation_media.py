from io import BytesIO

import numpy as np
import rerun as rr
from jaxtyping import UInt8
from numpy import ndarray
from PIL import Image


def decode_segmentation_png(blob: bytes) -> UInt8[ndarray, "h w"]:
    with Image.open(BytesIO(blob), formats=["PNG"]) as image:
        if image.mode not in ("P", "L", "1"):
            raise ValueError(f"expected indexed or grayscale PNG of at most 8 bits, got {image.mode}")
        labels: UInt8[ndarray, "h w"] = np.asarray(image, dtype=np.uint8)
        return labels >> (8 - blob[24]) if image.mode == "L" and blob[24] < 8 else labels  # Pillow expands sub-byte L


def encode_segmentation_png(labels: UInt8[ndarray, "h w"]) -> bytes:
    if labels.dtype != np.uint8 or labels.ndim != 2 or not labels.size:
        raise ValueError("expected a nonempty uint8 mask")
    bits: int = next(b for b in (1, 2, 4, 8) if int(labels.max()) < 1 << b)
    image: Image.Image = Image.fromarray(labels)
    image.putpalette(bytes(i for i in range(1 << bits) for _ in range(3)))
    out = BytesIO()
    image.save(out, format="PNG", bits=bits)
    blob: bytes = out.getvalue()
    if not np.array_equal(decode_segmentation_png(blob), labels):
        raise RuntimeError("lossless PNG round trip changed class IDs")
    return blob


def _field(name: str, field: str, batch: rr.ComponentBatchMixin) -> rr.DescribedComponentBatch:
    return batch.described(rr.ComponentDescriptor(f"{name}:{field}", archetype=f"rerun.archetypes.{name}", component_type=batch.component_type()))


def log_encoded_segmentation_images(recording: rr.RecordingStream, entity: str, blobs: list[bytes], *, indexes: list[rr.TimeColumn]) -> None:
    if not blobs or not all(blobs) or not indexes or any(len(ix.as_arrow_array()) != len(blobs) for ix in indexes):
        raise ValueError("expected nonempty masks and matching mask timelines")
    name: str = "EncodedSegmentationImage"
    recording.send_columns(entity, indexes=indexes, columns=[_field(name, "blob", rr.components.BlobBatch(blobs)).partition(), _field(name, "media_type", rr.components.MediaTypeBatch(["image/png"] * len(blobs))).partition()])
