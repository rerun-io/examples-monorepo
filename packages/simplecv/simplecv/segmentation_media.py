from io import BytesIO

import numpy as np
import rerun as rr
from jaxtyping import UInt8
from numpy import ndarray
from PIL import Image


def decode_segmentation_png(blob: bytes) -> UInt8[ndarray, "h w"]:
    with Image.open(BytesIO(blob), formats=["PNG"]) as image:
        if image.mode != "P":
            raise ValueError(f"expected an indexed PNG, got {image.mode}")
        return np.asarray(image, dtype=np.uint8)

def encode_segmentation_png(labels: UInt8[ndarray, "h w"]) -> bytes:
    if labels.dtype != np.uint8 or labels.ndim != 2 or not labels.size:
        raise ValueError("expected a nonempty uint8 mask")
    maximum: int = int(labels.max())
    bits: int = next(width for width in (1, 2, 4, 8) if maximum < 1 << width)
    image: Image.Image = Image.fromarray(labels)
    image.putpalette(bytes(i for i in range(1 << bits) for _ in range(3)))
    output: BytesIO = BytesIO()
    image.save(output, format="PNG", bits=bits)
    blob: bytes = output.getvalue()
    if not np.array_equal(decode_segmentation_png(blob), labels):
        raise RuntimeError("lossless PNG round trip changed class IDs")
    return blob

def _field(name: str, field: str, batch: rr.ComponentBatchMixin) -> rr.DescribedComponentBatch:
    return batch.described(rr.ComponentDescriptor(f"{name}:{field}", archetype=f"rerun.archetypes.{name}", component_type=batch.component_type()))

def log_encoded_segmentation_images(recording: rr.RecordingStream, entity: str, blobs: list[bytes], *, indexes: list[rr.TimeColumn]) -> None:
    if not blobs or not all(blobs):
        raise ValueError("expected at least one mask and no zero-byte payloads")
    if not indexes:
        raise ValueError("expected at least one mask timeline")
    for index in indexes:
        count: int = len(index.as_arrow_array())
        if count != len(blobs):
            raise ValueError(f"{index.timeline_name()}: {count} timestamps for {len(blobs)} masks")
    name: str = "EncodedSegmentationImage"
    blob: rr.DescribedComponentBatch = _field(name, "blob", rr.components.BlobBatch(blobs))
    mime: rr.DescribedComponentBatch = _field(name, "media_type", rr.components.MediaTypeBatch(["image/png"] * len(blobs)))
    recording.send_columns(entity, indexes=indexes, columns=[blob.partition(), mime.partition()])
