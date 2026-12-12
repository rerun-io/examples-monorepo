"""Lossless class IDs for the canonical viewer.

The descriptors mirror depth_video_viewer/segmentation.py so dataset writers need
no viewer dependency. AnnotationContext supplies the display colours and labels.
"""

import subprocess
from io import BytesIO
from typing import Literal

import numpy as np
import rerun as rr
from jaxtyping import Int64, UInt8
from numpy import ndarray
from PIL import Image

from simplecv.catalog_video_codec import decode_on_cpu
from simplecv.nvenc import resolve_ffmpeg, split_ivf


def decode_segmentation_png(blob: bytes) -> UInt8[ndarray, "h w"]:
    """Read the class IDs of an indexed PNG without applying its display palette."""
    with Image.open(BytesIO(blob), formats=["PNG"]) as image:
        if image.mode != "P":
            raise ValueError(f"expected an indexed PNG, got {image.mode}")
        return np.asarray(image, dtype=np.uint8)


def encode_segmentation_png(labels: UInt8[ndarray, "h w"]) -> bytes:
    """Pack and verify an indexed PNG.

    Args:
        labels: UInt8[ndarray, "h w"] class IDs.

    Raises:
        ValueError: The mask is empty or has the wrong type or rank.
        RuntimeError: Encoding changed the mask.
    """
    if labels.dtype != np.uint8 or labels.ndim != 2 or not labels.size:
        raise ValueError("expected a nonempty uint8 mask")
    maximum: int = int(labels.max())
    bits: int = next(width for width in (1, 2, 4, 8) if maximum < 1 << width)
    image: Image.Image = Image.fromarray(labels)
    # Assigning a palette directly avoids quantization, which can renumber sparse IDs.
    image.putpalette(bytes(i for i in range(1 << bits) for _ in range(3)))
    output: BytesIO = BytesIO()
    image.save(output, format="PNG", bits=bits)
    blob: bytes = output.getvalue()
    if not np.array_equal(decode_segmentation_png(blob), labels):
        raise RuntimeError("lossless PNG round trip changed class IDs")
    return blob


def _field(name: str, field: str, batch: rr.ComponentBatchMixin) -> rr.DescribedComponentBatch:
    return batch.described(rr.ComponentDescriptor(f"{name}:{field}", archetype=f"rerun.archetypes.{name}", component_type=batch.component_type()))


def _validate_rows(payloads: list[bytes], indexes: list[rr.TimeColumn], *, video: bool) -> None:
    if not payloads or not all(payloads):
        raise ValueError("expected at least one mask and no zero-byte payloads")
    if not indexes:
        raise ValueError("expected at least one mask timeline")
    for index in indexes:
        column = index.as_arrow_array()
        if len(column) != len(payloads):
            raise ValueError(f"{index.timeline_name()}: {len(column)} timestamps for {len(payloads)} masks")
        if video:
            ticks: Int64[ndarray, "n"] = column.cast("int64").to_numpy()
            if (ticks[1:] < ticks[:-1]).any():
                raise ValueError(f"{index.timeline_name()}: timestamps decrease and would change decode order")


def log_encoded_segmentation_images(recording: rr.RecordingStream, entity: str, blobs: list[bytes], *, indexes: list[rr.TimeColumn]) -> None:
    """Write one indexed PNG and its MIME type per row of the supplied timelines."""
    _validate_rows(blobs, indexes, video=False)
    name: str = "EncodedSegmentationImage"
    rr.send_columns(
        entity,
        indexes=indexes,
        columns=[
            _field(name, "blob", rr.components.BlobBatch(blobs)).partition(),
            _field(name, "media_type", rr.components.MediaTypeBatch(["image/png"] * len(blobs))).partition(),
        ],
        recording=recording,
    )


def log_segmentation_video(recording: rr.RecordingStream, entity: str, samples: list[bytes], *, indexes: list[rr.TimeColumn]) -> None:
    """Write a lossless AV1 mask stream in decode order with a static codec."""
    _validate_rows(samples, indexes, video=True)
    name: str = "SegmentationVideoStream"
    recording.log(entity, [_field(name, "codec", rr.components.VideoCodecBatch([rr.components.VideoCodec.AV1]))], static=True)
    sample = _field(name, "sample", rr.components.VideoSampleBatch(samples))
    rr.send_columns(entity, indexes=indexes, columns=[sample.partition()], recording=recording)


def encode_segmentation_av1(
    labels: UInt8[ndarray, "n h w"], *, preset: Literal["allintra", "realtime"] = "allintra", threads: int = 8
) -> list[bytes]:
    """Encode full-range monochrome AV1 and compare every decoded plane to its source.

    Args:
        labels: UInt8[ndarray, "n h w"] class IDs in presentation order.
        preset: Independent frames or realtime encoding with a 30-frame GOP.
        threads: libaom thread count.

    Raises:
        ValueError: The mask stack is empty or has the wrong type or rank.
        RuntimeError: Encoding changed the class IDs or sample count.
    """
    if labels.dtype != np.uint8 or labels.ndim != 3 or not labels.size:
        raise ValueError("expected nonempty uint8 masks")
    n, height, width = labels.shape
    intra: bool = preset == "allintra"
    # Limited range can collapse adjacent class IDs even when the codec is lossless.
    command: list[str] = [
        str(resolve_ffmpeg()), "-hide_banner", "-loglevel", "error", "-xerror", "-f", "rawvideo", "-pix_fmt", "gray",
        "-color_range", "pc", "-s", f"{width}x{height}", "-r", "30", "-i", "pipe:0", "-color_range", "pc",
        "-g", "0" if intra else "30", "-crf", "0", "-c:v", "libaom-av1", "-usage", preset, "-cpu-used", "6" if intra else "8",
        "-threads", str(threads), "-lag-in-frames", "0", "-aom-params", "lossless=1", "-f", "ivf", "pipe:1",
    ]  # fmt: skip
    samples: list[bytes] = split_ivf(subprocess.run(command, input=labels.tobytes(), stdout=subprocess.PIPE, check=True).stdout)
    if len(samples) != n:
        raise RuntimeError(f"expected {n} AV1 samples, got {len(samples)}")
    index: int = 0
    for index, frame in enumerate(decode_on_cpu(samples, "av1"), start=1):
        if index > n or not np.array_equal(frame.to_ndarray(), labels[index - 1]):
            raise RuntimeError(f"lossless AV1 round trip changed class IDs at frame {index}")
    if index != n:
        raise RuntimeError(f"expected {n} decoded frames, got {index}")
    return samples
