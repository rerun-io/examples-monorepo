"""Shared mask writers: two-colour palette PNGs (MAMMA, MammaSyn) and class-id masks (FORM-HOI, HO-Cap)."""

import io
from collections.abc import Iterable
from concurrent.futures import Executor
from itertools import batched

import cv2
import numpy as np
import rerun as rr
from jaxtyping import Int64, UInt8
from numpy import ndarray
from PIL import Image
from simplecv.segmentation_media import encode_segmentation_png, log_encoded_segmentation_images

from dataforge.logging_toolkit import frame_index_column, time_column

CLASS_ID_BATCH_FRAMES, CLASS_ID_ENCODE_THREADS = 64, 8
MASK_OPACITY: float = 0.5  # explicit: at 1.0 Rerun 0.38 can draw translucent PNG transparent pixels black


def palette_png(gray: ndarray, size: tuple[int, int], colour: tuple[int, int, int]) -> bytes:
    # No jaxtyping on locals: called from worker threads; concurrent beartype cache growth raises RuntimeError.
    if gray.shape[::-1] != size:
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    paletted: Image.Image = Image.frombuffer("P", size, (gray >= 128).astype(np.uint8), "raw", "P", 0, 1)
    paletted.putpalette([0, 0, 0, *colour])
    buf = io.BytesIO()
    paletted.save(buf, format="PNG", transparency=bytes([0, 255]))
    return buf.getvalue()


def write_class_id_masks(
    recording: rr.RecordingStream, entity: str, context: rr.AnnotationContext, frames: Iterable[tuple[int, UInt8[ndarray, "h w"]]],
    *, times_ns: Int64[ndarray, "n"], frame_indices: Int64[ndarray, "n"], pool: Executor,
) -> int:
    """Log static ``context`` and lossless 8-bit greyscale PNG ``EncodedSegmentationImage`` batches; insert ``Clear`` on gaps.

    ``frames`` must yield ``(row, labels)`` pairs with strictly increasing zero-based row offsets in ``0..len(times_ns) - 1``.
    """
    recording.log(entity, context, static=True)
    count, written, gaps, previous = len(times_ns), 0, [], None
    for batch in batched(frames, CLASS_ID_BATCH_FRAMES):
        rows: Int64[ndarray, "b"] = np.fromiter((row for row, _ in batch), dtype=np.int64, count=len(batch))
        for row in rows.tolist():
            if row < 0 or row >= count:
                raise ValueError(f"{entity}: mask row {row} is outside 0..{count - 1}")
            if previous is not None and row <= previous:
                raise ValueError(f"{entity}: mask row {row} is not strictly after previous row {previous}")
            if previous is not None and row > previous + 1:
                gaps.append(previous + 1)
            previous = row
        blobs: list[bytes] = list(pool.map(encode_segmentation_png, [ids for _, ids in batch]))
        log_encoded_segmentation_images(recording, entity, blobs, indexes=[time_column(times_ns[rows]), frame_index_column(frame_indices[rows])])
        written += len(blobs)
    if previous is not None and previous + 1 < count:
        gaps.append(previous + 1)
    if gaps:
        cleared: Int64[ndarray, "g"] = np.asarray(gaps, dtype=np.int64)
        recording.send_columns(entity, indexes=[time_column(times_ns[cleared]), frame_index_column(frame_indices[cleared])], columns=rr.Clear.columns(is_recursive=[False] * len(gaps)))
    return written
