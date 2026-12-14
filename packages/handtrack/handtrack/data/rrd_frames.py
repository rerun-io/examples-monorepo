"""A segment's camera videos straight from its base-layer ``.rrd`` (``rerun.chunk.RrdReader``), for the tracker scorecard
(``eval.coco_segment``), which reads whole segments.

Training no longer reads ``.rrd`` files: the dataloader fetches each curated frame's GOP window from the catalog
(``simplecv.rerun_dataloader.KeyedBatchNvdecDecoder``), as fast as the file on Rerun DB Local once the per-segment index queries are gone
(benchmark 2026-12-01, catalog-video-benchmark.html#e2).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
from jaxtyping import Bool, Int64, UInt8
from numpy import ndarray
from rerun.chunk import RrdReader
from simplecv.catalog_video import catalog_codec, packet_views
from simplecv.catalog_video_codec import CatalogCodecName


@dataclass(frozen=True, slots=True)
class CameraVideo:
    """One camera's encoded samples from a ``.rrd``, sorted by ``frame_index``."""

    frames: Int64[ndarray, "n"]
    samples: list[UInt8[ndarray, "b"]]
    keyframes: Bool[ndarray, "n"]
    codec: CatalogCodecName


def read_videos(path: str | Sequence[str], cameras: Sequence[str], *, entities: Sequence[str] | None = None, frame_clock: str = "frame_index") -> list[CameraVideo]:
    """Every camera's video samples, keyframe flags (logged on separate rows or not at all) and codec, by frame.

    Args:
        path: The ``.rrd`` holding the videos, or a segment's local layer files (an in-place segment's video is in its source layer).
        cameras: The cameras, in order.
        entities: Each camera's video entity; default ``<camera>/pinhole/video``.
        frame_clock: The videos' frame clock (``simplecv.catalog_video_reader.dataset_clock``).
    """
    paths: list[str] = [path] if isinstance(path, str) else list(path)
    entities = [f"{camera}/pinhole/video" for camera in cameras] if entities is None else list(entities)
    rows: dict[str, dict[str, list]] = {e: {"frames": [], "samples": [], "key_frames": [], "codec": []} for e in entities}
    chunks = (chunk for file in paths for chunk in RrdReader(file).stream().filter(content=entities).to_chunks())
    for chunk in chunks:
        if chunk.entity_path not in rows:
            continue
        batch: pa.RecordBatch = chunk.to_record_batch()
        entry: dict[str, list] = rows[chunk.entity_path]
        names: list[str] = batch.schema.names
        if "VideoStream:codec" in names:
            entry["codec"].append(batch.column("VideoStream:codec"))
        if frame_clock not in names:
            continue
        frame: Int64[ndarray, "r"] = batch.column(frame_clock).to_numpy(zero_copy_only=False).astype(np.int64)
        if "VideoStream:sample" in names:
            column: pa.Array = batch.column("VideoStream:sample")
            valid: Bool[ndarray, "r"] = column.is_valid().to_numpy(zero_copy_only=False)
            entry["frames"].extend(frame[valid].tolist())
            entry["samples"].extend(packet_views(pa.chunked_array([column.filter(pa.array(valid))])))  # one view per non-null row
        if "VideoStream:is_keyframe" in names:
            flags: pa.Array = batch.column("VideoStream:is_keyframe")
            set_flags: list = flags.to_pylist()
            entry["key_frames"].extend(int(f) for f, v in zip(frame.tolist(), set_flags, strict=True) if v and any(bool(x) for x in v))
    out: list[CameraVideo] = []
    for entity in entities:
        entry = rows[entity]
        frames: Int64[ndarray, "n"] = np.asarray(entry["frames"], dtype=np.int64)
        order: Int64[ndarray, "n"] = np.argsort(frames, kind="stable")
        keyed: set[int] = set(entry["key_frames"])
        codec: CatalogCodecName = catalog_codec(pa.chunked_array(entry["codec"]), f"{paths} {entity}") if entry["codec"] else "h264"
        out.append(CameraVideo(frames=frames[order], samples=[entry["samples"][i] for i in order],
                               keyframes=np.asarray([int(f) in keyed for f in frames[order]], dtype=bool), codec=codec))
    return out
