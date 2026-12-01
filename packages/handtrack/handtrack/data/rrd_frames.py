"""Frames straight from a segment's base-layer ``.rrd`` (``rerun.chunk.RrdReader``), decoded on NVDEC: the training frame source when
the catalog serves video too slowly.

2026-12-01: opening one GSI RoboCap-10k segment's six videos through the catalog took 7-50 s (dgx-spark:51234 and a local server
alike), while reading the same base ``.rrd`` from the NAS took 0.1-0.6 s and NVDEC decoded its ~3 fps samples in ~1-2 s. The
catalog still answers everything else (segment lists, labels); only the video bytes come from the file the catalog registered.
"""

import itertools
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import torch
from jaxtyping import Bool, Int64, UInt8
from numpy import ndarray
from rerun.chunk import RrdReader
from simplecv.catalog_video import catalog_codec, packet_views
from simplecv.catalog_video_codec import CatalogCodecName, wrap_mp4
from simplecv.catalog_video_reader import MP4_FPS
from torch import Tensor

DECODE_SLICE: int = 16
"""Frames per NVDEC call: bounds the RGB and float-luma peak (16 x 1080p: 100 MB + 130 MB) before a transform shrinks it."""


@dataclass(frozen=True, slots=True)
class CameraVideo:
    """One camera's encoded samples from a ``.rrd``, sorted by ``frame_index``."""

    frames: Int64[ndarray, "n"]
    samples: list[UInt8[ndarray, "b"]]
    keyframes: Bool[ndarray, "n"]
    codec: CatalogCodecName


def base_paths(dataset, layer: str = "base") -> dict[str, str]:
    """Segment -> local path of its ``layer`` recording, from the catalog's segment table."""
    table: pa.Table = dataset.segment_table().to_arrow_table()
    out: dict[str, str] = {}
    for segment, names, urls in zip(table["rerun_segment_id"].to_pylist(), table["rerun_layer_names"].to_pylist(), table["rerun_storage_urls"].to_pylist(),
                                    strict=True):
        for name, url in zip(names, urls, strict=True):
            if name == layer and url.startswith("file://"):
                out[segment] = url.removeprefix("file://")
    return out


def read_videos(path: str, cameras: Sequence[str]) -> list[CameraVideo]:
    """Every camera's ``<camera>/pinhole/video`` samples, keyframe flags (logged on separate rows or not at all) and codec."""
    entities: list[str] = [f"{camera}/pinhole/video" for camera in cameras]
    rows: dict[str, dict[str, list]] = {e: {"frames": [], "samples": [], "key_frames": [], "codec": []} for e in entities}
    for chunk in RrdReader(path).stream().filter(content=entities).to_chunks():
        if chunk.entity_path not in rows:
            continue
        batch: pa.RecordBatch = chunk.to_record_batch()
        entry: dict[str, list] = rows[chunk.entity_path]
        names: list[str] = batch.schema.names
        if "VideoStream:codec" in names:
            entry["codec"].append(batch.column("VideoStream:codec"))
        if "frame_index" not in names:
            continue
        frame: Int64[ndarray, "r"] = batch.column("frame_index").to_numpy(zero_copy_only=False).astype(np.int64)
        if "VideoStream:sample" in names:
            column: pa.Array = batch.column("VideoStream:sample")
            valid: Bool[ndarray, "r"] = column.is_valid().to_numpy(zero_copy_only=False)
            views: list[UInt8[ndarray, "b"]] = packet_views(pa.chunked_array([column]))
            entry["frames"].extend(frame[valid].tolist())
            entry["samples"].extend(view for view, ok in zip(views, valid, strict=True) if ok)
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
        codec: CatalogCodecName = catalog_codec(pa.chunked_array(entry["codec"]), f"{path} {entity}") if entry["codec"] else "h264"
        out.append(CameraVideo(frames=frames[order], samples=[entry["samples"][i] for i in order],
                               keyframes=np.asarray([int(f) in keyed for f in frames[order]], dtype=bool), codec=codec))
    return out


def decode_frames(video: CameraVideo, wanted: Int64[ndarray, "m"], device: torch.device,
                  transform: Callable[[UInt8[Tensor, "n 3 h w"]], Tensor]) -> tuple[Int64[ndarray, "k"], Tensor]:
    """The ``wanted`` frame indices this camera holds (from its first keyframe on) and their ``transform``ed decoded images."""
    from torchcodec.decoders import VideoDecoder

    if not len(video.frames) or not video.keyframes.any():
        return np.zeros(0, dtype=np.int64), torch.empty(0, device=device)
    lead: int = int(np.flatnonzero(video.keyframes)[0])
    positions: Int64[ndarray, "m"] = np.searchsorted(video.frames, wanted)
    held: Bool[ndarray, "m"] = (positions < len(video.frames)) & (positions >= lead)
    held[held] &= video.frames[positions[held]] == wanted[held]
    if not held.any():
        return np.zeros(0, dtype=np.int64), torch.empty(0, device=device)
    if device.type == "cuda":
        from simplecv.video_io import bind_cuda_device

        bind_cuda_device(str(device))
    decoder = VideoDecoder(wrap_mp4(video.samples[lead:], video.keyframes[lead:].tolist(), MP4_FPS, codec=video.codec), device=str(device), seek_mode="exact",
                           num_ffmpeg_threads=0)
    local: list[int] = (positions[held] - lead).tolist()
    parts: list[Tensor] = [transform(decoder.get_frames_at(local[s : s + DECODE_SLICE]).data) for s in range(0, len(local), DECODE_SLICE)]
    return wanted[held], torch.cat(parts)


def prefetched[T, R](items: Sequence[T], work: Callable[[T], R], threads: int, ahead: int) -> Iterator[R]:
    """``work(item)`` for every item in order, run on ``threads`` threads with at most ``ahead`` results waiting."""
    with ThreadPoolExecutor(threads) as pool:
        pending: deque[Future[R]] = deque()
        iterator: Iterator[T] = iter(items)
        for item in itertools.islice(iterator, ahead):
            pending.append(pool.submit(work, item))
        while pending:
            result = pending.popleft().result()
            for item in itertools.islice(iterator, 1):
                pending.append(pool.submit(work, item))
            yield result
