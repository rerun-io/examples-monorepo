"""NVDEC decode of a reader's video streams, chunk by chunk, with the next batch decoded on one thread per stream.

Each stream's decoder decodes on its own thread (``packet_decode.StreamFrames`` binds the CUDA device on the thread that
decodes). Two NVDEC threads decode about twice the frames per second of one thread on the RTX 5090.
"""

import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor

import torch
from einops import rearrange
from jaxtyping import UInt8
from torch import Tensor

from simplecv.catalog_video_reader import CatalogVideoReader, ChunkedVideoDecoder


class PrefetchedChunks:
    """Iterate the frames of each batch, one tensor per stream of the reader; the next batch decodes while the caller computes.

    Each stream decodes through its own :class:`ChunkedVideoDecoder` over the shared reader, which fetches only the chunks
    that hold wanted samples, one query per chunk for every stream. ``wait_s`` is the time the caller spent waiting for
    decoded frames.
    """

    def __init__(self, reader: CatalogVideoReader, chunks: list[list[int]], device: str) -> None:
        """Start the decoders and the first batch (decoding starts at construction).

        Args:
            reader: One decode thread per stream.
            chunks: The batches of ascending sample indices, the same for every stream.
            device: ``cuda`` decodes on NVDEC.
        """
        self.chunks: list[list[int]] = chunks
        self.device: str = device
        self.wait_s: float = 0.0
        streams: range = range(len(reader.streams))
        self.threads: list[ThreadPoolExecutor] = [ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"decode-{slot}") for slot in streams]
        self.decoders: list[ChunkedVideoDecoder] = [ChunkedVideoDecoder(reader, slot, torch.device(device)) for slot in streams]
        self.pending: list[Future[Tensor]] = self._submit(chunks[0]) if chunks else []

    def _decode(self, slot: int, chunk: list[int]) -> UInt8[Tensor, "n h w 3"]:
        batch: UInt8[Tensor, "n 3 h w"] = self.decoders[slot].get_frames_at(chunk)
        # NVDEC frames are NHWC in memory (NCHW is a view), so this is a view, not a copy
        frames: UInt8[Tensor, "n h w 3"] = rearrange(batch, "n c h w -> n h w c").contiguous()
        if torch.device(self.device).type == "cuda":
            # This thread's stream only: a device-wide synchronize invalidates a CUDA graph another thread captures meanwhile.
            torch.cuda.current_stream(self.device).synchronize()
        return frames

    def _submit(self, chunk: list[int]) -> list[Future[Tensor]]:
        return [thread.submit(self._decode, slot, chunk) for slot, thread in enumerate(self.threads)]

    def __iter__(self) -> Iterator[list[UInt8[Tensor, "n h w 3"]]]:
        try:
            for position in range(len(self.chunks)):
                tick: float = time.perf_counter()
                batches: list[Tensor] = [future.result() for future in self.pending]
                self.wait_s += time.perf_counter() - tick
                self.pending = self._submit(self.chunks[position + 1]) if position + 1 < len(self.chunks) else []
                yield batches
        finally:
            for thread in self.threads:
                thread.shutdown(cancel_futures=True)


__all__ = ("PrefetchedChunks",)
