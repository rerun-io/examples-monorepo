"""What the table exporters share (``somafit._static_tables``): the joint count, CSR offsets and the warp-chunked reduction
schedules the GPU kernels read."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Int32, Int64
from numpy import ndarray

NUM_JOINTS: int = 25
CHUNK_SIZE: int = 128


def csr_offsets(counts: Int32[ndarray, "s"] | Int64[ndarray, "s"]) -> Int32[ndarray, "s1"]:
    """Build int32 CSR offset array of length ``len(counts) + 1``."""
    return np.concatenate([np.zeros(1, dtype=np.int32), np.cumsum(counts, dtype=np.int32)]).astype(np.int32)


def chunk_segments(
    offsets: Int32[ndarray, "s1"], size: int = CHUNK_SIZE
) -> tuple[Int32[ndarray, "c"], Int32[ndarray, "c"], Int32[ndarray, "c"]]:
    """Split each CSR segment ``[offsets[s], offsets[s+1])`` into chunks of at most ``size`` rows."""
    seg: list[int] = []
    start: list[int] = []
    length: list[int] = []
    for s in range(len(offsets) - 1):
        s0: int = int(offsets[s])
        s1: int = int(offsets[s + 1])
        for begin in range(s0, s1, size):
            seg.append(s)
            start.append(begin)
            length.append(min(size, s1 - begin))
    return (
        np.array(seg, dtype=np.int32),
        np.array(start, dtype=np.int32),
        np.array(length, dtype=np.int32),
    )


@dataclass(frozen=True, slots=True)
class StaticChunkTable:
    """Warp-chunked CSR reduction schedule (segment, start, length)."""

    n: int
    """Number of chunks."""
    seg: Int32[ndarray, "n"]
    """Segment index per chunk."""
    start: Int32[ndarray, "n"]
    """CSR start offset per chunk."""
    length: Int32[ndarray, "n"]
    """Row count per chunk."""


def make_chunks(offsets: Int32[ndarray, "s1"], size: int = CHUNK_SIZE) -> StaticChunkTable:
    seg, start, length = chunk_segments(offsets, size=size)
    return StaticChunkTable(
        n=int(len(seg)),
        seg=np.ascontiguousarray(seg),
        start=np.ascontiguousarray(start),
        length=np.ascontiguousarray(length),
    )
