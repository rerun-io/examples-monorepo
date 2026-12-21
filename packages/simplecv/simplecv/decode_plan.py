"""Plan which samples of one stream each packet window decodes, so no sample is decoded twice at any selection of pictures.

numpy only: the catalog reader, the packet decoder and dataforge's Insta360 lens decoder all plan with it.
"""

from dataclasses import dataclass

import numpy as np
from jaxtyping import Int64
from numpy import ndarray


@dataclass(frozen=True, slots=True)
class DecodeRun:
    """Samples ``start .. stop - 1`` of one stream, decoded in order by one decoder, and the pictures wanted among them."""

    start: int
    """First sample: a keyframe."""
    stop: int
    """One past the last wanted picture."""
    wanted: Int64[ndarray, " w"]
    """Wanted pictures (increasing), all in ``start .. stop - 1``."""


def decode_runs(indices: Int64[ndarray, " k"], gop_starts: Int64[ndarray, " g"], *, max_gops: int | None = None) -> list[DecodeRun]:
    """Split the pictures ``indices`` (increasing) of one stream into runs that a decoder reads front to back, so no
    sample is decoded twice and none is decoded past the last picture wanted.

    A run goes on while the next picture's GOP starts at or before the sample after the last one decoded: carrying on
    decodes exactly the samples a fresh decoder from that keyframe would. It ends at a GOP gap, or at a keyframe once it
    holds ``max_gops`` GOPs, which caps the samples held in memory (``max_gops=1``: one decoder per GOP).

    Args:
        indices: The wanted pictures, increasing.
        gop_starts: The keyframes (first sample of each GOP), increasing.
        max_gops: GOPs after which a run ends at the next keyframe; ``None`` for no cap.

    Returns:
        The runs, in order; together their ``wanted`` are ``indices``.

    Raises:
        ValueError: If ``indices`` is not increasing, or no keyframe precedes the first picture.
    """
    if indices.size and (np.any(np.diff(indices) <= 0) or indices[0] < 0):
        raise ValueError("the wanted pictures must be increasing and not negative")
    if indices.size == 0:
        return []
    if gop_starts.size == 0 or gop_starts[0] > indices[0]:
        raise ValueError(f"no keyframe at or before picture {int(indices[0])}")
    gop: Int64[ndarray, " k"] = np.searchsorted(gop_starts, indices, side="right") - 1
    keyframes: Int64[ndarray, " k"] = gop_starts[gop]
    runs: list[DecodeRun] = []
    first: int = 0
    for k in range(1, indices.size):
        # Carry on within a GOP, or into the next one when it starts right after the last sample decoded and the run has room.
        room: bool = max_gops is None or int(gop[k - 1] - gop[first]) + 1 < max_gops
        if gop[k] == gop[k - 1] or (keyframes[k] == indices[k - 1] + 1 and room):
            continue
        runs.append(DecodeRun(start=int(keyframes[first]), stop=int(indices[k - 1]) + 1, wanted=indices[first:k]))
        first = k
    runs.append(DecodeRun(start=int(keyframes[first]), stop=int(indices[-1]) + 1, wanted=indices[first:]))
    return runs


__all__ = ("DecodeRun", "decode_runs")
