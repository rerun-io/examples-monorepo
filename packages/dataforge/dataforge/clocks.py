"""Source clocks: nominal frame times and nearest-frame association for secondary timelines."""

from dataclasses import dataclass

import numpy as np
import rerun as rr
from jaxtyping import Float64, Int64
from numpy import ndarray

from dataforge.logging_toolkit import frame_index_column, time_column


def frame_times(frames: Int64[ndarray, "n"], fps: int) -> Int64[ndarray, "n"]:
    """Nearest nanosecond of each frame index on a nominal-rate clock."""
    return np.rint(frames / fps * 1e9).astype(np.int64)


def nearest_framesets(
    primary: Int64[ndarray, "f"] | Float64[ndarray, "f"], times_ns: Int64[ndarray, "n"] | Float64[ndarray, "n"]
) -> Int64[ndarray, "n"]:
    """Associate labels with primary frames for the secondary timeline; ties go left, boundaries clip.

    Both clocks share one unit: integer nanoseconds, or float seconds for irregular sample times.
    """
    right: Int64[ndarray, "n"] = np.clip(np.searchsorted(primary, times_ns), 0, len(primary) - 1)
    left: Int64[ndarray, "n"] = np.maximum(right - 1, 0)
    return np.where(np.abs(times_ns - primary[left]) <= np.abs(times_ns - primary[right]), left, right).astype(np.int64)


@dataclass(frozen=True, slots=True)
class Clock:
    """The frames a conversion writes and their times (Harmony4D's ``Clock`` is the twin to merge)."""

    frames: Int64[ndarray, "t"]
    """Release frame indices."""
    times_ns: Int64[ndarray, "t"]
    """``frames`` / fps, nanoseconds."""

    @classmethod
    def of(cls, count: int, fps: int, frame_limit: int | None) -> "Clock":
        """Frames 0 to ``count`` (at most ``frame_limit`` of them) at a nominal rate."""
        frames: Int64[ndarray, "t"] = np.arange(min(count, frame_limit or count), dtype=np.int64)
        return cls(frames, frame_times(frames, fps))

    @property
    def rows(self) -> Int64[ndarray, "t"]:
        """Row of each frame in the labels' arrays (MPI: the frame itself; MammaSyn: its place among the source frames)."""
        return np.arange(len(self.frames), dtype=np.int64)

    @property
    def indexes(self) -> list[rr.TimeColumn]:
        """Both recording clocks at every frame."""
        return [time_column(self.times_ns), frame_index_column(self.frames)]
