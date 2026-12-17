"""Stream an ``exoego:v2`` ``.rrd`` recording as X5 stereo luma packets for ``k1_stereo_qnn replay --x5 -``."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from k1_stereo.rrd_stream import write_x5_stream


@dataclass(frozen=True, slots=True)
class RrdReplayConfig:
    """CLI configuration for streaming stereo luma pairs from an ``.rrd`` to stdout."""

    rrd: Path
    """Path to an ``exoego:v2`` ``.rrd`` recording containing rectified stereo luma frames."""
    max_pairs: int | None = None
    """Optional cap on the number of stereo pairs emitted (None streams the full recording)."""


def main(config: RrdReplayConfig) -> int:
    """Write calibration and stereo luma pairs from ``config.rrd`` to stdout in X5 framing."""
    written: int = write_x5_stream(config.rrd, sys.stdout.buffer, max_pairs=config.max_pairs)
    try:
        sys.stdout.buffer.flush()
    except BrokenPipeError:
        # Redirect stdout to devnull so Python's interpreter shutdown flush does not emit BrokenPipeError.
        devnull_fd: int = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_fd, sys.stdout.fileno())
        os.close(devnull_fd)
    return written
