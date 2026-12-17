"""Write a K1DEP001 depth stream (``k1_stereo_qnn replay --depth-out``) to an ``.rrd`` as ``DepthImage`` frames."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from k1_stereo.depth_stream import k1dep_to_rrd


@dataclass(frozen=True, slots=True)
class DepthToRrdConfig:
    """CLI configuration for converting a K1DEP001 stream to a Rerun recording."""

    out: Path
    """Output ``.rrd`` path."""
    stream: Path | None = None
    """K1DEP001 stream file (a path, FIFO or /dev/fd/N); None reads stdin."""


def main(config: DepthToRrdConfig) -> int:
    """Convert the stream and print the number of depth frames written."""
    if config.stream is None:
        count: int = k1dep_to_rrd(sys.stdin.buffer, config.out)
    else:
        with config.stream.open("rb") as f:
            count = k1dep_to_rrd(f, config.out)
    print(f"{config.out}: {count} depth frames")
    return count
