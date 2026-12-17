"""Check serial and pipelined runner --depth-out K1DEP001 streams for the Makefile replay test.

Usage (with the k1-stereo-dev python): test_depth_check.py SERIAL PIPELINED FRAMES
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

from k1_stereo.depth_stream import FLOAT32_METRES, K1DepFrame, k1dep_to_rrd, read_depth_rrd, read_k1dep


def check_pipeline(serial: Path, pipelined: Path, count: int) -> None:
    """Both runs wrote identical float32 streams of ``count`` changing maps that survive the .rrd round trip."""
    assert serial.read_bytes() == pipelined.read_bytes(), "serial and pipelined depth streams differ"
    with serial.open("rb") as f:
        header, stream = read_k1dep(f)
        assert header.flags == FLOAT32_METRES, header
        maps: list[K1DepFrame] = list(stream)
    assert [m.index for m in maps] == list(range(count)), [m.index for m in maps]
    assert not np.array_equal(maps[0].depth, maps[-1].depth), "first and last depth maps are identical"
    with tempfile.TemporaryDirectory() as tmp, serial.open("rb") as f:
        out: Path = Path(tmp) / "depth.rrd"
        assert k1dep_to_rrd(f, out) == count
        back: dict[int, np.ndarray] = read_depth_rrd(out)
    assert all(np.array_equal(back[m.index], m.depth) for m in maps), "DepthImage round trip changed a map"
    print(f"PASS serial/pipeline bit-identical {count} depth maps, unchanged as DepthImage in an .rrd")


if __name__ == "__main__":
    check_pipeline(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
