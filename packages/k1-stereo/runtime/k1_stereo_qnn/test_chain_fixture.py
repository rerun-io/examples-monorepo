"""Generate the synthetic 6-frame .rrd and 256x192 prompt fixture for ``make test-chain``."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from jaxtyping import Float32, UInt8

from k1_stereo.calib import RectifiedStereoCalib
from k1_stereo.rrd_stream import StereoLumaPair, write_stereo_luma_rrd


def generate_fixture(out_dir: Path) -> None:
    """Write ``scene.rrd`` (via official Rerun SDK) and ``prompt.f32`` into ``out_dir``."""
    width: int = 544
    height: int = 448
    calib: RectifiedStereoCalib = RectifiedStereoCalib(width, height, 200.0, 200.0, 272.0, 224.0, 0.07)
    left: UInt8[np.ndarray, "448 544"] = np.full((height, width), 85, dtype=np.uint8)
    pairs: list[StereoLumaPair] = []
    for i in range(6):
        right: UInt8[np.ndarray, "448 544"] = np.empty((height, width), dtype=np.uint8)
        right[: height // 2, :] = 85 - (1 + i)
        right[height // 2 :, :] = 85 - (4 + i)
        pairs.append(StereoLumaPair(timestamp_ns=(i + 1) * 33_333_333, left=left, right=right))
    write_stereo_luma_rrd(out_dir / "scene.rrd", calib, pairs)

    prompt: Float32[np.ndarray, "192 256"] = np.empty((192, 256), dtype=np.float32)
    prompt[:96, :] = 1.0
    prompt[96:, :] = 4.0
    (out_dir / "prompt.f32").write_bytes(prompt.tobytes())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_chain_fixture.py OUT_DIR")
    generate_fixture(Path(sys.argv[1]))
