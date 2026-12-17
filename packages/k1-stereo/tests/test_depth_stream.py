import io
from pathlib import Path

import numpy as np
import pytest

from k1_stereo.depth_stream import FLOAT32_METRES, K1DepHeader, k1dep_to_rrd, pack_k1dep_frame, read_depth_rrd, read_k1dep


@pytest.mark.parametrize("flags", [0, FLOAT32_METRES])
def test_k1dep_stream_round_trips_through_rrd(tmp_path: Path, flags: int) -> None:
    """Codes (meter 125) and float32 metres both come back as metres keyed by frame index."""
    header: K1DepHeader = K1DepHeader(3, 2, 207.5, 207.5, 1.0, 0.5, 0.0625, 1.0 if flags else 125.0, flags)
    metres: list[np.ndarray] = [np.array([[0.0, 0.5, 1.0], [2.0, 4.0, 8.0]], np.float32) * (i + 1) / 2 for i in range(3)]
    sent: list[np.ndarray] = [m if flags else np.round(m * 125).astype(np.uint16) for m in metres]
    stream: bytes = header.pack() + b"".join(pack_k1dep_frame(header, 10 * i + 5, i, d) for i, d in enumerate(sent))

    parsed_header, frames = read_k1dep(io.BytesIO(stream))
    parsed = list(frames)
    assert parsed_header == header and [f.index for f in parsed] == [0, 1, 2] and [f.t_ns for f in parsed] == [5, 15, 25]

    out: Path = tmp_path / "depth.rrd"
    assert k1dep_to_rrd(io.BytesIO(stream), out) == 3
    back: dict[int, np.ndarray] = read_depth_rrd(out)
    assert sorted(back) == [0, 1, 2]
    for i, m in enumerate(metres):
        np.testing.assert_allclose(back[i], m, atol=0 if flags else 0.5 / 125)


def test_k1dep_rejects_bad_streams() -> None:
    header: K1DepHeader = K1DepHeader(2, 2, 1.0, 1.0, 0.5, 0.5, 0.07, 125.0)
    with pytest.raises(ValueError, match="Not a K1DEP001"):
        read_k1dep(io.BytesIO(b"X" * 48))
    frame: bytes = pack_k1dep_frame(header, 1, 0, np.zeros((2, 2), np.uint16))
    _, frames = read_k1dep(io.BytesIO(header.pack() + frame[:-1]))
    with pytest.raises(ValueError, match="Truncated"):
        list(frames)
    with pytest.raises(ValueError, match="Unsupported K1DEP001 flags"):
        K1DepHeader(2, 2, 1.0, 1.0, 0.5, 0.5, 0.07, 125.0, flags=2)
