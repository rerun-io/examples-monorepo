import io
from pathlib import Path

import numpy as np
import pytest
from serde.json import from_json

from k1_stereo.apis.eval_depth import EvalDepthConfig, main
from k1_stereo.depth_stream import FLOAT32_METRES, K1DepHeader, k1dep_to_rrd, pack_k1dep_frame
from k1_stereo.metrics import DumpEvalReport


def _depth_rrd(path: Path, frames: dict[int, np.ndarray]) -> Path:
    """Write float32-metre frames through the K1DEP001 -> .rrd path the runner output takes."""
    height, width = next(iter(frames.values())).shape
    header: K1DepHeader = K1DepHeader(width, height, 1.0, 1.0, 0.5, 0.5, 0.07, 1.0, FLOAT32_METRES)
    stream: bytes = header.pack() + b"".join(pack_k1dep_frame(header, 1000 + i, i, d) for i, d in frames.items())
    k1dep_to_rrd(io.BytesIO(stream), path)
    return path


def test_depth_recording_evaluation(tmp_path: Path) -> None:
    cache: Path = tmp_path / "vio.json"
    cache.write_text('{"0":[[1.0],[1.0],[1.0]],"1":[[1.0,1.0],[1.0,1.0],[3.0,3.0]]}')
    depth: Path = _depth_rrd(tmp_path / "depth.rrd", {0: np.full((2, 2), 1.0, np.float32), 1: np.full((2, 2), 2.0, np.float32)})
    reference: Path = _depth_rrd(tmp_path / "reference.rrd", {0: np.ones((3, 3), np.float32), 1: np.ones((3, 3), np.float32)})
    output: Path = tmp_path / "results" / "scores.json"
    report: DumpEvalReport = main(
        EvalDepthConfig(
            depth_rrd=depth,
            label="unit",
            reference_rrd=reference,
            reference_width=3,
            reference_height=3,
            vio_cache=cache,
            json_out=output,
        )
    )
    assert from_json(DumpEvalReport, output.read_text()) == report
    assert (report.width, report.height, report.n_frames) == (2, 2, 2)
    assert report.vs_reference is not None and report.vs_reference.abs_rel == 0.5
    assert report.vs_reference.n_valid == 18
    assert report.vs_vio is not None and report.vs_vio.n_points == 3
    assert report.vs_vio.median_err_cm == 100.0


def test_invalid_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reference recording or VIO cache"):
        EvalDepthConfig(tmp_path / "d.rrd", "bad")
    depth: Path = _depth_rrd(tmp_path / "depth.rrd", {0: np.ones((2, 2), np.float32)})
    reference: Path = _depth_rrd(tmp_path / "reference.rrd", {0: np.ones((2, 2), np.float32)})
    with pytest.raises(ValueError, match="expected the reference grid"):
        main(EvalDepthConfig(depth, "bad", reference_rrd=reference, reference_width=3, reference_height=3))
    with pytest.raises(ValueError, match="no depth frames"):
        main(EvalDepthConfig(depth, "bad", depth_entity="/missing", reference_rrd=reference))
