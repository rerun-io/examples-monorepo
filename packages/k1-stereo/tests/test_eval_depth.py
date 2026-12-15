from pathlib import Path

import numpy as np
import pytest
from serde.json import from_json

from k1_stereo.apis.eval_depth import EvalDepthConfig, main
from k1_stereo.metrics import DumpEvalReport


def test_dump_evaluation(tmp_path: Path) -> None:
    (tmp_path / "header.json").write_text('{"width":2,"height":2}')
    cache: Path = tmp_path / "vio.json"
    cache.write_text('{"0":[[1.0],[1.0],[1.0]],"50":[[1.0,1.0],[1.0,1.0],[3.0,3.0]]}')
    for frame, depth in ((0, 1.0), (50, 2.0)):
        np.full((2, 2), depth, np.float32).tofile(tmp_path / f"depth_f{frame:04d}.f32")
        np.ones((3, 3), np.float32).tofile(tmp_path / f"las2_s_f{frame:04d}.f32")
    output: Path = tmp_path / "results" / "scores.json"
    report: DumpEvalReport = main(
        EvalDepthConfig(
            dump_dir=tmp_path,
            label="unit",
            reference_dir=tmp_path,
            reference_prefix="las2_s",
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


def test_invalid_dump(tmp_path: Path) -> None:
    cfg: EvalDepthConfig = EvalDepthConfig(tmp_path, "bad", reference_dir=tmp_path)
    (tmp_path / "header.json").write_text("{")
    with pytest.raises(ValueError, match="header.json"):
        main(cfg)
    (tmp_path / "header.json").write_text('{"width":2,"height":2}')
    (tmp_path / "depth_f0000.f32").write_bytes(bytes(17))
    with pytest.raises(ValueError, match="depth_f0000"):
        main(cfg)
