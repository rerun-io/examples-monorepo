"""DetNet-F alone to ONNX: both graphs match PyTorch on held-out frames, and the references go out as Parquet, not npz."""
from pathlib import Path

import numpy as np
import onnx
import pytest

pytest.importorskip("onnxruntime", reason="needs onnxruntime")
import torch  # noqa: E402

from handtrack.apis.export_detnet import ExportDetNetConfig, export  # noqa: E402
from handtrack.data.array_table import read_arrays  # noqa: E402
from handtrack.models.detnet import DetNetF  # noqa: E402
from handtrack.train.checkpoint import export_weights  # noqa: E402


@pytest.mark.parametrize("fold_heads", [False, True])
def test_both_graphs_match_pytorch_and_the_references_are_parquet(tmp_path: Path, fold_heads: bool) -> None:
    torch.manual_seed(0)
    export_weights(tmp_path / "detnet.weights.pt", DetNetF())
    rng = np.random.default_rng(0)
    pooled, dataset = rng.integers(0, 256, (6, 120, 160), dtype=np.uint8), np.arange(6, dtype=np.int64)
    golden: Path = tmp_path / "golden"
    golden.mkdir()
    pooled[:2].tofile(golden / "detnet_pooled_u8.bin")  # the crate's fixed golden frames
    report = export(ExportDetNetConfig(weights=tmp_path / "detnet.weights.pt", out_dir=tmp_path / "models", threads=2, golden_version="v", golden_dir=golden,
                                       fold_heads=fold_heads, gpu_reference=fold_heads),
                    pooled, dataset)
    fp16 = tmp_path / "models" / "detnet_pooled_b1_fp16.onnx"
    assert fp16.exists() == fold_heads
    if fp16.exists():
        graph = onnx.load(fp16).graph
        assert all(v.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16 for v in [*graph.input, *graph.output])
        assert all(v.data_type != onnx.TensorProto.FLOAT for v in graph.initializer)
    assert {record.file for record in report.graphs} == {"detnet_pooled_b1.onnx", "detnet_full.onnx"}
    for record in report.graphs:
        assert record.checked_samples == 6
        assert all(check.max_abs_diff < 1e-4 for check in record.checks)
    references = read_arrays(tmp_path / "models" / "detnet_heldout.parquet")
    assert set(references) == {"pooled_u8", "dataset", "center", "radius", "presence_logit"}
    assert references["center"].shape == (6, 2, 2) and references["presence_logit"].shape == (6, 2)
    assert not list((tmp_path / "models").glob("*.np*"))
    golden_out = np.fromfile(golden / "detnet" / "v" / "detnet_out_f32.bin", dtype="<f4").reshape(2, 8)
    np.testing.assert_array_equal(golden_out[:, :4], references["center"][:2].reshape(2, 4))
    np.testing.assert_array_equal(golden_out[:, 6:], references["presence_logit"][:2])
