"""DetNet-F alone to ONNX: every graph matches PyTorch on held-out frames, and the references go out as Parquet, not npz."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnxruntime", reason="needs onnxruntime")
import torch  # noqa: E402

from handtrack.apis.export_detnet import ExportDetNetConfig, export  # noqa: E402
from handtrack.data.array_table import read_arrays  # noqa: E402
from handtrack.models.detnet import DetNetF  # noqa: E402
from handtrack.train.checkpoint import export_weights  # noqa: E402


def test_every_graph_matches_pytorch_and_the_references_are_parquet(tmp_path: Path) -> None:
    torch.manual_seed(0)
    export_weights(tmp_path / "detnet.weights.pt", DetNetF())
    rng = np.random.default_rng(0)
    pooled, dataset = rng.integers(0, 256, (6, 120, 160), dtype=np.uint8), np.arange(6, dtype=np.int64)
    golden: Path = tmp_path / "golden"
    golden.mkdir()
    pooled[:2].tofile(golden / "detnet_pooled_u8.bin")  # the crate's fixed golden frames
    report = export(ExportDetNetConfig(weights=tmp_path / "detnet.weights.pt", out_dir=tmp_path / "models", threads=2, write_golden=True, golden_dir=golden),
                    pooled, dataset)
    assert {record.file for record in report.graphs} == {"detnet_pooled_b1.onnx", "detnet_pooled.onnx", "detnet_full.onnx"}
    for record in report.graphs:
        assert record.checked_samples == 6
        assert all(check.max_abs_diff < 1e-4 for check in record.checks)
    references = read_arrays(tmp_path / "models" / "detnet_heldout.parquet")
    assert set(references) == {"pooled_u8", "dataset", "center", "radius", "presence_logit"}
    assert references["center"].shape == (6, 2, 2) and references["presence_logit"].shape == (6, 2)
    assert not list((tmp_path / "models").glob("*.np*"))
    golden_out = np.fromfile(golden / "detnet_out_f32.bin", dtype="<f4").reshape(2, 8)
    np.testing.assert_array_equal(golden_out[:, :4], references["center"][:2].reshape(2, 4))
    np.testing.assert_array_equal(golden_out[:, 6:], references["presence_logit"][:2])


def test_the_calibration_record_holds_one_range_per_conv_of_the_pooled_graph(tmp_path: Path) -> None:
    import onnx
    from trtkit.calibration_rrd import read_calibration_rrd
    from trtkit.trt_builder import onnx_content_hash

    torch.manual_seed(0)
    export_weights(tmp_path / "detnet.weights.pt", DetNetF())
    rng = np.random.default_rng(1)
    pooled, dataset = rng.integers(0, 256, (4, 120, 160), dtype=np.uint8), np.zeros(4, dtype=np.int64)
    calibration = rng.integers(0, 256, (70, 120, 160), dtype=np.uint8)  # two calibration batches
    export(ExportDetNetConfig(weights=tmp_path / "detnet.weights.pt", out_dir=tmp_path / "models", threads=2), pooled, dataset, calibration=calibration)
    graph = tmp_path / "models" / "detnet_pooled.onnx"
    record = read_calibration_rrd(tmp_path / "models" / "detnet_calibration.rrd", "detnet-f")
    ranges = record.ranges("input_amax")
    assert list(ranges) == [node.name for node in onnx.load(str(graph)).graph.node if node.op_type == "Conv"]
    assert record.properties["source_sha256"] == onnx_content_hash(graph) and record.properties["frames"] == 70
    assert all(value > 0.0 for value in ranges.values())
    assert next(iter(ranges.values())) <= 1.0  # the first Conv reads the image in [0, 1]
