"""Export of a fine-tuned EgoHand RT-DETR checkpoint, tested on a checkpoint made from the stock weights: the exported graph has the
stock I/O and matches torch (which matches the stock ONNX), and the provenance record describes it."""

import hashlib
from pathlib import Path

import pytest

pytest.importorskip("transformers", reason="the EgoHand RT-DETR needs transformers (handtrack-dev)")
pytest.importorskip("onnxruntime", reason="the export check needs onnxruntime (handtrack-dev)")


@pytest.mark.integration
def test_a_stock_checkpoint_exports_to_the_stock_detector(tmp_path: Path) -> None:
    import onnx
    from serde.json import from_json

    from handtrack.apis.export_egohand_rtdetr import Config, EgoHandDetectorExport, main
    from handtrack.models.egohand_rtdetr import EGOHAND_INPUT_NAMES, EGOHAND_OUTPUT_NAMES, build_egohand_rtdetr

    config: Config = Config(checkpoint=tmp_path / "best_ema", output=tmp_path / "weights" / "hand_detector-ft.onnx", frames_per_clip=2)
    missing: list[Path] = [clip for clip in config.clips if not clip.exists()]
    if missing:
        pytest.skip(f"posekit example clips are missing: {missing}")
    build_egohand_rtdetr().save_pretrained(config.checkpoint)
    (config.checkpoint / "best.json").write_text('{"step": 7, "metrics": {"ap50": 0.5, "fp_per_image": null}}')

    report: EgoHandDetectorExport = main(config)

    assert from_json(EgoHandDetectorExport, config.output.with_suffix(".json").read_text()) == report
    assert (report.onnx_sha256, report.source_step, report.val_metrics) == (hashlib.sha256(config.output.read_bytes()).hexdigest(), 7, {"ap50": 0.5, "fp_per_image": None})
    assert report.frames_checked == 8 and report.max_score_diff < 1e-4 and report.max_box_diff_px < 0.01  # torch == stock ONNX: test_egohand_rtdetr
    graph = onnx.load(str(config.output)).graph
    assert tuple(i.name for i in graph.input) == EGOHAND_INPUT_NAMES and tuple(o.name for o in graph.output) == EGOHAND_OUTPUT_NAMES
    assert [o.type.tensor_type.elem_type for o in graph.output] == [onnx.TensorProto.INT64, onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT]


@pytest.mark.integration
def test_a_refused_export_leaves_the_previous_one_untouched(tmp_path: Path) -> None:
    """A checkpoint whose outputs are NaN must be refused (NaN slips past a > tolerance check) without touching the published file."""
    import torch

    from handtrack.apis.export_egohand_rtdetr import Config, main
    from handtrack.models.egohand_rtdetr import build_egohand_rtdetr

    config: Config = Config(checkpoint=tmp_path / "best_ema", output=tmp_path / "weights" / "hand_detector-ft.onnx", frames_per_clip=1)
    if missing := [clip for clip in config.clips if not clip.exists()]:
        pytest.skip(f"posekit example clips are missing: {missing}")
    model = build_egohand_rtdetr()
    with torch.no_grad():
        model.model.decoder.class_embed[2].bias.fill_(float("nan"))
    model.save_pretrained(config.checkpoint)
    config.output.parent.mkdir(parents=True)
    config.output.write_bytes(b"previous export")

    with pytest.raises(ValueError, match="non-finite"):
        main(config)
    assert config.output.read_bytes() == b"previous export"
    assert sorted(p.name for p in config.output.parent.iterdir()) == ["hand_detector-ft.onnx"]  # no staging left behind
