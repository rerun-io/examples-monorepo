"""Export of a fine-tuned EgoHand RT-DETR checkpoint: it follows the checkpoint, keeps the stock I/O, and a refused export changes nothing."""

from pathlib import Path

import pytest

pytest.importorskip("transformers", reason="the EgoHand RT-DETR needs transformers (handtrack-dev)")
pytest.importorskip("onnxruntime", reason="the export check needs onnxruntime (handtrack-dev)")


@pytest.mark.integration
def test_the_export_follows_the_checkpoint_and_keeps_the_stock_io(tmp_path: Path) -> None:
    """A checkpoint with one changed head bias exports to a graph that matches that torch model (not the stock one), with the stock
    I/O and its provenance inside."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from serde.json import from_json

    from handtrack.apis.export_egohand_rtdetr import Config, EgoHandDetectorExport, check_frames, main
    from handtrack.models.egohand_rtdetr import EGOHAND_INPUT_NAMES, EGOHAND_OUTPUT_NAMES, build_egohand_rtdetr, stock_detector_onnx

    config: Config = Config(checkpoint=tmp_path / "run-7" / "best_ema", output=tmp_path / "weights" / "hand_detector-ft.onnx", frames_per_clip=2)
    if missing := [clip for clip in config.clips if not clip.exists()]:
        pytest.skip(f"posekit example clips are missing: {missing}")
    model = build_egohand_rtdetr()
    with torch.no_grad():
        model.model.decoder.class_embed[2].bias[1] += 2.0  # every left-hand logit up by 2
    model.save_pretrained(config.checkpoint)
    (config.checkpoint / "best.json").write_text('{"step": 7, "metrics": {"ap50": 0.5, "fp_per_image": null}}')

    report: EgoHandDetectorExport = main(config)

    exported = onnx.load(str(config.output))
    assert from_json(EgoHandDetectorExport, {p.key: p.value for p in exported.metadata_props}["egohand_export"]) == report
    assert (report.source_run, report.source_step, report.val_metrics, report.frames_checked) == ("run-7", 7, {"ap50": 0.5, "fp_per_image": None}, 8)
    assert report.max_score_diff < 1e-4 and report.max_box_diff_px < 0.01  # the export matches the changed torch model
    graph = exported.graph
    assert tuple(i.name for i in graph.input) == EGOHAND_INPUT_NAMES and tuple(o.name for o in graph.output) == EGOHAND_OUTPUT_NAMES
    assert [o.type.tensor_type.elem_type for o in graph.output] == [onnx.TensorProto.INT64, onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT]
    images, sizes = check_frames(config.clips, 1)
    run = lambda path: ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(["scores"], {"images": images, "orig_target_sizes": sizes})[0]  # noqa: E731
    assert np.abs(run(config.output) - run(stock_detector_onnx())).max() > 0.05  # and differs from the stock graph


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
