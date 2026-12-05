"""Export of a fine-tuned EgoHand RT-DETR checkpoint, tested on a checkpoint made from the stock weights: the exported graph must
reproduce the stock ONNX, and the sidecar and provenance record must describe it."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from numpy import ndarray

pytest.importorskip("transformers", reason="the EgoHand RT-DETR needs transformers (handtrack-dev)")
pytest.importorskip("onnxruntime", reason="the export check needs onnxruntime (handtrack-dev)")


@pytest.mark.integration
def test_a_stock_checkpoint_exports_to_the_stock_detector(tmp_path: Path) -> None:
    import onnxruntime as ort
    from serde.json import from_json

    from handtrack.apis.export_egohand_rtdetr import Config, EgoHandDetectorExport, check_frames, main
    from handtrack.models.egohand_rtdetr import build_egohand_rtdetr, stock_detector_onnx

    config: Config = Config(checkpoint=tmp_path / "best_ema", output=tmp_path / "weights" / "hand_detector-ft.onnx", frames_per_clip=2)
    missing: list[Path] = [clip for clip in config.clips if not clip.exists()]
    if missing:
        pytest.skip(f"posekit example clips are missing: {missing}")
    build_egohand_rtdetr().save_pretrained(config.checkpoint)
    (config.checkpoint / "best.json").write_text('{"step": 7, "metrics": {"ap50": 0.5, "fp_per_image": null}}')

    report: EgoHandDetectorExport = main(config)

    digest: str = hashlib.sha256(config.output.read_bytes()).hexdigest()
    assert Path(f"{config.output}.sha256").read_text().strip() == digest
    assert from_json(EgoHandDetectorExport, config.output.with_suffix(".json").read_text()) == report
    assert (report.onnx_sha256, report.source_step, report.val_metrics) == (digest, 7, {"ap50": 0.5, "fp_per_image": None})
    assert report.min_visible_keypoints == 5 and report.frames_checked == 8
    assert report.max_score_diff < 1e-4 and report.max_box_diff_px < 0.01

    frames: tuple[ndarray, ndarray] = check_frames(config.clips, 2)
    feeds: dict[str, ndarray] = {"images": frames[0], "orig_target_sizes": frames[1]}
    ours: list[ndarray] = ort.InferenceSession(str(config.output), providers=["CPUExecutionProvider"]).run(["labels", "boxes", "scores"], feeds)
    stock: list[ndarray] = ort.InferenceSession(str(stock_detector_onnx()), providers=["CPUExecutionProvider"]).run(["labels", "boxes", "scores"], feeds)
    assert (stock[2] > 0.5).sum() > 5, "the frames should hold real hands"
    assert np.abs(ours[2] - stock[2]).max() < 1e-4
    confident: ndarray = stock[2] > 0.05
    np.testing.assert_array_equal(ours[0][confident], stock[0][confident])
    assert np.abs(ours[1][confident] - stock[1][confident]).max() < 0.01
