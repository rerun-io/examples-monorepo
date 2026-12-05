"""EgoHand RT-DETR as a trainable transformers model: postprocess, frozen BatchNorm statistics, and (integration) the
equivalence with the stock ONNX on real GSI and Gen-HumanEgo frames, the export round trip and the COCO fallback."""

from pathlib import Path

import numpy as np
import pytest
import torch
from jaxtyping import Float32, Int64
from numpy import ndarray
from torch import Tensor, nn

pytest.importorskip("transformers", reason="the EgoHand RT-DETR needs transformers (handtrack-dev)")
pytest.importorskip("onnxruntime", reason="the stock comparison needs onnxruntime (handtrack-dev)")

from handtrack.models.egohand_rtdetr import FrozenStatisticsBatchNorm2d, freeze_batch_norm_statistics, postprocess  # noqa: E402

EXAMPLES: Path = Path(__file__).resolve().parents[2] / "posekit" / "assets" / "examples"
CLIPS: tuple[str, ...] = ("gsi_sewing_left_front.mp4", "gsi_workbench_left_front.mp4", "genhumanego_kettle.mp4", "genhumanego_garlic.mp4")


def test_postprocess_ranks_queries_times_classes_and_scales_boxes() -> None:
    logits: Float32[Tensor, "1 2 3"] = torch.tensor([[[-9.0, 2.0, -1.0], [-9.0, -3.0, 4.0]]])
    pred_boxes: Float32[Tensor, "1 2 4"] = torch.tensor([[[0.5, 0.5, 0.2, 0.4], [0.25, 0.75, 0.1, 0.1]]])
    sizes: Int64[Tensor, "1 2"] = torch.tensor([[200, 100]])
    labels, boxes, scores = postprocess(logits, pred_boxes, sizes)
    # top 2 of the 6 (query, class) pairs: query 1 class 2 (logit 4), then query 0 class 1 (logit 2)
    assert labels.tolist() == [[2, 1]]
    torch.testing.assert_close(scores, torch.sigmoid(torch.tensor([[4.0, 2.0]])))
    torch.testing.assert_close(boxes, torch.tensor([[[40.0, 70.0, 60.0, 80.0], [80.0, 30.0, 120.0, 70.0]]]))


def test_frozen_batch_norm_statistics_ignore_the_batch_but_train_the_affine() -> None:
    model: nn.Sequential = nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4))
    freeze_batch_norm_statistics(model)
    norm: nn.Module = model[1]
    assert isinstance(norm, FrozenStatisticsBatchNorm2d)
    model.train()
    x: Float32[Tensor, "8 3 5 5"] = torch.randn(8, 3, 5, 5) * 3 + 2
    out: Float32[Tensor, "8 4 5 5"] = model(x)
    # running stats (0, 1) untouched, so the norm is the identity at init: output == conv output
    torch.testing.assert_close(out, model[0](x) / torch.sqrt(torch.tensor(1.0 + norm.eps)))
    assert norm.running_mean is not None and torch.equal(norm.running_mean, torch.zeros(4))
    out.sum().backward()
    assert norm.weight.grad is not None and norm.bias.grad is not None


def _real_frames() -> tuple[Float32[ndarray, "32 3 640 640"], Int64[ndarray, "32 2"]]:
    """8 frames from each of four posekit example clips (2 GSI, 2 Gen-HumanEgo), resized like posekit's EgoHandDetector."""
    from PIL import Image
    from torchcodec.decoders import VideoDecoder

    frames: list[ndarray] = []
    sizes: list[tuple[int, int]] = []
    for clip in CLIPS:
        if not (EXAMPLES / clip).exists():
            pytest.skip(f"posekit example clip {clip} is missing")
        decoder = VideoDecoder(str(EXAMPLES / clip))
        for index in np.linspace(0, len(decoder) - 1, 8).astype(int).tolist():
            frame: ndarray = decoder[index].permute(1, 2, 0).numpy()
            sizes.append((frame.shape[1], frame.shape[0]))
            frames.append(np.asarray(Image.fromarray(frame).resize((640, 640), Image.Resampling.BILINEAR)))
    return np.stack(frames).transpose(0, 3, 1, 2).astype(np.float32) / 255.0, np.array(sizes, dtype=np.int64)


def _run_onnx(path: Path, images: Float32[ndarray, "b 3 640 640"], sizes: Int64[ndarray, "b 2"]) -> dict[str, ndarray]:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    values: list = session.run(None, {"images": images, "orig_target_sizes": sizes})
    return {output.name: np.asarray(value) for output, value in zip(session.get_outputs(), values, strict=True)}


def _assert_same_detections(ours: dict[str, ndarray], stock: dict[str, ndarray], score_tol: float, box_tol_px: float) -> None:
    """Same ranked labels for every detection the stock graph scores above 0.05 (and at least the top 5), within tolerance."""
    assert np.abs(ours["scores"] - stock["scores"]).max() < score_tol
    for frame in range(len(stock["scores"])):
        k: int = max(5, int((stock["scores"][frame] > 0.05).sum()))
        np.testing.assert_array_equal(ours["labels"][frame, :k], stock["labels"][frame, :k])
        assert np.abs(ours["boxes"][frame, :k] - stock["boxes"][frame, :k]).max() < box_tol_px


@pytest.mark.integration
def test_torch_model_matches_the_stock_onnx_on_real_frames() -> None:
    from handtrack.models.egohand_rtdetr import build_egohand_rtdetr, stock_detector_onnx

    images, sizes = _real_frames()
    stock: dict[str, ndarray] = _run_onnx(stock_detector_onnx(), images, sizes)
    model = build_egohand_rtdetr()
    with torch.no_grad():
        output = model(pixel_values=torch.from_numpy(images))
        labels, boxes, scores = postprocess(output.logits, output.pred_boxes, torch.from_numpy(sizes))
    ours: dict[str, ndarray] = {"labels": labels.numpy(), "boxes": boxes.numpy(), "scores": scores.numpy()}
    assert (stock["scores"] > 0.5).sum() > 30, "the frames should hold real hands"
    _assert_same_detections(ours, stock, score_tol=1e-4, box_tol_px=0.01)


@pytest.mark.integration
def test_export_round_trip_keeps_the_stock_io_and_outputs(tmp_path: Path) -> None:
    import onnx

    from handtrack.models.egohand_rtdetr import (
        EGOHAND_INPUT_NAMES,
        EGOHAND_OUTPUT_NAMES,
        build_egohand_rtdetr,
        export_egohand_onnx,
        stock_detector_onnx,
    )

    path: Path = export_egohand_onnx(build_egohand_rtdetr(), tmp_path / "hand_detector.onnx")
    graph = onnx.load(str(path)).graph
    assert tuple(i.name for i in graph.input) == EGOHAND_INPUT_NAMES
    assert tuple(o.name for o in graph.output) == EGOHAND_OUTPUT_NAMES
    assert [o.type.tensor_type.elem_type for o in graph.output] == [onnx.TensorProto.INT64, onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT]
    images, sizes = _real_frames()
    _assert_same_detections(_run_onnx(path, images, sizes), _run_onnx(stock_detector_onnx(), images, sizes), score_tol=1e-4, box_tol_px=0.01)


@pytest.mark.integration
def test_coco_fallback_builds_a_three_class_model_with_a_training_loss() -> None:
    from handtrack.models.egohand_rtdetr import build_egohand_rtdetr

    model = build_egohand_rtdetr(init="coco").train()
    labels: list[dict[str, Tensor]] = [
        {"class_labels": torch.tensor([1, 2]), "boxes": torch.tensor([[0.3, 0.6, 0.2, 0.3], [0.7, 0.6, 0.2, 0.3]])},
        {"class_labels": torch.tensor([2]), "boxes": torch.tensor([[0.5, 0.5, 0.1, 0.1]])},
    ]
    output = model(pixel_values=torch.rand(2, 3, 640, 640), labels=labels)
    assert output.logits.shape[2] == 3  # training logits also carry the denoising queries (300 + 2 x 100 here)
    assert torch.isfinite(output.loss)
    output.loss.backward()


@pytest.mark.integration
def test_detection_loss_drops_denoising_queries_from_the_main_loss() -> None:
    from handtrack.models.egohand_rtdetr import build_egohand_rtdetr, detection_loss

    torch.manual_seed(0)
    model = build_egohand_rtdetr(init="coco")
    labels: list[dict[str, Tensor]] = [{"class_labels": torch.tensor([1, 2]), "boxes": torch.tensor([[0.3, 0.6, 0.2, 0.3], [0.7, 0.6, 0.2, 0.3]])}]
    images: Float32[Tensor, "1 3 640 640"] = torch.rand(1, 3, 640, 640)
    with torch.no_grad():  # eval: no denoising queries, so it is transformers' own loss
        ours, _ = detection_loss(model, images, labels)
        theirs = model(pixel_values=images, labels=labels).loss
    torch.testing.assert_close(ours, theirs)
    model.train()
    loss, terms = detection_loss(model, images, labels)
    assert {"loss_vfl", "loss_bbox", "loss_giou", "loss_vfl_dn_0", "loss_vfl_aux_0"} <= set(terms)
    loss.backward()
