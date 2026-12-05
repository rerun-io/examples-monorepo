"""EgoHand RT-DETR as a trainable transformers model: postprocess, frozen BatchNorm statistics, and (integration) the
equivalence with the stock ONNX on real GSI and Gen-HumanEgo frames and the training loss."""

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
    assert norm(torch.randn(2, 4, 3, 3, dtype=torch.bfloat16)).dtype == torch.bfloat16  # autocast hands it BF16
    assert norm.running_mean is not None and torch.equal(norm.running_mean, torch.zeros(4))
    out.sum().backward()
    assert norm.weight.grad is not None and norm.bias.grad is not None


def _real_frames() -> tuple[Float32[ndarray, "32 3 640 640"], Int64[ndarray, "32 2"]]:
    """8 frames from each of four posekit example clips (2 GSI, 2 Gen-HumanEgo), resized like posekit's EgoHandDetector."""
    from handtrack.apis.export_egohand_rtdetr import CHECK_CLIPS, check_frames

    missing: list[Path] = [clip for clip in CHECK_CLIPS if not clip.exists()]
    if missing:
        pytest.skip(f"posekit example clips are missing: {missing}")
    return check_frames(CHECK_CLIPS, 8)


def _run_onnx(path: Path, images: Float32[ndarray, "b 3 640 640"], sizes: Int64[ndarray, "b 2"]) -> dict[str, ndarray]:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    values = session.run(None, {"images": images, "orig_target_sizes": sizes})
    return {output.name: np.asarray(value) for output, value in zip(session.get_outputs(), values, strict=True)}


def _assert_same_detections(ours: dict[str, ndarray], stock: dict[str, ndarray], score_tol: float, box_tol_px: float) -> None:
    """Same ranked labels for every detection the stock graph scores above 0.05 (and at least the top 5), within tolerance."""
    assert np.abs(ours["scores"] - stock["scores"]).max() < score_tol
    for frame in range(len(stock["scores"])):
        k: int = max(5, int((stock["scores"][frame] > 0.05).sum()))
        np.testing.assert_array_equal(ours["labels"][frame, :k], stock["labels"][frame, :k])
        assert np.abs(ours["boxes"][frame, :k] - stock["boxes"][frame, :k]).max() < box_tol_px


@pytest.mark.golden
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


def test_the_main_loss_sees_only_the_matching_queries_in_training(monkeypatch: pytest.MonkeyPatch) -> None:
    """transformers 5.17 passes the main loss its logits with the denoising queries in front; detection_loss must hand it only the last
    num_queries (and keep the denoising rows for the denoising terms). Fails if the slice is removed."""
    from transformers import RTDetrResNetConfig, RTDetrV2Config, RTDetrV2ForObjectDetection

    from handtrack.models.egohand_rtdetr import detection_loss

    torch.manual_seed(0)
    backbone = RTDetrResNetConfig(depths=[1, 1, 1, 1], hidden_sizes=[16, 32, 64, 128], embedding_size=16, layer_type="basic",
                                  out_features=["stage2", "stage3", "stage4"])  # pyrefly: ignore[unexpected-keyword]
    config = RTDetrV2Config(backbone_config=backbone, encoder_in_channels=[32, 64, 128], d_model=32, encoder_hidden_dim=32, decoder_in_channels=[32, 32, 32], decoder_layers=2,
                            num_queries=20, num_denoising=10, id2label={0: "unused", 1: "left_hand", 2: "right_hand"}, anchor_image_size=[64, 64])
    model = RTDetrV2ForObjectDetection(config).train()
    seen: dict[str, tuple[int, ...]] = {}
    loss_function = model.loss_function

    def spy(logits, labels, device, pred_boxes, config, outputs_class, outputs_coord, **kwargs):
        seen.update(logits=tuple(logits.shape), boxes=tuple(pred_boxes.shape), aux=tuple(outputs_class.shape))
        return loss_function(logits, labels, device, pred_boxes, config, outputs_class, outputs_coord, **kwargs)

    monkeypatch.setattr(model, "loss_function", spy)
    targets = torch.tensor([[[0.3, 0.6, 0.2, 0.3], [0.7, 0.6, 0.2, 0.3]], [[0.5, 0.5, 0.1, 0.1], [float("nan")] * 4]])
    loss, terms = detection_loss(model, torch.rand(2, 3, 64, 64), targets)
    assert seen["logits"] == (2, 20, 3) and seen["boxes"] == (2, 20, 4)  # the matching queries only
    assert seen["aux"][2] > 20  # the decoder outputs still carry the denoising rows for their own terms
    assert {"loss_vfl", "loss_bbox", "loss_giou", "loss_vfl_dn_0", "loss_vfl_aux_0"} <= set(terms) and torch.isfinite(loss)
    loss.backward()
