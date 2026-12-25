"""Frozen normalization, native training loss and stock checkpoint parity."""

import pytest
import torch
from jaxtyping import Float32
from torch import Tensor, nn

pytest.importorskip("transformers", reason="the EgoHand RT-DETR needs transformers (handtrack-dev)")

from handtrack.models.egohand_rtdetr import FrozenStatisticsBatchNorm2d, freeze_batch_norm_statistics  # noqa: E402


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


def test_loss_includes_main_auxiliary_and_denoising_terms() -> None:
    from transformers import RTDetrResNetConfig, RTDetrV2Config, RTDetrV2ForObjectDetection

    from handtrack.models.egohand_rtdetr import detection_loss

    torch.manual_seed(0)
    backbone = RTDetrResNetConfig(depths=[1, 1, 1, 1], hidden_sizes=[16, 32, 64, 128], embedding_size=16, layer_type="basic",
                                  out_features=["stage2", "stage3", "stage4"])  # pyrefly: ignore[unexpected-keyword]
    config = RTDetrV2Config(backbone_config=backbone, encoder_in_channels=[32, 64, 128], d_model=32, encoder_hidden_dim=32, decoder_in_channels=[32, 32, 32], decoder_layers=2,
                            num_queries=20, num_denoising=10, id2label={0: "unused", 1: "left_hand", 2: "right_hand"}, anchor_image_size=[64, 64])
    model = RTDetrV2ForObjectDetection(config).train()
    targets = torch.tensor([[[0.3, 0.6, 0.2, 0.3], [0.7, 0.6, 0.2, 0.3]], [[0.5, 0.5, 0.1, 0.1], [float("nan")] * 4]])
    loss, terms = detection_loss(model, torch.rand(2, 3, 64, 64), targets)
    assert {"loss_vfl", "loss_bbox", "loss_giou", "loss_vfl_dn_0", "loss_vfl_aux_0"} <= set(terms) and torch.isfinite(loss)
    loss.backward()


@pytest.mark.integration
def test_stock_weights_match_onnx_on_held_out_views() -> None:
    """Compare the leading hand detection from each view with NVIDIA's original graph."""
    import os
    from pathlib import Path

    import numpy as np
    from huggingface_hub import try_to_load_from_cache
    from torchvision.ops import box_convert

    from handtrack.data.robocap_rtdetr_loader import LoaderSettings, held_out_batches, read_manifest
    from handtrack.models.egohand_rtdetr import COCO_REPO_ID, COCO_REVISION, STOCK_REPO_ID, STOCK_REVISION, build_egohand_rtdetr

    ort = pytest.importorskip("onnxruntime", reason="stock graph inference needs ONNX Runtime")
    manifest = os.getenv("ROBOCAP_MANIFEST")
    url = os.getenv("ROBOCAP_CATALOG_URL")
    if not url or not manifest or not Path(manifest).is_file():
        pytest.skip("needs ROBOCAP_MANIFEST and ROBOCAP_CATALOG_URL")
    graph = try_to_load_from_cache(STOCK_REPO_ID, "hand_detector.onnx", revision=STOCK_REVISION)
    config = try_to_load_from_cache(COCO_REPO_ID, "config.json", revision=COCO_REVISION)
    if not isinstance(graph, str) or not isinstance(config, str):
        pytest.skip("needs cached EgoHand hand_detector.onnx and RT-DETR R18-vd config")
    held = read_manifest(Path(manifest)).held_out_segments
    batch = next(held_out_batches(url, held, LoaderSettings(batch_size=8, video_device="cpu", num_workers=0), final=True))
    pixels = batch.images.float() / 255.0
    sizes = np.full((len(pixels), 2), 640, dtype=np.int64)
    session = ort.InferenceSession(graph, providers=["CPUExecutionProvider"])
    labels, boxes, scores = session.run(["labels", "boxes", "scores"], {"images": pixels.numpy(), "orig_target_sizes": sizes})
    with torch.no_grad():
        output = build_egohand_rtdetr(Path(graph))(pixel_values=pixels)
    top, indices = output.logits.sigmoid().flatten(1).max(1)
    selected = output.pred_boxes[torch.arange(len(pixels)), indices // 3]
    np.testing.assert_allclose(top.numpy(), scores[:, 0], atol=1e-4)
    np.testing.assert_array_equal((indices % 3).numpy(), labels[:, 0])
    np.testing.assert_allclose(box_convert(selected, "cxcywh", "xyxy").numpy() * 640, boxes[:, 0], atol=0.01)
