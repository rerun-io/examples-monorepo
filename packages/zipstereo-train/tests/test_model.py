"""Unit tests for ZipDepthStereo, strict ZipDepth encoder weight loading, QARepBlock fusion, temporal head, and ONNX export."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch


def test_zipdepth_stereo_forward_and_fuse_parity() -> None:
    from zipstereo_train.model import ZipDepthStereo

    model = ZipDepthStereo(variant="base", global_mode="balanced", max_disp=128).eval()
    left = torch.randn(1, 3, 128, 160)
    right = torch.randn(1, 3, 128, 160)
    with torch.inference_mode():
        disp_full, disp4 = model.forward_with_aux(left, right)
    assert disp_full.shape == (1, 1, 128, 160)
    assert disp4.shape == (1, 1, 32, 40)
    assert torch.isfinite(disp_full).all()
    assert float(disp_full.min()) >= 0.0
    assert float(disp_full.max()) <= 128.0

    fused = copy.deepcopy(model).fuse_for_inference()
    with torch.inference_mode():
        disp_fused = fused(left, right)
    assert float((disp_full - disp_fused).abs().max().item()) < 2e-4


def test_strict_pretrained_encoder_load_report(tmp_path: Path) -> None:
    from monopriors.third_party.zipdepth.architecture import create_model

    from zipstereo_train.model import ZipDepthStereo

    # Create a synthetic ZipDepth-base checkpoint with identical encoder keys to verify strict loading offline.
    zd = create_model(variant="base", global_mode="balanced", upsample_unfold=False)
    ckpt_path: Path = tmp_path / "zipdepth_base_npu.pth"
    torch.save({"model_state_dict": zd.state_dict()}, ckpt_path)

    stereo = ZipDepthStereo(variant="base", global_mode="balanced", max_disp=128)
    report = stereo.load_pretrained_encoder(ckpt_path)
    assert not report.missing_encoder_keys
    assert not report.unexpected_encoder_keys
    assert report.loaded_params > 5_000_000
    assert report.new_params > 1_000_000
    assert "loaded=" in report.format_summary()
    # Verify weights match bit-for-bit.
    for key, val in zd.encoder.state_dict().items():
        assert torch.equal(stereo.encoder.state_dict()[key], val)


def test_temporal_gated_fusion_stateful_forward_and_fuse() -> None:
    from zipstereo_train.model import ZipDepthStereo, ZipDepthStereoTemporal

    base = ZipDepthStereo(variant="base", global_mode="balanced", max_disp=128)
    temporal = ZipDepthStereoTemporal(base).eval()
    left = torch.randn(1, 3, 128, 160)
    right = torch.randn(1, 3, 128, 160)
    with torch.inference_mode():
        disp0, disp4_0, state0 = temporal.forward_step_with_aux(left, right, None)
        disp1, state1 = temporal(left, right, state0)
    assert disp0.shape == (1, 1, 128, 160)
    assert disp4_0.shape == (1, 1, 32, 40)
    assert state0.shape == (1, 64, 32, 40)
    assert disp1.shape == (1, 1, 128, 160)
    assert state1.shape == (1, 64, 32, 40)

    fused = copy.deepcopy(temporal).fuse_for_inference()
    with torch.inference_mode():
        disp1_f, _ = fused(left, right, state0)
    assert float((disp1 - disp1_f).abs().max().item()) < 2e-4


@pytest.mark.integration
def test_onnx_export_and_ort_parity(tmp_path: Path) -> None:
    from zipstereo_train.export import export_onnx_and_verify_parity
    from zipstereo_train.model import ZipDepthStereo

    model = ZipDepthStereo(variant="base", global_mode="balanced", max_disp=128).eval()
    onnx_path: Path = tmp_path / "zipdepth_stereo_544x448.onnx"
    params_m, max_diff, mean_diff = export_onnx_and_verify_parity(model, onnx_path, daytime_img_dir=tmp_path / "absent")
    assert params_m > 5.0
    assert max_diff < 5e-3
    assert mean_diff < 1e-3
