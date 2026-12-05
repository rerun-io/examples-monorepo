"""A fine-tuned EgoHand RT-DETR exported to the stock I/O (handtrack's export_egohand_rtdetr) loads through
``EgoHandDetectorConfig(weights=...)`` unchanged. ``hand_detector-stock-roundtrip.onnx`` is the stock weights sent through
that export, so it must also detect what the stock detector detects; ``hand_detector-ft.onnx`` is the fine-tune."""

from pathlib import Path

import pytest
import torch
from jaxtyping import UInt8
from torch import Tensor

pytest.importorskip("warp", reason="EgoHand needs the posekit-hands Pixi environment (posekit-egohand feature)")

from posekit.models.egohand import EgoHandDetectorConfig  # noqa: E402
from posekit.predictions import HandDetections  # noqa: E402
from posekit.runtimes import OnnxBackendConfig, TensorRtBackendConfig  # noqa: E402

pytestmark = pytest.mark.integration

WEIGHTS: Path = Path("/mnt/nas/ssd-8tb/scratch/egohand-rtdetr-ft/weights")
"""Exports of the overnight fine-tune (2026-12-05); unpublished."""
CLIP: Path = Path(__file__).resolve().parents[1] / "assets" / "examples" / "gsi_sewing_left_front.mp4"


def example_frames() -> UInt8[Tensor, "4 h w 3"]:
    """Four evenly spaced RGB frames of a GSI example clip with both hands in view, on the GPU."""
    from torchcodec.decoders import VideoDecoder

    if not CLIP.is_file():
        pytest.skip(f"missing posekit example clip {CLIP}")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA GPU")
    decoder = VideoDecoder(str(CLIP))
    indices: list[int] = torch.linspace(0, len(decoder) - 1, 4).long().tolist()
    return decoder.get_frames_at(indices).data.permute(0, 2, 3, 1).contiguous().cuda()


def require(path: Path) -> Path:
    if not path.is_file():
        pytest.skip(f"missing exported detector {path} (handtrack tools/export_egohand_rtdetr.py)")
    return path


@pytest.mark.parametrize("name", ["hand_detector-stock-roundtrip.onnx", "hand_detector-ft.onnx"])
def test_an_exported_detector_loads_through_the_weights_option(name: str) -> None:
    weights: Path = require(WEIGHTS / name)
    frames: UInt8[Tensor, "4 h w 3"] = example_frames()
    detections: HandDetections = EgoHandDetectorConfig(weights, backend=OnnxBackendConfig(max_batch_size=4)).setup()(frames)
    assert len(detections.sides) > 0
    assert set(detections.sides) <= {"left", "right"}
    assert int(detections.boxes.frame_indices.max()) < len(frames)


def test_the_stock_roundtrip_detects_what_the_stock_detector_detects() -> None:
    weights: Path = require(WEIGHTS / "hand_detector-stock-roundtrip.onnx")
    frames: UInt8[Tensor, "4 h w 3"] = example_frames()
    backend: OnnxBackendConfig = OnnxBackendConfig(max_batch_size=4)
    stock: HandDetections = EgoHandDetectorConfig(backend=backend).setup()(frames)
    ours: HandDetections = EgoHandDetectorConfig(weights, backend=backend).setup()(frames)
    assert len(stock.sides) >= 4, "the clip should show hands"
    assert ours.sides == stock.sides
    assert torch.equal(ours.boxes.frame_indices, stock.boxes.frame_indices)
    assert (ours.boxes.xyxy - stock.boxes.xyxy).abs().max() < 0.5


def test_stock_fp8_ranges_are_refused_for_other_weights(tmp_path: Path) -> None:
    """The FP8 activation ranges were calibrated on the stock weights; other weights need their own calibration."""
    from posekit.models.egohand_fast import DETECTOR_CALIBRATION

    weights: Path = require(WEIGHTS / "hand_detector-stock-roundtrip.onnx")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("the FP8 detector needs an FP8 GPU")
    config: EgoHandDetectorConfig = EgoHandDetectorConfig(
        weights, backend=TensorRtBackendConfig(max_batch_size=1, opt_batch_size=1, cache_dir=tmp_path), fp8_calibration=DETECTOR_CALIBRATION
    )
    with pytest.raises(ValueError, match="differ from the calibrated source"):
        config.setup()


@pytest.mark.parametrize("name", ["hand_detector-stock-roundtrip.onnx", "hand_detector-ft.onnx"])
def test_an_exported_detector_builds_the_fp16_trunk_tensorrt_engine(name: str, tmp_path: Path) -> None:
    """The egohand-fast-bf16 detector path: trtkit's fp16_trunk rewrite and a TensorRT engine, same hands as ONNX Runtime."""
    weights: Path = require(WEIGHTS / name)
    frames: UInt8[Tensor, "4 h w 3"] = example_frames()
    reference: HandDetections = EgoHandDetectorConfig(weights, backend=OnnxBackendConfig(max_batch_size=4)).setup()(frames)
    backend: TensorRtBackendConfig = TensorRtBackendConfig(max_batch_size=4, opt_batch_size=4, cache_dir=tmp_path)
    result: HandDetections = EgoHandDetectorConfig(weights, backend=backend, fp16_trunk=True).setup()(frames)
    assert result.sides == reference.sides
    assert torch.equal(result.boxes.frame_indices, reference.boxes.frame_indices)
    assert (result.boxes.xyxy - reference.boxes.xyxy).abs().max() < 2.0
