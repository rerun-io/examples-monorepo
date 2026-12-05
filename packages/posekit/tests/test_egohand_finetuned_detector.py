"""Golden: a fine-tuned EgoHand RT-DETR exported to the stock I/O (handtrack's export_egohand_rtdetr) loads through
``EgoHandDetectorConfig(weights=...)`` unchanged.

The exports are unpublished. They live in ``POSEKIT_EGOHAND_FT_DIR`` (default the NAS work folder of the 2026-12-05 fine-tune), so
this runs on hosts with the NAS SSD tier mounted and a CUDA GPU with TensorRT (verified on pablo-dl-server, RTX 5090); elsewhere it
skips and names the missing file. Once the weights are on Hugging Face, ``hf_hub_download`` replaces the folder.
"""

import os
from pathlib import Path

import pytest
import torch
from jaxtyping import UInt8
from torch import Tensor

pytest.importorskip("warp", reason="EgoHand needs the posekit-hands Pixi environment (posekit-egohand feature)")

from posekit.models.egohand import EgoHandDetectorConfig  # noqa: E402
from posekit.predictions import HandDetections  # noqa: E402
from posekit.runtimes import OnnxBackendConfig, TensorRtBackendConfig  # noqa: E402

pytestmark = pytest.mark.golden

WEIGHTS: Path = Path(os.environ.get("POSEKIT_EGOHAND_FT_DIR", "/mnt/nas/ssd-8tb/scratch/egohand-rtdetr-ft/weights"))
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


def require(name: str) -> Path:
    if not (WEIGHTS / name).is_file():
        pytest.skip(f"missing exported detector {WEIGHTS / name} (set POSEKIT_EGOHAND_FT_DIR; handtrack tools/export_egohand_rtdetr.py writes it)")
    return WEIGHTS / name


def test_the_stock_weights_through_the_export_detect_what_the_stock_detector_detects() -> None:
    weights: Path = require("hand_detector-stock-roundtrip.onnx")
    frames: UInt8[Tensor, "4 h w 3"] = example_frames()
    backend: OnnxBackendConfig = OnnxBackendConfig(max_batch_size=4)
    stock: HandDetections = EgoHandDetectorConfig(backend=backend).setup()(frames)
    ours: HandDetections = EgoHandDetectorConfig(weights, backend=backend).setup()(frames)
    assert len(stock.sides) >= 4, "the clip should show hands"
    assert ours.sides == stock.sides
    assert torch.equal(ours.boxes.frame_indices, stock.boxes.frame_indices)
    assert (ours.boxes.xyxy - stock.boxes.xyxy).abs().max() < 0.5


def test_the_fine_tune_loads_on_onnx_runtime_and_the_fp16_trunk_tensorrt_engine(tmp_path: Path) -> None:
    """The weights option on ONNX Runtime and on the egohand-fast-bf16 path (trtkit's fp16_trunk rewrite, a TensorRT engine): same hands."""
    weights: Path = require("hand_detector-ft.onnx")
    frames: UInt8[Tensor, "4 h w 3"] = example_frames()
    reference: HandDetections = EgoHandDetectorConfig(weights, backend=OnnxBackendConfig(max_batch_size=4)).setup()(frames)
    assert len(reference.sides) >= 4 and set(reference.sides) <= {"left", "right"}
    backend: TensorRtBackendConfig = TensorRtBackendConfig(max_batch_size=4, opt_batch_size=4, cache_dir=tmp_path)
    result: HandDetections = EgoHandDetectorConfig(weights, backend=backend, fp16_trunk=True).setup()(frames)
    assert result.sides == reference.sides
    assert torch.equal(result.boxes.frame_indices, reference.boxes.frame_indices)
    assert (result.boxes.xyxy - reference.boxes.xyxy).abs().max() < 2.0
