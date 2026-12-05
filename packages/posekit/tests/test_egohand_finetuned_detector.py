"""The fine-tuned EgoHand RT-DETR from Hugging Face (``zoo.RTDETR_HAND_FT_REPO_ID`` at the pinned ``RTDETR_HAND_FT_REVISION``) loads
through ``EgoHandDetectorConfig``'s repo and revision fields, exactly as the stock detector does, on ONNX Runtime and on the
egohand-fast-bf16 path (trtkit's fp16_trunk rewrite and a TensorRT engine).

The repo is private: without a Hugging Face token that can read it (``HF_TOKEN`` or ``hf auth login``) the test skips and says so.
It also needs a CUDA GPU with TensorRT."""

from pathlib import Path

import pytest
import torch
from jaxtyping import UInt8
from torch import Tensor

pytest.importorskip("warp", reason="EgoHand needs the posekit-hands Pixi environment (posekit-egohand feature)")

from posekit.models.egohand import EgoHandDetectorConfig  # noqa: E402
from posekit.predictions import HandDetections  # noqa: E402
from posekit.runtimes import OnnxBackendConfig, TensorRtBackendConfig  # noqa: E402
from posekit.zoo import RTDETR_HAND_FT_REPO_ID, RTDETR_HAND_FT_REVISION, ZOO  # noqa: E402

pytestmark = pytest.mark.integration

CLIP: Path = Path(__file__).resolve().parents[1] / "assets" / "examples" / "gsi_sewing_left_front.mp4"


def finetuned(backend: OnnxBackendConfig | TensorRtBackendConfig, fp16_trunk: bool = False) -> EgoHandDetectorConfig:
    """The fine-tuned detector's config, its hand_detector.onnx downloaded first; skips when the private repo cannot be read."""
    from huggingface_hub.errors import LocalEntryNotFoundError, RepositoryNotFoundError

    config: EgoHandDetectorConfig = EgoHandDetectorConfig(backend=backend, fp16_trunk=fp16_trunk, hf_detector_repo_id=RTDETR_HAND_FT_REPO_ID,
                                                          hf_detector_revision=RTDETR_HAND_FT_REVISION)
    try:
        config.weights_path()
    except RepositoryNotFoundError:  # what the Hub answers a token (or no token) that cannot see a private repo
        pytest.skip(f"no Hugging Face token can read the private repo {RTDETR_HAND_FT_REPO_ID} (set HF_TOKEN or run hf auth login)")
    except LocalEntryNotFoundError:
        pytest.skip(f"Hugging Face is unreachable and {RTDETR_HAND_FT_REPO_ID}@{RTDETR_HAND_FT_REVISION[:8]} is not in the local cache")
    return config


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


def test_the_zoo_entry_names_the_pinned_repo() -> None:
    assert ZOO["rtdetr-hand-v1-ft"].source == "huggingface"
    assert ZOO["rtdetr-hand-v1-ft"].location.startswith(f"{RTDETR_HAND_FT_REPO_ID}@{RTDETR_HAND_FT_REVISION[:8]} ")


def test_the_fine_tune_from_hugging_face_loads_on_onnx_runtime_and_the_fp16_trunk_tensorrt_engine(tmp_path: Path) -> None:
    frames: UInt8[Tensor, "4 h w 3"] = example_frames()
    reference: HandDetections = finetuned(backend=OnnxBackendConfig(max_batch_size=4)).setup()(frames)
    assert len(reference.sides) >= 4 and set(reference.sides) <= {"left", "right"}
    backend: TensorRtBackendConfig = TensorRtBackendConfig(max_batch_size=4, opt_batch_size=4, cache_dir=tmp_path)
    result: HandDetections = finetuned(backend=backend, fp16_trunk=True).setup()(frames)
    assert result.sides == reference.sides
    assert torch.equal(result.boxes.frame_indices, reference.boxes.frame_indices)
    assert (result.boxes.xyxy - reference.boxes.xyxy).abs().max() < 2.0
