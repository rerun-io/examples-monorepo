"""Pose features do not depend on how much GPU memory is free (random weights and pictures; no checkpoint)."""

import gc

import pytest
import torch

from fdanyone.model.conditioning import POSE_ENCODER_BATCH_LIMIT, POSE_FEATURE_SHAPE, _encode_pose_batch
from fdanyone.vendor.diffsynth.models.wan_video_pose_encoder import PoseEncoder

pytestmark = pytest.mark.integration


def test_pose_features_do_not_depend_on_free_memory() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    total: int = torch.cuda.get_device_properties(0).total_memory
    cap: float = torch.cuda.get_per_process_memory_fraction()
    # Room beside what earlier tests still hold: far below the 20 GB that six views in one call want, above the 8 GB that one view needs.
    rooms_gb: tuple[float, float] = (15.0, 11.0)
    gc.collect()
    torch.cuda.empty_cache()
    held: int = torch.cuda.memory_reserved()
    if torch.cuda.mem_get_info()[0] < rooms_gb[0] * 1e9:
        pytest.skip(f"needs {rooms_gb[0]:.0f} GB of free GPU memory")
    torch.manual_seed(0)
    encoder = PoseEncoder(out_dim=POSE_FEATURE_SHAPE[0])
    torch.nn.init.normal_(encoder.final_proj.weight, std=0.02)  # upstream starts it at zero, which would hide every difference
    encoder = encoder.to("cuda", dtype=torch.bfloat16)
    videos = torch.rand((POSE_ENCODER_BATCH_LIMIT, 3, 121 + encoder.temporal_prefix, 1280, 704), dtype=torch.bfloat16, device="cuda")
    features: list[torch.Tensor] = []
    try:
        for room_gb in rooms_gb:
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(min(1.0, (held + room_gb * 1e9) / total))
            before: int = torch.cuda.memory_stats()["num_ooms"]
            features.append(_encode_pose_batch(encoder, videos))
            # cuDNN answers a full GPU with another convolution algorithm, whose result differs: no such event may occur.
            assert torch.cuda.memory_stats()["num_ooms"] == before
    finally:
        torch.cuda.set_per_process_memory_fraction(cap)
        del videos, encoder
        torch.cuda.empty_cache()
    print(f"held by earlier tests: {held / 1e9:.1f} GB")
    assert features[0].any()
    assert torch.equal(features[0], features[1])
