"""The source view and the skeletons go through one chunked crop: both equal one whole-clip crop (CPU)."""

from pathlib import Path

import numpy as np
import pytest
import torch
from jaxtyping import UInt8

from fdanyone.geometry.crop import Crop
from fdanyone.skeleton import pipeline
from fdanyone.skeleton.gpu_render import chroma_420
from fdanyone.skeleton.pipeline import SkeletonVideo

CROP: Crop = Crop(top=8, left=16, height=48, width=64, original_height=64, original_width=96, output_height=24, output_width=32)


def _frames(count: int) -> UInt8[torch.Tensor, "n 64 96 3"]:
    return torch.from_numpy(np.random.default_rng(0).integers(0, 256, (count, 64, 96, 3), dtype=np.uint8))


def test_chunked_source_and_skeleton_prep_equal_one_whole_clip_crop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "MEDIA_PREP_CHUNK_FRAMES", 4)
    frames = _frames(10)
    whole = pipeline._crop_and_normalize(frames.permute(0, 3, 1, 2), CROP).permute(1, 0, 2, 3)
    source = pipeline._source_video(frames.permute(0, 3, 1, 2), CROP)
    assert source.shape == (1, 3, 10, 24, 32) and source.dtype == torch.bfloat16
    assert source.is_contiguous(memory_format=torch.channels_last_3d)  # the layout the released VAE encode ran on
    assert torch.equal(source[0], whole.to(torch.bfloat16))  # the VAE casts the float32 crop to bf16 itself
    skeleton = SkeletonVideo(path=Path("00.mp4"), crop=CROP, primitives=tuple(np.zeros((0, 10)) for _ in range(10)), height=64, width=96)
    monkeypatch.setattr(SkeletonVideo, "render", lambda _self, _device: frames)
    out = torch.empty((3, 10, 24, 32), dtype=torch.bfloat16)
    pipeline.Conditioning.prepare_skeleton(None, skeleton, "cpu", out)  # pyrefly: ignore[bad-argument-type]
    # The skeleton goes through the 4:2:0 chroma loss the pose encoder was trained on, then the same crop.
    expected = pipeline._crop_and_normalize(chroma_420(frames).permute(0, 3, 1, 2), CROP).permute(1, 0, 2, 3)
    assert torch.equal(out, expected.to(torch.bfloat16))
