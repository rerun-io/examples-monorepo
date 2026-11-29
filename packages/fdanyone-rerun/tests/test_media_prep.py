"""Source and skeleton clips go through one chunked crop: the source view (bf16, as the VAE reads it) equals the pose batch's crop (CPU)."""

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch
from jaxtyping import UInt8
from numpy import ndarray

from fdanyone.errors import FourDAnyoneError
from fdanyone.geometry.crop import Crop
from fdanyone.skeleton import pipeline
from fdanyone.skeleton.pipeline import SkeletonVideo
from fdanyone.video import write_video

CROP: Crop = Crop(top=8, left=16, height=48, width=64, original_height=64, original_width=96, output_height=24, output_width=32)


def _video(path: Path, count: int) -> Path:
    generator: np.random.Generator = np.random.default_rng(0)
    frames: tuple[UInt8[ndarray, "64 96 3"], ...] = tuple(generator.integers(0, 256, (64, 96, 3), dtype=np.uint8) for _ in range(count))
    return write_video(frames, path, Fraction(30), crf=18, preset="medium")


def test_chunked_skeleton_prep_equals_the_source_path_and_one_whole_clip_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FDANYONE_CPU_MEDIA_PREP", "1")
    monkeypatch.setattr(pipeline, "MEDIA_PREP_CHUNK_FRAMES", 4)
    video: Path = _video(tmp_path / "clip.mp4", 10)
    frames = pipeline._decode_video_frames(video, 10)
    source = pipeline._source_video(torch.stack(frames).permute(0, 3, 1, 2), CROP)
    skeleton = pipeline.Conditioning.prepare_skeleton(None, frames, SkeletonVideo(path=video, crop=CROP))  # pyrefly: ignore[bad-argument-type]
    whole = pipeline._crop_and_normalize(torch.stack(frames).permute(0, 3, 1, 2), CROP).permute(1, 0, 2, 3)
    assert source.shape == (1, 3, 10, 24, 32) and source.dtype == torch.bfloat16
    assert source.is_contiguous(memory_format=torch.channels_last_3d)  # the layout the released VAE encode ran on
    assert torch.equal(source[0], skeleton.to(torch.bfloat16))  # the VAE casts the float32 crop to bf16 itself
    assert torch.equal(skeleton, whole)


def test_a_clip_with_the_wrong_frame_count_is_rejected(tmp_path: Path) -> None:
    video: Path = _video(tmp_path / "clip.mp4", 6)
    with pytest.raises(FourDAnyoneError, match="6 frames, expected 7"):
        pipeline._decode_video_frames(video, 7)
