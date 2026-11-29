"""The canonical clip decode (torchcodec; NVDEC on a GPU) and the frame-threaded CPU decode return the frames of a single-threaded
PyAV decode (synthetic video)."""

from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from jaxtyping import UInt8
from numpy import ndarray

from fdanyone.errors import VideoContractError
from fdanyone.video import decode_canonical_clip, iter_rgb_video, write_video


def _reference_frames(path: Path) -> list[UInt8[ndarray, "h w 3"]]:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "NONE"
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]


def _noise_video(path: Path, count: int) -> Path:
    generator: np.random.Generator = np.random.default_rng(0)
    frames: list[UInt8[ndarray, "64 96 3"]] = [generator.integers(0, 256, (64, 96, 3), dtype=np.uint8) for _ in range(count)]
    return write_video(tuple(frames), path, Fraction(30), crf=18, preset="medium")


def test_iter_rgb_video_matches_a_single_threaded_decode(tmp_path: Path) -> None:
    video: Path = _noise_video(tmp_path / "noise.mp4", 40)
    reference = _reference_frames(video)
    decoded = list(iter_rgb_video(video))
    assert len(decoded) == len(reference) == 40
    assert all(np.array_equal(a, b) for a, b in zip(decoded, reference, strict=True))


def test_canonical_clip_frames_match_a_single_threaded_decode(tmp_path: Path) -> None:
    video: Path = _noise_video(tmp_path / "noise.mp4", 40)
    reference = _reference_frames(video)
    clip = decode_canonical_clip(video, num_frames=25, start_time=0.2, device="cpu")
    assert [frame.source_index for frame in clip.frames] == list(range(6, 31))
    assert clip.pixels.shape == (25, 3, 64, 96) and clip.fps == Fraction(30)
    decoded: list[UInt8[ndarray, "h w 3"]] = list(clip.pixels.permute(0, 2, 3, 1).numpy())
    assert all(np.array_equal(frame, reference[record.source_index]) for frame, record in zip(decoded, clip.frames, strict=True))


def test_canonical_clip_downsamples_on_the_source_clock(tmp_path: Path) -> None:
    """A 30 fps source on a 15 fps clock takes every other frame (nearest source time), from start_time on."""
    video: Path = _noise_video(tmp_path / "noise.mp4", 40)
    clip = decode_canonical_clip(video, num_frames=10, start_time=0.1, fps=15, device="cpu")
    assert [frame.source_index for frame in clip.frames] == list(range(3, 23, 2))
    assert [frame.canonical_timestamp for frame in clip.frames] == [Fraction(index, 15) for index in range(10)]


def test_canonical_clip_rejects_a_short_input(tmp_path: Path) -> None:
    video: Path = _noise_video(tmp_path / "noise.mp4", 12)
    with pytest.raises(VideoContractError, match="too short"):
        decode_canonical_clip(video, num_frames=25, device="cpu")


@pytest.mark.integration
def test_the_example_clip_decodes_once_on_nvdec_and_stays_on_the_gpu() -> None:
    """GPU-native: the canonical clip is decoded on NVDEC into GPU memory; no frame-sized copy crosses to or from the host."""
    import torch
    from simplecv.gpu_residency import CopyCounter

    from fdanyone_rerun.assets import EXAMPLE_VIDEO

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    if not EXAMPLE_VIDEO.is_file():
        pytest.skip(f"needs the example clip {EXAMPLE_VIDEO}: pixi run -e fdanyone-rerun-dev fdanyone-download")
    with CopyCounter() as copies:
        clip = decode_canonical_clip(EXAMPLE_VIDEO, num_frames=121)
        torch.cuda.synchronize()
    assert clip.pixels.is_cuda and clip.pixels.shape == (121, 3, 3840, 2160)
    frame_bytes: int = 3 * 3840 * 2160
    assert copies.count("HtoD", min_bytes=frame_bytes // 4) == copies.count("DtoH", min_bytes=frame_bytes // 4) == 0, copies.summary()
