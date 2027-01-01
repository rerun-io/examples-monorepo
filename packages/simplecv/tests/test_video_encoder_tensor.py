"""``encode_h264``: frame tensors to a 4:2:0 H.264 MP4 without B-frames (a VideoStream takes its packets as they are)."""

import threading
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import torch
from torchcodec.decoders import VideoDecoder

from simplecv.video_encoder import encode_h264


def _frames(device: str) -> torch.Tensor:
    """30 moving smooth frames with an odd height (the encoder trims it to even)."""
    coarse: torch.Tensor = torch.from_numpy(np.random.default_rng(0).integers(0, 256, (1, 3, 18, 32), dtype=np.uint8)).float()
    base: torch.Tensor = torch.nn.functional.interpolate(coarse, size=(181, 320), mode="bilinear").round().to(torch.uint8)
    return torch.cat([torch.roll(base, shifts=4 * k, dims=3) for k in range(30)]).to(device)


def _check(path: Path, frames: torch.Tensor) -> None:
    info = rr.experimental.Mp4Reader(path, mode="stream", entity_path="v", timeline_name="t").info()
    assert info.codec == rr.VideoCodec.H264 and not info.has_b_frames and info.num_frames == 30
    decoded: torch.Tensor = VideoDecoder(str(path)).get_frames_in_range(0, 30).data
    assert decoded.shape == (30, 3, 180, 320)
    error: float = float((decoded.float() - frames[:, :, :180].cpu().float()).abs().mean())
    assert error < 8.0, error  # quality 18 at the fastest preset: a few levels, a broken encode is far off


def test_host_frames_encode_on_libx264(tmp_path: Path) -> None:
    frames: torch.Tensor = _frames("cpu")
    _check(encode_h264(frames, 25.0, tmp_path / "cpu.mp4"), frames)


@pytest.mark.integration
def test_gpu_frames_encode_on_nvenc(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA (NVENC)")
    frames: torch.Tensor = _frames("cuda")
    _check(encode_h264(frames, 25.0, tmp_path / "gpu.mp4"), frames)


@pytest.mark.integration
def test_frames_from_a_busy_side_stream_arrive_whole(tmp_path: Path) -> None:
    """A thread encodes on its own CUDA stream while that stream gets other work: NVENC must wait for each frame's colour conversion."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA (NVENC)")
    frames: torch.Tensor = _frames("cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    busy, done = threading.Event(), threading.Event()

    def keep_busy() -> None:
        # Work queued before the encode does not show the fault: the stream is drained while NVENC opens.
        load: torch.Tensor = torch.rand(8192, 8192, device="cuda")
        waiting: list[torch.cuda.Event] = []
        with torch.cuda.stream(side):
            while not done.is_set():
                torch.mm(load, load)
                waiting.append(side.record_event())
                if len(waiting) > 3:  # a few products ahead of the encoder at any time, not an endless queue
                    busy.set()
                    waiting.pop(0).synchronize()

    thread = threading.Thread(target=keep_busy)
    thread.start()
    assert busy.wait(timeout=30)
    try:
        with torch.cuda.stream(side):
            path: Path = encode_h264(frames, 25.0, tmp_path / "side.mp4")
    finally:
        done.set()
        thread.join()
    _check(path, frames)
