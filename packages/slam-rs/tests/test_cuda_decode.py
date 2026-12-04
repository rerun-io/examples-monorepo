"""NVDEC must not hide a source/calibration resolution mismatch by resizing it."""

import numpy as np
import pytest
import torch
from fixture_types import VideoFactory
from jaxtyping import UInt8
from numpy import ndarray

pytest.importorskip("torchcodec", reason="requires the torchcodec dependency in this environment")

from slam_rs.cuda_decode import CudaGrayDecoder

pytestmark = pytest.mark.integration


@pytest.fixture
def video(synthetic_video: VideoFactory) -> list[bytes]:
    if not torch.cuda.is_available():
        pytest.skip("CUDA decoder test requires an NVIDIA GPU")
    return synthetic_video(np.full((64, 96, 3), 100, dtype=np.uint8), 1)


def test_cuda_rejects_source_resolution_mismatch(video: list[bytes]) -> None:
    with pytest.raises(ValueError, match="resolution"):
        list(CudaGrayDecoder("h264", (32, 48))(video, [True]))


@pytest.mark.parametrize(("downscale", "height", "width"), [(1, 64, 96), (3, 21, 32)])
def test_cuda_preserves_calibrated_integer_downscale(video: list[bytes], downscale: int, height: int, width: int) -> None:
    pairs = list(CudaGrayDecoder("h264", (height, width), downscale)(video, [True]))
    assert len(pairs) == 1 and all(color is None for _, color in pairs)
    frames: list[UInt8[ndarray, "h w"]] = [gray for gray, _ in pairs]
    for frame in frames:
        assert frame.shape == (height, width)
        assert frame.dtype == np.uint8
        assert frame.flags.c_contiguous
        np.testing.assert_allclose(frame, 100, atol=2)


def test_cuda_pairs_each_gray_frame_with_the_cpu_sized_colour_copy(synthetic_video: VideoFactory) -> None:
    """The NVDEC copy has the CPU copy's size (each side floored) and keeps each side's colour."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA decoder test requires an NVIDIA GPU")
    picture: UInt8[ndarray, "h w 3"] = np.zeros((66, 98, 3), dtype=np.uint8)
    picture[:, :48, 0] = 220
    picture[:, 50:, 2] = 220
    pairs = list(CudaGrayDecoder("h264", (66, 98), 1, color_downscale=4)(synthetic_video(picture, 1), [True]))
    assert len(pairs) == 1
    gray, copy = pairs[0]
    assert gray.shape == (66, 98) and copy is not None
    rgb: UInt8[ndarray, "ch cw 3"] = copy()
    assert rgb.shape == (16, 24, 3) and rgb.dtype == np.uint8
    assert rgb[:, :10, 0].min() > 150 and rgb[:, 14:, 2].min() > 150


def test_a_chunk_that_describes_no_colour_converts_with_the_format_an_earlier_chunk_described() -> None:
    """GenRobot's pattern, one camera over two chunks: the first chunk's keyframe describes full range, the second's nothing.
    Probed per chunk, the second would convert as NVDEC tags it (limited) and every patch would move by 10 levels or more."""
    from simplecv.testing import encode_picture_h264, patch_picture

    if not torch.cuda.is_available():
        pytest.skip("CUDA decoder test requires an NVIDIA GPU")
    picture: UInt8[ndarray, "64 96 3"] = patch_picture()
    described: list[bytes] = encode_picture_h264(picture, full_range=True, frames=3)
    undescribed: list[bytes] = encode_picture_h264(picture, full_range=None, frames=3)
    decoder = CudaGrayDecoder("h264", (64, 96))
    first: list[UInt8[ndarray, "64 96"]] = [gray for gray, _ in decoder(described, [index == 0 for index in range(len(described))])]
    second: list[UInt8[ndarray, "64 96"]] = [gray for gray, _ in decoder(undescribed, [index == 0 for index in range(len(undescribed))])]
    assert decoder.run is not None and decoder.run.stream.color_range == "pc"
    error: int = int(np.abs(np.stack(second).astype(np.int16) - first[0].astype(np.int16)).max())
    assert error <= 2, f"the undescribed chunk is {error} levels off the described one"
