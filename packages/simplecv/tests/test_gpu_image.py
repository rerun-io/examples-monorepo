"""GPU image ops reproduce their host references: OpenCV's INTER_AREA and Pillow's resize (CPU tensors)."""

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from simplecv.ops.gpu_image import opencv_area_downscale_uint8, pil_resize


@pytest.mark.parametrize(("source", "target"), [((16, 24), (8, 12)), ((24, 36), (8, 12)), ((32, 48), (8, 12)), ((205, 115), (192, 108)), ((2048, 1152), (1920, 1080))])
def test_area_downscale_is_opencv_inter_area(source: tuple[int, int], target: tuple[int, int]) -> None:
    """Exact 2x (OpenCV rounds a half up there), other integer factors and fractional scales (round half to even)."""
    frames: np.ndarray = np.random.default_rng(0).integers(0, 256, (2, *source, 3), dtype=np.uint8)
    frames[0, :2, :2] = (130, 186, 129)  # a tie at 2x: (130 + 0 + 0 + 0) / 4 = 32.5
    expected: np.ndarray = np.stack([cv2.resize(frame, target[::-1], interpolation=cv2.INTER_AREA) for frame in frames])
    np.testing.assert_array_equal(opencv_area_downscale_uint8(torch.from_numpy(frames), target, chunk=1).numpy(), expected)


@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
def test_pil_resize_is_within_a_level_per_pass_of_pillow(mode: str) -> None:
    coarse: torch.Tensor = torch.from_numpy(np.random.default_rng(1).integers(0, 256, (1, 3, 15, 9), dtype=np.uint8)).float()
    image: np.ndarray = torch.nn.functional.interpolate(coarse, size=(150, 90), mode="bilinear").round().to(torch.uint8)[0].permute(1, 2, 0).numpy().copy()
    for size in ((64, 48), (300, 180)):
        expected = np.asarray(Image.fromarray(image).resize(size[::-1], {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC}[mode])).astype(int)
        ours = pil_resize(torch.from_numpy(image).permute(2, 0, 1)[None].float(), size, mode)[0].permute(1, 2, 0).numpy().astype(int)
        assert np.abs(ours - expected).max() <= 2  # one level per pass (float, not Pillow's fixed point)
