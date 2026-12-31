"""GPU depth display equals the host path: OpenCV turbo colours, numpy percentiles (CPU tensors)."""

import cv2
import numpy as np
import pytest
import torch

from simplecv.ops.depth_display import percentiles, turbo_depth


def test_turbo_depth_equals_opencv() -> None:
    depth: np.ndarray = np.random.default_rng(0).uniform(-0.5, 5.0, (40, 30)).astype(np.float32)
    depth[0, :6] = [0.7, 4.2, 0.0, 0.7 + 3.5 * 128 / 255, 10.0, -1.0]  # range ends, no depth, a quantization step, beyond
    lo, hi = 0.7, 4.2
    scaled: np.ndarray = np.clip((depth - lo) / (hi - lo), 0.0, 1.0)
    expected: np.ndarray = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
    expected = np.where((depth > 0)[..., None], expected, 0)
    np.testing.assert_array_equal(turbo_depth(torch.from_numpy(depth), lo, hi).numpy(), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize(
    "values",
    [[3.0], [1.0, 2.0], [5.0, 5.0, 1.0, 5.0], [-0.0, 0.0, -2.5, 2.5, 1e-4], list(np.random.default_rng(1).normal(size=1001))],
)
def test_percentiles_equal_numpy(values: list[float], dtype: torch.dtype) -> None:
    tensor: torch.Tensor = torch.tensor(values, dtype=dtype)
    np.testing.assert_allclose(percentiles(tensor, (1.0, 50.0, 99.0)), np.percentile(tensor.numpy().astype(np.float64), [1, 50, 99]), atol=1e-5)
