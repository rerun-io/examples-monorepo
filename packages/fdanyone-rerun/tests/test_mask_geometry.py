"""The GPU masks' crop bounds and framing support equal the numpy path's (CPU tensors; the kernels are device-agnostic)."""

import numpy as np
import pytest
import torch

from fdanyone.geometry.crop import mask_bounds
from fdanyone.geometry.framing import _mask_support


def _masks() -> np.ndarray:
    generator: np.random.Generator = np.random.default_rng(0)
    masks: np.ndarray = np.zeros((4, 90, 120), dtype=np.uint8)
    for frame in range(4):
        top, left = generator.integers(0, 60), generator.integers(0, 90)
        masks[frame, top : top + 25, left : left + 30] = generator.integers(0, 256, (25, 30))
    return masks


@pytest.mark.parametrize("shape", ["fhw", "f1hw", "hw"])
def test_tensor_mask_bounds_equal_the_numpy_bounds(shape: str) -> None:
    masks: np.ndarray = {"fhw": _masks(), "f1hw": _masks()[:, None], "hw": _masks()[0]}[shape]
    assert mask_bounds(torch.from_numpy(masks), 0.3) == mask_bounds(masks, 0.3) is not None
    assert mask_bounds(torch.zeros((2, 8, 8), dtype=torch.uint8), 0.3) is None
    with pytest.raises(ValueError, match="threshold"):
        mask_bounds(torch.from_numpy(masks), 1.5)


def test_sampled_support_equals_the_dilated_masks() -> None:
    """Points inside, near the border and outside the image: the gathered neighbourhood equals cv2.dilate's box."""
    masks: np.ndarray = _masks()
    generator: np.random.Generator = np.random.default_rng(1)
    xy: np.ndarray = generator.uniform(-10, 130, (4, 70, 2))
    inside: np.ndarray = generator.random((4, 70)) > 0.2
    expected: np.ndarray = _mask_support(xy, inside, masks)
    assert expected.any() and not expected.all()
    np.testing.assert_array_equal(_mask_support(xy, inside, torch.from_numpy(masks)), expected)
