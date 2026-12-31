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


def _kthvalue_percentiles(values: torch.Tensor, quantiles: tuple[float, ...]) -> tuple[float, ...]:
    count: int = values.numel()
    positions: list[float] = [q / 100.0 * (count - 1) for q in quantiles]
    ranks: torch.Tensor = torch.stack(
        [values.kthvalue(rank).values for position in positions for rank in (int(position) + 1, min(int(position) + 2, count))]
    )
    bounds: list[float] = ranks.float().cpu().tolist()
    return tuple(
        bounds[2 * i] if (position - int(position)) == 0.0 else bounds[2 * i] + (bounds[2 * i + 1] - bounds[2 * i]) * (position - int(position))
        for i, position in enumerate(positions)
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    "raw_or_vals",
    [
        [3.5] * 32,
        [0.0] * 17,
        [-0.0, 0.0, 6e-8, -6e-8, 65504.0, -65504.0],
        [float("-inf"), -10.0, 0.0, 10.0, float("inf")],
        [float("inf"), float("inf"), float("inf")],
        [float("-inf"), float("-inf"), float("-inf")],
        [float("nan"), 1.0, 2.0, 3.0, 4.0],
        [float("-nan"), 1.0, 2.0, 3.0, 4.0],
        [float("nan"), float("-nan"), float("inf"), float("-inf"), 0.0, 1.5],
        [float("nan"), float("nan"), float("nan")],
        list(np.random.default_rng(7).normal(size=2048)),
    ],
)
def test_percentiles_exact_match_kthvalue_edge_cases(raw_or_vals: list[float], dtype: torch.dtype) -> None:
    tensor: torch.Tensor = torch.tensor(raw_or_vals, dtype=dtype)
    quantiles: tuple[float, ...] = (0.0, 1.0, 25.0, 50.0, 75.0, 99.0, 100.0)
    got: tuple[float, ...] = percentiles(tensor, quantiles)
    want: tuple[float, ...] = _kthvalue_percentiles(tensor, quantiles)
    np.testing.assert_array_equal(np.array(got, dtype=np.float64), np.array(want, dtype=np.float64))


def test_percentiles_float16_negative_nan_bit_pattern() -> None:
    # Explicitly construct -NaN (0xFE00) and +NaN (0x7E00) bit patterns in float16.
    bits: torch.Tensor = torch.tensor([0xFE00, 0x7E00, 0xFC00, 0x7C00, 0x3C00, 0x4000, 0xBC00], dtype=torch.uint16).view(torch.float16)
    quantiles: tuple[float, ...] = (0.0, 1.0, 50.0, 99.0, 100.0)
    got: tuple[float, ...] = percentiles(bits, quantiles)
    want: tuple[float, ...] = _kthvalue_percentiles(bits, quantiles)
    np.testing.assert_array_equal(np.array(got, dtype=np.float64), np.array(want, dtype=np.float64))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_percentiles_exact_rank_with_infinities(dtype: torch.dtype) -> None:
    assert percentiles(torch.tensor([1.0, float("inf")], dtype=dtype), (0.0, 100.0)) == (1.0, float("inf"))
    assert percentiles(torch.tensor([float("-inf"), 1.0, float("inf")], dtype=dtype), (0.0, 50.0, 100.0)) == (float("-inf"), 1.0, float("inf"))
    assert percentiles(torch.tensor([float("inf"), float("inf"), float("inf")], dtype=dtype), (0.0, 50.0, 100.0)) == (
        float("inf"),
        float("inf"),
        float("inf"),
    )
