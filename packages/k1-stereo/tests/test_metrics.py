import numpy as np
import pytest
from jaxtyping import Float32, Float64
from serde import SerdeError
from serde.json import from_json, to_json

from k1_stereo.metrics import (
    DepthComparisonMetrics,
    DumpEvalReport,
    VioMetricSummary,
    compute_depth_metrics,
    evaluate_against_vio,
    resize_depth_bilinear,
)


def test_depth_scale_and_thresholds() -> None:
    ref: Float32[np.ndarray, "h w"] = np.full((3, 4), 2.0, np.float32)
    assert compute_depth_metrics(ref, ref) == DepthComparisonMetrics(0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 12)
    result: DepthComparisonMetrics = compute_depth_metrics(ref * 1.1, ref)
    assert result.abs_rel == pytest.approx(0.1)
    assert result.rmse_m == pytest.approx(0.2)
    assert (result.delta_1_05, result.delta_1_10, result.delta_1_25) == (0.0, 0.0, 1.0)


def test_depth_mask_and_no_valid_pixels() -> None:
    ref: Float32[np.ndarray, "h w"] = np.array([[1, 2, 10, np.nan]], np.float32)
    pred: Float32[np.ndarray, "h w"] = np.array([[1, 0, 10, 2]], np.float32)
    assert compute_depth_metrics(pred, ref).valid_ratio == 0.25
    assert compute_depth_metrics(pred * 0, ref) == DepthComparisonMetrics(None, None, None, None, None, 0.0, 0)
    with pytest.raises(ValueError):
        compute_depth_metrics(pred, ref.T)


def test_vio_median_scale_and_invalid_patches() -> None:
    depth: Float32[np.ndarray, "h w"] = np.full((3, 3), 2.0, np.float32)
    depth[1, 1] = 9
    depth[0, 0] = np.nan
    coords: Float64[np.ndarray, "n"] = np.array([1.2, 0, 1, np.nan])
    z: Float64[np.ndarray, "n"] = np.array([3.0, 2.0, 10.0, 1.0])
    assert evaluate_against_vio(depth, coords, coords, z) == VioMetricSummary(1, 100.0, 1 / 3, 1.5, 0.0)
    assert evaluate_against_vio(depth, coords, coords, z, 0).median_err_cm == 600
    assert evaluate_against_vio(np.zeros_like(depth), coords, coords, z).median_scale is None
    with pytest.raises(ValueError):
        evaluate_against_vio(depth, coords, coords, z[:-1])
    with pytest.raises(ValueError):
        evaluate_against_vio(depth, coords, coords, z, -1)


def test_resize() -> None:
    depth: Float32[np.ndarray, "h w"] = np.array([[1, 3], [3, 5]], np.float32)
    resized: Float32[np.ndarray, "h w"] = resize_depth_bilinear(depth, 3, 5)
    assert resized.shape == (5, 3)
    assert resized.dtype == np.float32
    np.testing.assert_allclose(resized[2], [2, 3, 4])


def test_report_roundtrip() -> None:
    depth: Float32[np.ndarray, "h w"] = np.ones((3, 4), np.float32)
    report: DumpEvalReport = DumpEvalReport("synthetic", 4, 3, 1, compute_depth_metrics(depth, depth), None)
    encoded: str = to_json(report)
    assert from_json(DumpEvalReport, encoded) == report
    with pytest.raises(SerdeError):
        from_json(DumpEvalReport, '{"extra":1,' + encoded[1:])
