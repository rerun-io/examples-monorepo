"""Behavior checks for Apple distortion evaluation, standard-model fitting and the per-frame distortion the base layer logs."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import rerun as rr
from jaxtyping import Float32, Float64
from numpy import ndarray
from rerun.chunk import RrdReader

from dataforge.datasets.arkitscenes_distortion import (
    AppleRadialPolynomial,
    OpenCVRationalFit,
    PerFrameFit,
    apple_rectified_pixels,
    focal_scaled_coefficients,
    opencv_rational_from_apple,
    per_frame_coefficients,
)
from dataforge.datasets.arkitscenes_layers import log_distortions
from dataforge.datasets.arkitscenes_metadata import CameraDistortion
from dataforge.datasets.arkitscenes_rig import Intrinsics
from dataforge.schema import pinhole_path

PINHOLE_WIDE: str = pinhole_path(0, 0)
PINHOLE_ULTRAWIDE: str = pinhole_path(0, 1)

REAL_ULTRAWIDE_COEFFICIENTS_8: Float32[ndarray, "8"] = np.array(
    [-0.08353952, -6.350463, 5.248554, -1.9897834, 0.5831521, -0.10259675, 0.009266047, -0.0003309832],
    dtype=np.float32,
)


@pytest.mark.golden
def test_apple_even_percent_polynomial_round_trips_real_frame_radii() -> None:
    """The empirically selected even-power forward model inverts within 0.1 px."""
    model: AppleRadialPolynomial = AppleRadialPolynomial(REAL_ULTRAWIDE_COEFFICIENTS_8)
    distorted_radii_n: Float32[ndarray, "n=5"] = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)

    rectified_radii_n: Float32[ndarray, "n=5"] = model.distorted_to_rectified_radius(distorted_radii_n)
    recovered_radii_n: Float32[ndarray, "n=5"] = model.rectified_to_distorted_radius(rectified_radii_n)

    np.testing.assert_allclose(
        rectified_radii_n,
        [0.0, 0.24992806, 0.49828497, 0.7403127, 0.97314256],
        atol=2e-7,
        rtol=0.0,
    )
    max_round_trip_error_px: float = float(np.max(np.abs(recovered_radii_n - distorted_radii_n)) * 2315.9016)
    assert max_round_trip_error_px < 0.1


@pytest.mark.golden
def test_opencv_rational_fit_conforms_to_the_pinhole_principal_point() -> None:
    """The standard fit keeps K unchanged and stays below 0.01 px on segment 47115416 (pinned for the 32 px fit / 8 px check grids)."""
    center_reference_xy: Float32[ndarray, "2"] = np.array([1853.150634765625, 1371.03173828125], dtype=np.float32)
    K_native_33: Float32[ndarray, "3 3"] = np.array(
        [[245.39100646972656, 0.0, 321.8739929199219], [0.0, 245.39100646972656, 238.02699279785156], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )

    fit: OpenCVRationalFit = opencv_rational_from_apple(
        K_native_33,
        REAL_ULTRAWIDE_COEFFICIENTS_8,
        center_reference_xy,
        (3680, 2760),
        (640, 480),
    )

    assert fit.max_residual_px == pytest.approx(0.004951112, abs=5e-6)
    np.testing.assert_array_equal(fit.K_33, K_native_33)
    assert fit.distortion.k1 == pytest.approx(0.1399982573, rel=1e-3)
    assert fit.distortion.p1 == pytest.approx(-1.8167484e-5, rel=1e-3)
    assert fit.distortion.p2 == pytest.approx(-1.9496657e-5, rel=1e-3)


@pytest.mark.golden
def test_opencv_fit_falls_back_to_polynomial_when_the_rational_denominator_misbehaves() -> None:
    """Segment 44796691's wide lens breaks the free rational denominator; the fit returns the k4..k6=0 polynomial form instead."""
    coefficients_8: Float32[ndarray, "8"] = np.array(
        [-0.0060482817, -1.2334707, -0.27948856, 0.5708780, -0.19391119, 0.023412287, -0.00023939461, -9.1015827e-05], dtype=np.float32
    )
    K_native_33: Float32[ndarray, "3 3"] = np.array([[1604.2125, 0.0, 952.5375], [0.0, 1604.2125, 741.969], [0.0, 0.0, 1.0]], dtype=np.float32)

    fit: OpenCVRationalFit = opencv_rational_from_apple(
        K_native_33,
        coefficients_8,
        np.array([2000.864501953125, 1558.6820068359375], dtype=np.float32),
        (4032, 3024),
        (1920, 1440),
    )

    assert (fit.distortion.k4, fit.distortion.k5, fit.distortion.k6) == (0.0, 0.0, 0.0)
    assert fit.max_residual_px < 0.1
    np.testing.assert_array_equal(fit.K_33, K_native_33)


def test_opencv_rational_fit_rejects_a_non_invertible_calibration() -> None:
    """A pathological polynomial fails validation instead of returning a bad fit."""
    collapsing_8: Float32[ndarray, "8"] = np.array([-200.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    K_native_33: Float32[ndarray, "3 3"] = np.array(
        [[245.0, 0.0, 320.0], [0.0, 245.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )

    with pytest.raises(ValueError):
        opencv_rational_from_apple(
            K_native_33,
            collapsing_8,
            np.array([1840.0, 1380.0], dtype=np.float32),
            (3680, 2760),
            (640, 480),
        )


@pytest.mark.golden
def test_focal_scaled_fit_keeps_apple_pixel_field_when_focus_changes_the_focal_length() -> None:
    """Segment 47670311's wide focal length moves -1.8..+2.4 % with focus while Apple's field stays fixed in pixels.

    The frame-0 fit, paired with another frame's K, drifts up to ~1 px at the corners; scaled to that focal length it
    stays within the fit's own residual.
    """
    coefficients_8: Float32[ndarray, "8"] = np.array(
        [-0.006214805, -1.441307, 0.27836037, 0.09604263, -0.012224674, -0.009917021, 0.002508059, -0.00016639195],
        dtype=np.float32,
    )
    center_reference_xy: Float64[ndarray, "2"] = np.array([2033.3779296875, 1505.815185546875])
    K_33: Float64[ndarray, "3 3"] = np.array([[1593.8175, 0.0, 967.83], [0.0, 1593.8175, 716.826], [0.0, 0.0, 1.0]])
    fit: OpenCVRationalFit = opencv_rational_from_apple(K_33, coefficients_8, center_reference_xy, (4032, 3024), (1920, 1440))
    d = fit.distortion
    fitted_8: Float64[ndarray, "8"] = np.array([d.k1, d.k2, d.p1, d.p2, d.k3, d.k4, d.k5, d.k6])

    # Apple's exact distorted->rectified pixel field (radius normalized by the farthest reference corner).
    model: AppleRadialPolynomial = AppleRadialPolynomial(coefficients_8)
    reference_per_native: float = 4032 / 1920
    center_native_xy: Float64[ndarray, "2"] = center_reference_xy / reference_per_native
    corners_42: Float64[ndarray, "4 2"] = np.array([[0.0, 0.0], [4032.0, 0.0], [0.0, 3024.0], [4032.0, 3024.0]])
    radius_max: float = float(np.max(np.linalg.norm(corners_42 - center_reference_xy, axis=1)))
    x_hw, y_hw = np.meshgrid(np.arange(0.0, 1920.0, 16.0), np.arange(0.0, 1440.0, 16.0))
    distorted_n2: Float64[ndarray, "n 2"] = np.stack([x_hw.ravel(), y_hw.ravel()], axis=1)
    delta_n2: Float64[ndarray, "n 2"] = (distorted_n2 - center_native_xy) * reference_per_native
    radii_n: Float64[ndarray, "n"] = np.linalg.norm(delta_n2, axis=1)
    rectified_radii_n = np.asarray(model.distorted_to_rectified_radius((radii_n / radius_max).astype(np.float32)), dtype=np.float64) * radius_max
    scale_n = np.divide(rectified_radii_n, radii_n, out=np.ones_like(radii_n), where=radii_n > 0.0)
    apple_rectified_n2: Float64[ndarray, "n 2"] = center_native_xy + delta_n2 * scale_n[:, None] / reference_per_native

    def max_error_px(coefficients: Float64[ndarray, "8"], focal_ratio: float) -> float:
        K_frame_33: Float64[ndarray, "3 3"] = K_33 * np.array([[focal_ratio, 1.0, 1.0], [1.0, focal_ratio, 1.0], [1.0, 1.0, 1.0]])
        rectified_n2 = cv2.undistortPoints(distorted_n2.reshape(-1, 1, 2), K_frame_33, coefficients, P=K_frame_33).reshape(-1, 2)  # pyrefly: ignore  # no-matching-overload
        return float(np.max(np.linalg.norm(rectified_n2 - apple_rectified_n2, axis=1)))

    focal_ratios_n: Float64[ndarray, "n=2"] = np.array([0.9821372, 1.0238202])
    scaled_n8: Float32[ndarray, "n=2 8"] = focal_scaled_coefficients(fitted_8.astype(np.float32), focal_ratios_n)
    for focal_ratio, scaled_8 in zip(focal_ratios_n, scaled_n8, strict=True):
        assert max_error_px(fitted_8, float(focal_ratio)) > 0.5
        assert max_error_px(scaled_8.astype(np.float64), float(focal_ratio)) < 0.02


def test_focal_scaling_refuses_terms_it_cannot_rescale() -> None:
    """Nonzero thin-prism or tilt terms raise instead of being returned unscaled."""
    coefficients_14: Float32[ndarray, "14"] = np.zeros(14, dtype=np.float32)
    coefficients_14[8] = 0.01
    with pytest.raises(ValueError, match="thin-prism"):
        focal_scaled_coefficients(coefficients_14, np.array([1.02]))


@pytest.mark.golden
def test_per_frame_coefficients_follow_apples_own_field_on_every_frame() -> None:
    """Two frames of segment 47332195 whose Apple polynomials differ by ~3 px at the corners (focus moved the lens).

    Focal scaling alone leaves the second frame ~3 px off; the per-frame fit refits it and keeps both frames within tolerance.
    """
    coefficients_n8: Float32[ndarray, "2 8"] = np.array(
        [
            [-0.0033214837, -0.295681, -1.6500397, 1.6483345, -0.6575575, 0.13209105, -0.013187826, 0.0005202871],
            [-0.0013226494, -1.0376968, -0.68249893, 0.9238243, -0.35130215, 0.062281847, -0.0051772, 0.00015737861],
        ],
        dtype=np.float32,
    )
    centers_n2: Float64[ndarray, "2 2"] = np.array([[2007.89892578125, 1544.4342041015625], [2006.122802734375, 1545.892333984375]])
    K_n33: Float64[ndarray, "2 3 3"] = np.array(
        [[[1589.3025, 0.0, 955.8825], [0.0, 1589.3025, 735.183], [0.0, 0.0, 1.0]], [[1633.59, 0.0, 955.035], [0.0, 1633.59, 735.8775], [0.0, 0.0, 1.0]]]
    )
    tolerance_px: float = 0.05

    result: PerFrameFit = per_frame_coefficients(K_n33, coefficients_n8, centers_n2, (4032, 3024), (1920, 1440), tolerance_px)

    assert result.refits == 1
    x_hw, y_hw = np.meshgrid(np.arange(0.0, 1920.0, 8.0), np.arange(0.0, 1440.0, 8.0))
    distorted_n2: Float64[ndarray, "n 2"] = np.stack([x_hw.ravel(), y_hw.ravel()], axis=1)
    for row in range(2):
        rectified_n2 = cv2.undistortPoints(distorted_n2.reshape(-1, 1, 2), K_n33[row], result.coefficients_n8[row], P=K_n33[row]).reshape(-1, 2)  # pyrefly: ignore  # no-matching-overload
        apple_n2 = apple_rectified_pixels(coefficients_n8[row], centers_n2[row], (4032, 3024), (1920, 1440), distorted_n2)
        assert float(np.max(np.linalg.norm(rectified_n2 - apple_n2, axis=1))) < tolerance_px


@pytest.mark.golden
def test_calibration_rrd_logs_only_canonical_brown_conrady_distortion(tmp_path: Path) -> None:
    """The pinhole stores the standard model and 14-vector without Apple coefficient components."""
    forward_8: np.ndarray = np.array(
        [-0.08353952, -6.350463, 5.248554, -1.9897834, 0.5831521, -0.10259675, 0.009266047, -0.0003309832],
        dtype=np.float32,
    )
    calibration = CameraDistortion(
        camera_name="ultrawide",
        timestamps=np.array([0.0]),
        coefficients=forward_8[None, :],
        centers_xy=np.array([[1853.150634765625, 1371.03173828125]]),
        reference_dimensions_wh=np.array([3680.0, 2760.0], dtype=np.float64),
    )
    K_33: np.ndarray = np.array([[245.3910065, 0.0, 321.8739929], [0.0, 245.3910065, 238.0269928], [0.0, 0.0, 1.0]], dtype=np.float32)
    rrd_path: Path = tmp_path / "calibration.rrd"
    with rr.RecordingStream(application_id="distortion_test", recording_id="segment", send_properties=False) as recording:
        recording.save(rrd_path)
        log_distortions(
            recording,
            [calibration],
            cameras={"ultrawide": (Intrinsics(np.array([0.0, 0.1]), np.stack([K_33] * 2).astype(np.float64)), (640, 480))},
            quarter_turns=0,
            epoch=0.0,
            wide_ns=np.array([0, 100_000_000], dtype=np.int64),
        )

    reader = RrdReader(rrd_path)
    batches = [chunk.to_record_batch() for chunk in reader.stream() if str(chunk.entity_path) == PINHOLE_ULTRAWIDE]
    component_names: set[str] = set()
    values_by_component: dict[str, object] = {}
    for batch in batches:
        for name, column in zip(batch.schema.names, batch.columns, strict=True):
            component_names.add(name)
            if "Distortion" in name:
                values_by_component[name] = column.to_pylist()[0][0]

    assert values_by_component["simplecv.components.DistortionModel"] == "brown_conrady"
    standard_14: np.ndarray = np.asarray(values_by_component["simplecv.components.DistortionCoefficients"], dtype=np.float32)
    assert standard_14.shape == (14,)
    np.testing.assert_allclose(
        standard_14[:8],
        [0.13999826, -0.03222231, -1.8167484e-5, -1.9496657e-5, 0.0072942, 0.13968781, -0.04101416, 0.00873629],
        # Pinned in the arkitscenes-download env (OpenCV 5.1, numpy 2.5.1); the dataforge env (OpenCV 5.0, numpy 2.5.2)
        # lands 7e-5 away along the rational model's k1/k4 ridge (numerator and denominator r^2 terms move together).
        atol=1e-4,
        rtol=0.0,
    )
    np.testing.assert_array_equal(standard_14[8:], np.zeros(6, dtype=np.float32))
    assert "simplecv.components.InverseDistortionCoefficients" not in values_by_component
    assert not any(name.startswith("arkitscenes.components.Apple") for name in component_names)
    assert "distortion_source" not in component_names
    assert "distortion_temporal_sample_count" not in component_names



def test_calibration_rrd_logs_per_frame_wide_distortion_when_focus_changes_the_focal_length(tmp_path: Path) -> None:
    """A camera whose focal length moves gets one coefficient row per pinhole row, scaled to keep Apple's pixel field."""
    calibration = CameraDistortion(
        camera_name="wide",
        timestamps=np.array([0.0]),
        coefficients=np.array(
            [[-0.006214805, -1.441307, 0.27836037, 0.09604263, -0.012224674, -0.009917021, 0.002508059, -0.00016639195]], dtype=np.float32
        ),
        centers_xy=np.array([[2033.3779296875, 1505.815185546875]]),
        reference_dimensions_wh=np.array([4032.0, 3024.0]),
    )
    K_33: np.ndarray = np.array([[1593.8175, 0.0, 967.83], [0.0, 1593.8175, 716.826], [0.0, 0.0, 1.0]])
    focal_ratios: np.ndarray = np.array([1.0, 1.02, 0.98])
    matrices = np.stack([K_33 * np.array([[q, 1.0, 1.0], [1.0, q, 1.0], [1.0, 1.0, 1.0]]) for q in focal_ratios])
    rrd_path: Path = tmp_path / "calibration.rrd"
    with rr.RecordingStream(application_id="distortion_test", recording_id="segment", send_properties=False) as recording:
        recording.save(rrd_path)
        log_distortions(
            recording,
            [calibration],
            cameras={"wide": (Intrinsics(np.array([5.0, 5.1, 5.2]), matrices), (1920, 1440))},
            quarter_turns=0,
            epoch=5.0,
            wide_ns=np.array([0, 100_000_000, 200_000_000], dtype=np.int64),
        )

    static_values: dict[str, object] = {}
    rows: list[list[float]] = []
    frame_indices: list[int] = []
    for chunk in RrdReader(rrd_path).stream():
        if str(chunk.entity_path) != PINHOLE_WIDE:
            continue
        batch = chunk.to_record_batch()
        if "simplecv.components.DistortionModel" in batch.schema.names:
            assert chunk.is_static
            static_values["model"] = batch.column("simplecv.components.DistortionModel").to_pylist()[0][0]
        if "simplecv.components.DistortionCoefficients" in batch.schema.names:
            assert not chunk.is_static
            rows += [cell[0] for cell in batch.column("simplecv.components.DistortionCoefficients").to_pylist()]
            frame_indices += batch.column("frame_index").to_pylist()

    assert static_values["model"] == "brown_conrady"
    coefficients_n14: np.ndarray = np.asarray(rows, dtype=np.float64)
    assert coefficients_n14.shape == (3, 14)
    assert frame_indices == [0, 1, 2], "the coefficient rows sit on frame_index too, beside the K rows"
    np.testing.assert_allclose(coefficients_n14, focal_scaled_coefficients(coefficients_n14[0].astype(np.float32), focal_ratios), rtol=1e-5)
    np.testing.assert_array_equal(coefficients_n14[:, 8:], 0.0)
