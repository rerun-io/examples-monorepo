"""Interpret Apple stream-10 distortion and fit its standard interop model."""

from dataclasses import dataclass

import cv2
import numpy as np
from jaxtyping import Float, Float32, Float64
from numpy import ndarray
from scipy.optimize import least_squares
from simplecv.camera_parameters import BrownConradyDistortion

FOCAL_POWERS_8: Float64[ndarray, "8"] = np.array([2.0, 4.0, 1.0, 1.0, 6.0, 2.0, 4.0, 6.0])
"""Focal-ratio power of each OpenCV term ``k1 k2 p1 p2 k3 k4 k5 k6`` that keeps one pixel distortion field.

OpenCV distorts normalized coordinates ``x = (u - cx) / f``. When the focal length changes by ``q``, a field fixed in
pixels needs each radial term scaled by ``q`` to the power of its ``r`` exponent (``k1, k4``: r², ``k2, k5``: r⁴,
``k3, k6``: r⁶; ``k4..k6`` are the rational denominator's terms) and the tangential ``p1, p2`` by ``q``.
"""


def focal_scaled_coefficients(coefficients_k: Float32[ndarray, "k"], focal_ratio_n: Float64[ndarray, "n"]) -> Float32[ndarray, "n k"]:
    """Rescale a Brown-Conrady fit to other focal lengths with the same pixel field (Apple's field is fixed in pixels).

    Args:
        coefficients_k: OpenCV-ordered coefficients ``k1 k2 p1 p2 k3 k4 k5 k6``, optionally followed by thin-prism and
            tilt terms, which must be zero (the Apple fit leaves them at zero).
        focal_ratio_n: Each frame's focal length divided by the focal length the fit was made at.

    Returns:
        One coefficient row per focal ratio.

    Raises:
        ValueError: If a thin-prism or tilt term is nonzero.
    """
    if np.any(coefficients_k[8:] != 0.0):
        raise ValueError("thin-prism and tilt terms are not rescaled; the Apple fit leaves them at zero")
    powers_k: Float64[ndarray, "k"] = np.zeros(len(coefficients_k))
    powers_k[:8] = FOCAL_POWERS_8
    return (coefficients_k[None, :] * focal_ratio_n[:, None] ** powers_k[None, :]).astype(np.float32)


@dataclass(frozen=True, slots=True)
class AppleRadialPolynomial:
    """Apple's eight-coefficient radial magnification polynomial."""

    coefficients_8: Float32[ndarray, "8"]
    """Percent magnification coefficients for normalized powers t² through t¹⁶."""

    def __post_init__(self) -> None:
        """Normalize and validate the coefficient vector."""
        coefficients_8: Float32[ndarray, "8"] = np.asarray(self.coefficients_8, dtype=np.float32).reshape(-1)
        if coefficients_8.shape != (8,) or not np.all(np.isfinite(coefficients_8)):
            raise ValueError("Apple radial calibration requires eight finite coefficients")
        object.__setattr__(self, "coefficients_8", coefficients_8)

    def distorted_to_rectified_radius(self, distorted_radius: Float32[ndarray, "..."]) -> Float32[ndarray, "..."]:
        """Apply the empirically selected distorted-to-rectified radial map.

        Args:
            distorted_radius: float32 radii normalized by the farthest reference-image corner, with arbitrary shape.

        Returns:
            float32 normalized rectified radii with the input shape.
        """
        radii: Float32[ndarray, "..."] = np.asarray(distorted_radius, dtype=np.float32)
        powers_8: Float32[ndarray, "8"] = (2.0 * np.arange(1, 9, dtype=np.float32)).astype(np.float32)
        magnification: Float32[ndarray, "..."] = (
            0.01 * np.sum(self.coefficients_8 * radii[..., None] ** powers_8, axis=-1)
        ).astype(np.float32, copy=False)
        rectified_radius: Float32[ndarray, "..."] = (radii * (1.0 + magnification)).astype(np.float32, copy=False)
        return rectified_radius

    def rectified_to_distorted_radius(self, rectified_radius: Float32[ndarray, "..."]) -> Float32[ndarray, "..."]:
        """Numerically invert the radial map for OpenCV destination-to-source remapping.

        Args:
            rectified_radius: float32 radii normalized by the farthest reference-image corner, with arbitrary shape.

        Returns:
            float32 normalized distorted radii with the input shape.
        """
        requested: Float32[ndarray, "..."] = np.asarray(rectified_radius, dtype=np.float32)
        sample_distorted_n: Float32[ndarray, "n_samples=100001"] = np.linspace(0.0, 1.25, 100_001, dtype=np.float32)
        sample_rectified_n: Float32[ndarray, "n_samples=100001"] = self.distorted_to_rectified_radius(sample_distorted_n)
        if np.any(sample_rectified_n[1:] <= sample_rectified_n[:-1]):
            raise ValueError("Apple radial polynomial is not invertible over the calibrated frame")
        if np.any(requested < 0.0) or np.any(requested > sample_rectified_n[-1]):
            raise ValueError("Requested rectified radius lies outside the invertible calibration domain")
        distorted_flat_n: Float32[ndarray, "n"] = np.interp(  # pyrefly: ignore[bad-assignment]
            requested.reshape(-1),
            sample_rectified_n,
            sample_distorted_n,
        ).astype(np.float32)
        distorted: Float32[ndarray, "..."] = distorted_flat_n.reshape(requested.shape)
        return distorted


FIT_GRID_PX: float = 32.0
"""Spacing of the points the fit is solved on: a smooth 8-term model needs no denser grid (4 px cost ~35x the time for the same residual)."""
CHECK_GRID_PX: float = 8.0
"""Spacing of the points the fitted model is checked on, wider grids would miss nothing a smooth model can do."""
DRIFT_TOLERANCE_PX: float = 0.05
"""Largest error a frame may inherit from a neighbouring frame's fit before it gets its own fit."""
DRIFT_CHECK_GRID_PX: float = 60.0
"""Spacing of the per-row drift check (and of a refit's own check): ~800 points, edges included."""


def apple_rectified_pixels(
    coefficients_8: Float[ndarray, "8"],
    center_reference_xy: Float[ndarray, "2"],
    reference_dimensions_wh: tuple[int, int],
    image_wh: tuple[int, int],
    distorted_n2: Float64[ndarray, "n 2"],
) -> Float64[ndarray, "n 2"]:
    """Apple's exact distorted-to-rectified field in native image pixels (radius normalized by the farthest reference corner)."""
    reference_per_image: float = reference_dimensions_wh[0] / image_wh[0]
    center_reference_2: Float64[ndarray, "2"] = np.asarray(center_reference_xy, dtype=np.float64)
    corners_reference_42: Float64[ndarray, "4 2"] = np.array(
        [[0.0, 0.0], [reference_dimensions_wh[0], 0.0], [0.0, reference_dimensions_wh[1]], [*map(float, reference_dimensions_wh)]]
    )
    radius_max_reference: float = float(np.max(np.linalg.norm(corners_reference_42 - center_reference_2, axis=1)))
    center_native_2: Float64[ndarray, "2"] = center_reference_2 / reference_per_image
    delta_n2: Float64[ndarray, "n 2"] = (distorted_n2 - center_native_2) * reference_per_image
    radii_n: Float64[ndarray, "n"] = np.linalg.norm(delta_n2, axis=1)
    model: AppleRadialPolynomial = AppleRadialPolynomial(np.asarray(coefficients_8, dtype=np.float32))
    mapped_n: Float64[ndarray, "n"] = np.asarray(model.distorted_to_rectified_radius((radii_n / radius_max_reference).astype(np.float32)), dtype=np.float64)
    scale_n: Float64[ndarray, "n"] = np.divide(mapped_n * radius_max_reference, radii_n, out=np.ones_like(radii_n), where=radii_n > 0.0)
    return center_native_2 + delta_n2 * scale_n[:, None] / reference_per_image


def _image_grid(image_wh: tuple[int, int], step_px: float) -> Float64[ndarray, "n 2"]:
    """Points every ``step_px`` across the image, last column and row included."""
    x_n: Float64[ndarray, "nx"] = np.unique(np.append(np.arange(0.0, image_wh[0], step_px), float(image_wh[0] - 1)))
    y_n: Float64[ndarray, "ny"] = np.unique(np.append(np.arange(0.0, image_wh[1], step_px), float(image_wh[1] - 1)))
    x_hw, y_hw = np.meshgrid(x_n, y_n)
    return np.stack([x_hw.reshape(-1), y_hw.reshape(-1)], axis=1)


@dataclass(frozen=True, slots=True)
class OpenCVRationalFit:
    """A validated OpenCV rational-model approximation of one Apple calibration."""

    distortion: BrownConradyDistortion
    """Rational radial and tangential terms; thin-prism and tilt terms remain zero."""
    K_33: Float32[ndarray, "3 3"]
    """Unchanged pinhole intrinsics whose principal point is the standard model's only center."""
    max_residual_px: float
    """Measured worst-case distorted-to-rectified error against the exact Apple field."""


def opencv_rational_from_apple(
    K_native_33: Float[ndarray, "3 3"],
    coefficients_8: Float[ndarray, "8"],
    distortion_center_reference_xy: Float[ndarray, "2"],
    reference_dimensions_wh: tuple[int, int],
    image_wh: tuple[int, int],
    initial_8: Float[ndarray, "8"] | None = None,
    fit_grid_px: float = FIT_GRID_PX,
    check_grid_px: float = CHECK_GRID_PX,
) -> OpenCVRationalFit:
    """Fit OpenCV's rational Brown-Conrady model around the pinhole principal point.

    The exact Apple field remains centered at Apple's distinct distortion center.
    Tangential terms model that small center offset while the returned K stays
    unchanged, matching simplecv's one-center pinhole convention. When the free
    rational denominator misbehaves over the frame (poles or a folded radius map
    — common on nearly-flat wide lenses), the fit falls back to the polynomial
    form with ``k4..k6 = 0``, which cannot misbehave that way by construction.

    Args:
        K_native_33: Floating-point native-resolution pinhole intrinsics shaped ``3 3``.
        coefficients_8: Floating-point Apple forward coefficients shaped ``8``.
        distortion_center_reference_xy: Floating-point Apple distortion center shaped ``2`` in reference pixels.
        reference_dimensions_wh: Calibration reference width and height.
        image_wh: Native image width and height at which to validate the fit.
        initial_8: A neighbouring frame's OpenCV coefficients for this K, to start from instead of solving from zero; the
            full solve runs anyway when the warm result is not a valid map.
        fit_grid_px: Spacing of the points the model is solved on.
        check_grid_px: Spacing of the points the reported residual is measured on.

    Returns:
        Validated simplecv Brown-Conrady distortion, the unchanged pinhole K, and
        the fit's measured worst-case residual in native pixels.

    Raises:
        ValueError: On anisotropic reference scaling, an invalid source map, or a
            fitted radius map that is not strictly increasing even in polynomial form.
    """
    width: int = image_wh[0]
    height: int = image_wh[1]
    reference_per_image_xy: Float64[ndarray, "2"] = np.array(
        [reference_dimensions_wh[0] / width, reference_dimensions_wh[1] / height], dtype=np.float64
    )
    if abs(reference_per_image_xy[0] - reference_per_image_xy[1]) > 1e-6 * reference_per_image_xy[0]:
        raise ValueError(f"Anisotropic reference scaling {reference_per_image_xy.tolist()} is unsupported")
    model: AppleRadialPolynomial = AppleRadialPolynomial(np.asarray(coefficients_8, dtype=np.float32))
    apple_center_reference_xy: Float64[ndarray, "2"] = np.asarray(distortion_center_reference_xy, dtype=np.float64)
    K_native: Float64[ndarray, "3 3"] = np.asarray(K_native_33, dtype=np.float64)
    fit_center_native_xy: Float64[ndarray, "2"] = K_native[:2, 2].copy()
    corners_reference_42: Float64[ndarray, "4 2"] = np.array(
        [[0.0, 0.0], [reference_dimensions_wh[0], 0.0], [0.0, reference_dimensions_wh[1]], [*map(float, reference_dimensions_wh)]],
        dtype=np.float64,
    )
    radius_max_reference: float = float(np.max(np.linalg.norm(corners_reference_42 - apple_center_reference_xy, axis=1)))
    focal_fit_px: float = radius_max_reference / float(reference_per_image_xy[0])

    def apple_rectified(distorted_n2: Float64[ndarray, "n 2"]) -> Float64[ndarray, "n 2"]:
        return apple_rectified_pixels(model.coefficients_8, apple_center_reference_xy, reference_dimensions_wh, image_wh, distorted_n2)

    def rational_distorted(
        rectified_n2: Float64[ndarray, "n 2"], distortion_8: Float64[ndarray, "8"]
    ) -> Float64[ndarray, "n 2"]:
        """Evaluate OpenCV's rational forward field around the pinhole center."""
        normalized_n2: Float64[ndarray, "n 2"] = (rectified_n2 - fit_center_native_xy) / focal_fit_px
        x_n: Float64[ndarray, "n"] = normalized_n2[:, 0]
        y_n: Float64[ndarray, "n"] = normalized_n2[:, 1]
        r2_n: Float64[ndarray, "n"] = np.sum(np.square(normalized_n2), axis=1)
        numerator_n: Float64[ndarray, "n"] = 1.0 + distortion_8[0] * r2_n + distortion_8[1] * r2_n**2 + distortion_8[4] * r2_n**3
        denominator_n: Float64[ndarray, "n"] = 1.0 + distortion_8[5] * r2_n + distortion_8[6] * r2_n**2 + distortion_8[7] * r2_n**3
        radial_n: Float64[ndarray, "n"] = numerator_n / denominator_n
        tangential_n2: Float64[ndarray, "n 2"] = np.stack(
            [
                2.0 * distortion_8[2] * x_n * y_n + distortion_8[3] * (r2_n + 2.0 * x_n**2),
                distortion_8[2] * (r2_n + 2.0 * y_n**2) + 2.0 * distortion_8[3] * x_n * y_n,
            ],
            axis=1,
        )
        return fit_center_native_xy + focal_fit_px * (normalized_n2 * radial_n[:, None] + tangential_n2)

    distorted_fit_n2: Float64[ndarray, "n 2"] = _image_grid(image_wh, fit_grid_px)
    rectified_fit_n2: Float64[ndarray, "n 2"] = apple_rectified(distorted_fit_n2)

    def residuals(distortion_8: Float64[ndarray, "8"]) -> Float64[ndarray, "m"]:
        """Return forward-direction component residuals on the fit grid."""
        return (rational_distorted(rectified_fit_n2, distortion_8) - distorted_fit_n2).reshape(-1)

    corners_native_42: Float64[ndarray, "4 2"] = np.array(
        [[0.0, 0.0], [width - 1.0, 0.0], [0.0, height - 1.0], [width - 1.0, height - 1.0]], dtype=np.float64
    )
    rectified_corners_42: Float64[ndarray, "4 2"] = apple_rectified(corners_native_42)
    radius_domain: float = float(np.max(np.linalg.norm(rectified_corners_42 - fit_center_native_xy, axis=1))) / focal_fit_px
    r2_probe_n: Float64[ndarray, "n=4096"] = np.square(np.linspace(0.0, 1.05 * radius_domain, 4096))
    probe_n2: Float64[ndarray, "n=4096 2"] = np.stack(
        [fit_center_native_xy[0] + np.sqrt(r2_probe_n) * focal_fit_px, np.full(r2_probe_n.shape, fit_center_native_xy[1])], axis=1
    )

    def frame_map_is_valid(distortion_8: Float64[ndarray, "8"]) -> bool:
        """True when the denominator stays positive and the radius map strictly increases over the frame."""
        denominator_probe_n: Float64[ndarray, "n=4096"] = (
            1.0 + distortion_8[5] * r2_probe_n + distortion_8[6] * r2_probe_n**2 + distortion_8[7] * r2_probe_n**3
        )
        if np.any(denominator_probe_n <= 0.0):
            return False
        distorted_radii_n: Float64[ndarray, "n=4096"] = np.linalg.norm(
            rational_distorted(probe_n2, distortion_8) - fit_center_native_xy, axis=1
        )
        return not np.any(np.diff(distorted_radii_n) <= 0.0)

    ratio: float = float(K_native[0, 0]) / focal_fit_px
    warm_8: Float64[ndarray, "8"] | None = None
    if initial_8 is not None:
        start_8: Float64[ndarray, "8"] = np.asarray(initial_8, dtype=np.float64) / ratio**FOCAL_POWERS_8
        if np.all(start_8[5:] == 0.0):  # a polynomial-form neighbour: stay in that form
            poly_start_5: Float64[ndarray, "5"] = least_squares(lambda k_5: residuals(np.r_[k_5, 0.0, 0.0, 0.0]), start_8[:5], method="lm", xtol=1e-8).x
            warm_8 = np.r_[poly_start_5, 0.0, 0.0, 0.0]
        else:
            warm_8 = least_squares(residuals, start_8, method="lm", xtol=1e-8).x
    distortion_fit_8: Float64[ndarray, "8"]
    if warm_8 is not None and frame_map_is_valid(warm_8):
        distortion_fit_8 = warm_8
    else:
        brown_3: Float64[ndarray, "3"] = least_squares(
            lambda k_3: residuals(np.array([k_3[0], k_3[1], 0.0, 0.0, k_3[2], 0.0, 0.0, 0.0])),
            np.zeros(3),
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-13,
        ).x
        distortion_fit_8 = least_squares(
            residuals,
            np.array([brown_3[0], brown_3[1], 0.0, 0.0, brown_3[2], 0.0, 0.0, 0.0]),
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-13,
        ).x
        if not frame_map_is_valid(distortion_fit_8):
            poly_5: Float64[ndarray, "5"] = least_squares(
                lambda k_5: residuals(np.array([k_5[0], k_5[1], k_5[2], k_5[3], k_5[4], 0.0, 0.0, 0.0])),
                np.array([brown_3[0], brown_3[1], 0.0, 0.0, brown_3[2]]),
                ftol=1e-13,
                xtol=1e-13,
                gtol=1e-13,
            ).x
            distortion_fit_8 = np.array([poly_5[0], poly_5[1], poly_5[2], poly_5[3], poly_5[4], 0.0, 0.0, 0.0])
            if not frame_map_is_valid(distortion_fit_8):
                raise ValueError("Fitted polynomial radius map is not strictly increasing over the calibrated frame")

    K_fit_33: Float64[ndarray, "3 3"] = np.array(
        [[focal_fit_px, 0.0, fit_center_native_xy[0]], [0.0, focal_fit_px, fit_center_native_xy[1]], [0.0, 0.0, 1.0]]
    )
    distorted_check_n2: Float64[ndarray, "n 2"] = _image_grid(image_wh, check_grid_px)
    criteria: tuple[int, int, float] = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-13)
    rectified_check_n12: Float64[ndarray, "n 1 2"] = cv2.undistortPoints(  # pyrefly: ignore  # no-matching-overload
        distorted_check_n2.reshape(-1, 1, 2), K_fit_33, distortion_fit_8, P=K_fit_33, criteria=criteria
    )
    max_residual_px: float = float(
        np.max(np.linalg.norm(rectified_check_n12.reshape(-1, 2) - apple_rectified(distorted_check_n2), axis=1))
    )

    distortion_physical_8: Float64[ndarray, "8"] = distortion_fit_8 * ratio**FOCAL_POWERS_8
    distortion: BrownConradyDistortion = BrownConradyDistortion(
        k1=float(distortion_physical_8[0]),
        k2=float(distortion_physical_8[1]),
        p1=float(distortion_physical_8[2]),
        p2=float(distortion_physical_8[3]),
        k3=float(distortion_physical_8[4]),
        k4=float(distortion_physical_8[5]),
        k5=float(distortion_physical_8[6]),
        k6=float(distortion_physical_8[7]),
    )
    return OpenCVRationalFit(distortion=distortion, K_33=K_native.astype(np.float32), max_residual_px=max_residual_px)


@dataclass(frozen=True, slots=True)
class PerFrameFit:
    """OpenCV coefficients for every pinhole row of a camera whose Apple calibration changes during a capture."""

    coefficients_n8: Float64[ndarray, "n 8"]
    """``k1 k2 p1 p2 k3 k4 k5 k6`` per row, for that row's K."""
    refits: int
    """Rows that needed their own fit; every other row inherits its predecessor's fit, rescaled to its focal length."""
    max_error_px: float
    """Worst error against a row's own Apple field over all rows (fit residual for refitted rows)."""


def per_frame_coefficients(
    K_n33: Float[ndarray, "n 3 3"],
    coefficients_n8: Float[ndarray, "n 8"],
    centers_reference_n2: Float[ndarray, "n 2"],
    reference_dimensions_wh: tuple[int, int],
    image_wh: tuple[int, int],
    tolerance_px: float = DRIFT_TOLERANCE_PX,
) -> PerFrameFit:
    """Fit Apple's per-frame calibration to OpenCV coefficients for every row, refitting only where the inherited fit drifts.

    Focus moves the lens, so both the focal length and Apple's polynomial change during a capture. Each row first inherits
    the previous fit rescaled to its own focal length (``focal_scaled_coefficients``); a coarse grid check against the
    row's own Apple field decides whether that is within ``tolerance_px`` (or 25% over what the model reached on the
    frame it was fitted on), and a warm-started fit replaces it when not.
    """
    check_n2: Float64[ndarray, "m 2"] = _image_grid(image_wh, DRIFT_CHECK_GRID_PX)
    rows: int = len(K_n33)
    out_n8: Float64[ndarray, "n 8"] = np.empty((rows, 8), dtype=np.float64)
    fit_row: int = 0
    fit_8: Float64[ndarray, "8"] = np.zeros(8)
    fit_error_px: float = 0.0
    refits: int = 0
    max_error_px: float = 0.0
    for row in range(rows):
        K_33: Float64[ndarray, "3 3"] = np.asarray(K_n33[row], dtype=np.float64)
        candidate_8: Float64[ndarray, "8"] | None = None
        if row > 0:
            candidate_8 = fit_8 * (K_33[0, 0] / K_n33[fit_row][0, 0]) ** FOCAL_POWERS_8
            rectified_n2 = cv2.undistortPoints(check_n2.reshape(-1, 1, 2), K_33, candidate_8, P=K_33).reshape(-1, 2)  # pyrefly: ignore  # no-matching-overload
            apple_n2 = apple_rectified_pixels(coefficients_n8[row], centers_reference_n2[row], reference_dimensions_wh, image_wh, check_n2)
            error_px: float = float(np.max(np.linalg.norm(rectified_n2 - apple_n2, axis=1)))
            # A frame the model fits only to e px (a polynomial fallback) cannot hand on better than e: allow 25% over it.
            if error_px <= max(tolerance_px, 1.25 * fit_error_px):
                out_n8[row] = candidate_8
                max_error_px = max(max_error_px, error_px)
                continue
            refits += 1
        # A refit starts from its neighbour's fit, so the drift grid is enough to solve and check it on; a cold fit uses the fine grids.
        fit_grid_px, check_grid_px = (FIT_GRID_PX, CHECK_GRID_PX) if candidate_8 is None else (DRIFT_CHECK_GRID_PX, DRIFT_CHECK_GRID_PX)
        fit: OpenCVRationalFit = opencv_rational_from_apple(
            K_33, coefficients_n8[row], centers_reference_n2[row], reference_dimensions_wh, image_wh, candidate_8, fit_grid_px, check_grid_px
        )
        if candidate_8 is not None and fit.max_residual_px > tolerance_px:  # the warm start may have settled poorly: also solve from zero
            cold: OpenCVRationalFit = opencv_rational_from_apple(K_33, coefficients_n8[row], centers_reference_n2[row], reference_dimensions_wh, image_wh)
            fit = min(fit, cold, key=lambda candidate: candidate.max_residual_px)
        d = fit.distortion
        fit_8 = np.array([d.k1, d.k2, d.p1, d.p2, d.k3, d.k4, d.k5, d.k6])
        fit_row = row
        fit_error_px = fit.max_residual_px
        out_n8[row] = fit_8
        max_error_px = max(max_error_px, fit_error_px)
    return PerFrameFit(coefficients_n8=out_n8, refits=refits, max_error_px=max_error_px)
