from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow as pa
import rerun as rr
from jaxtyping import Bool, Float, Int, Integer, UInt8, UInt32
from numpy import ndarray
from numpy.typing import ArrayLike
from typing_extensions import Self

from simplecv.camera_parameters import (
    BrownConradyDistortion,
    Fisheye62Parameters,
    KannalaBrandtDistortion,
    MeiParameters,
    PinholeParameters,
)


def confidence_scores_to_rgb(
    confidence_scores: Float[ndarray, "n_frames n_kpts 1"],
) -> UInt8[ndarray, "n_frames n_kpts 3"]:
    """Converts confidence scores to RGB colors using a Red-Yellow-Green gradient.

    The color mapping is as follows:
    - A confidence score of 0.0 is mapped to Red (255, 0, 0).
    - A confidence score of 0.5 is mapped to Yellow (255, 255, 0).
    - A confidence score of 1.0 is mapped to Green (0, 255, 0).
    Scores are linearly interpolated between these points. Values outside the
    [0.0, 1.0] range will be clipped by the function.

        confidence_scores (Float32[ndarray, "n_frames n_kpts 1"]):
            A NumPy array of shape (n_frames, n_kpts, 1) containing
            confidence values. Values are typically between 0.0 and 1.0.

        UInt8[ndarray, "n_frames n_kpts 3"]:
            A NumPy array of shape (n_frames, n_kpts, 3) containing
            the corresponding RGB colors as uint8 values. Each color is
            represented as an array of three integers [R, G, B]."""
    n_frames, n_kpts, _ = confidence_scores.shape
    clipped_confidences: Float[ndarray, "n_frames n_kpts 1"] = np.clip(confidence_scores, a_min=0.0, a_max=1.0)
    clipped_confidences: Float[ndarray, "n_frames n_kpts"] = np.squeeze(clipped_confidences, axis=-1)
    safe_confidences: Float[ndarray, "n_frames n_kpts"] = np.nan_to_num(clipped_confidences, nan=0.0)

    colors: UInt8[ndarray, "n_frames n_kpts 3"] = np.zeros((n_frames, n_kpts, 3), dtype=np.uint8)
    # Segment A: red → yellow for conf ≤ 0.5
    mask_low = safe_confidences <= 0.5
    if mask_low.any():
        t_low = safe_confidences[mask_low] * 2.0  # 0‥1
        colors[..., 0][mask_low] = 255  # red fixed
        colors[..., 1][mask_low] = (t_low * 255).astype(np.uint8)

    # Segment B: yellow → green for conf > 0.5
    mask_high = ~mask_low
    if mask_high.any():
        t_high = (safe_confidences[mask_high] - 0.5) * 2.0
        colors[..., 0][mask_high] = ((1.0 - t_high) * 255).astype(np.uint8)
        colors[..., 1][mask_high] = 255  # green fixed

    # blue channel remains 0
    return colors


def confidence_scores_to_rgba_u32(
    scores: Float[ndarray, "n"],
    color_range: tuple[float, float] = (0.0, 1.0),
) -> UInt32[ndarray, "n"]:
    """Map confidence scores to packed ``0xRRGGBBFF`` uint32 RGBA matching ``confidence_scores_to_rgb``.

    Passing pre-packed ``uint32`` colors into ``Points{2,3}DWithConfidence.columns`` avoids Rerun's
    ``u8_array_to_rgba`` per-call int64 allocation and copy while writing bit-identical colors.

    Args:
        scores: Flattened confidence scores ``Float[ndarray, "n"]``.
        color_range: ``(low, high)`` bounds stretched to red (0.0) -> yellow (0.5) -> green (1.0).

    Returns:
        Packed ``UInt32[ndarray, "n"]`` RGBA colors.
    """
    low: float = color_range[0]
    high: float = color_range[1]
    scaled: Float[ndarray, "n"] = (
        scores
        if (low == 0.0 and high == 1.0)
        else ((scores - np.float32(low)) / np.float32(high - low)).astype(np.float32)
    )
    ones: Bool[ndarray, "n"] = scaled == np.float32(1.0)
    zeros: Bool[ndarray, "n"] = scaled == np.float32(0.0)
    if bool(np.all(ones | zeros)):
        return np.where(ones, np.uint32(0x00FF00FF), np.uint32(0xFF0000FF))
    clipped: Float[ndarray, "n"] = np.clip(scaled, np.float32(0.0), np.float32(1.0))
    out: UInt32[ndarray, "n"] = np.full(clipped.shape, np.uint32(0xFF0000FF), dtype=np.uint32)
    nonzero: Bool[ndarray, "n"] = clipped > np.float32(0.0)
    if np.any(nonzero):
        nz_idx: Int[ndarray, "m"] = np.flatnonzero(nonzero)
        c: Float[ndarray, "m"] = clipped[nz_idx]
        low_half: Bool[ndarray, "m"] = c <= np.float32(0.5)
        if np.any(low_half):
            g_low: UInt32[ndarray, "k"] = ((c[low_half] * 2.0) * 255).astype(np.uint8).astype(np.uint32)
            out[nz_idx[low_half]] = np.uint32(0xFF0000FF) | (g_low << np.uint32(16))
        high_half: Bool[ndarray, "m"] = ~low_half
        if np.any(high_half):
            r_high: UInt32[ndarray, "k"] = ((1.0 - (c[high_half] - 0.5) * 2.0) * 255).astype(np.uint8).astype(np.uint32)
            out[nz_idx[high_half]] = (r_high << np.uint32(24)) | np.uint32(0x00FF00FF)
    return out


def _confidence_component_descriptor(
    archetype_name: str,
    field_name: str = "confidences",
    *,
    component_type: str = "simplecv.components.KeypointConfidence",
) -> rr.ComponentDescriptor:
    component: str = f"{archetype_name}:{field_name}"
    return rr.ComponentDescriptor(
        component=component,
        archetype=archetype_name,
        component_type=component_type,
    )


class ConfidenceBatch(rr.ComponentBatchMixin):
    """A batch of confidence data."""

    def __init__(self, confidence: Float[ndarray, "..."]) -> None:
        self.confidence = confidence

    def component_descriptor(self) -> rr.ComponentDescriptor:
        """The descriptor of the custom component."""
        return rr.ComponentDescriptor(
            "simplecv.components.KeypointConfidence",
            component_type="simplecv.components.KeypointConfidence",
        )

    def as_arrow_array(self) -> pa.Array:
        """The arrow batch representing the custom component."""
        return pa.array(self.confidence, type=pa.float32())


class AverageConfidenceBatch(rr.ComponentBatchMixin):
    """A batch containing one or more average confidence values."""

    def __init__(
        self,
        average_confidence: float | Float[ndarray, "n"],
    ) -> None:
        average_conf_array: Float[ndarray, "n"] = np.atleast_1d(np.asarray(average_confidence, dtype=np.float32))
        self.average_confidence: Float[ndarray, "n"] = average_conf_array

    def component_descriptor(self) -> rr.ComponentDescriptor:
        """Descriptor for the average confidence component."""
        return rr.ComponentDescriptor(
            "simplecv.components.KeypointConfidenceMean",
            component_type="simplecv.components.KeypointConfidenceMean",
        )

    def as_arrow_array(self) -> pa.Array:
        """Arrow representation of the average confidence value."""
        return pa.array(self.average_confidence, type=pa.float32())


def _flatten_confidences(confidences: Float[ndarray, "..."]) -> Float[ndarray, "n"]:
    conf_array: Float[ndarray, "..."] = np.asarray(confidences, dtype=np.float32)
    if conf_array.ndim > 1:
        conf_array = conf_array.reshape(-1)
    return conf_array.astype(np.float32, copy=False)


def _segment_nanmean(values: Float[ndarray, "n"], lengths: Int[ndarray, "m"]) -> Float[ndarray, "m"]:
    """Per-segment NaN-aware mean over a flat array partitioned by ``lengths``.

    Empty segments and all-NaN segments yield NaN, matching ``np.nanmean`` on the
    valid entries. A fast vectorized path handles equal-length segments (the
    common keypoint-per-frame case); a ``reduceat`` path covers ragged and
    zero-length segments without a Python loop.

    Args:
        values (Float[np.ndarray, "n"]): Flat confidence values across all segments.
        lengths (Int[np.ndarray, "m"]): Contiguous segment lengths summing to ``n``.

    Returns:
        Float[np.ndarray, "m"]: Per-segment NaN-aware means (float32).
    """
    m: int = int(lengths.shape[0])
    if m == 0:
        return np.empty(0, dtype=np.float32)

    uniform_len: int = int(lengths[0])
    if uniform_len > 0 and bool(np.all(lengths == uniform_len)):
        # Fast path: IEEE-754 mean propagates any NaN into the m-element result, skipping float64 copy when NaN-free.
        reshaped: Float[ndarray, "m uniform_len"] = values.reshape(m, uniform_len)
        avg_f64: Float[ndarray, "m"] = reshaped.mean(axis=1, dtype=np.float64)
        if not bool(np.isnan(avg_f64).any()):
            return avg_f64.astype(np.float32)
        finite_mask_2d: ndarray = ~np.isnan(reshaped)
        seg_counts: Int[ndarray, "m"] = finite_mask_2d.sum(axis=1)
        seg_sums: Float[ndarray, "m"] = np.where(finite_mask_2d, reshaped, np.float64(0.0)).sum(axis=1, dtype=np.float64)
        averages: Float[ndarray, "m"] = np.full(m, np.nan, dtype=np.float32)
        nonzero: ndarray = seg_counts > 0
        averages[nonzero] = (seg_sums[nonzero] / seg_counts[nonzero]).astype(np.float32)
        return averages

    averages = np.full(m, np.nan, dtype=np.float32)
    finite_mask: ndarray = ~np.isnan(values)
    # Accumulate in float64 so the per-segment mean is deterministic and does not
    # depend on float32 reduction order (this is only an auxiliary display scalar).
    filled: Float[ndarray, "n"] = np.where(finite_mask, values, np.float64(0.0)).astype(np.float64)

    # General path: contiguous segments of arbitrary (possibly zero) length.
    offsets: Int[ndarray, "m_plus_one"] = np.concatenate(
        (np.array([0], dtype=np.int64), np.cumsum(lengths, dtype=np.int64))
    )
    nonempty: ndarray = lengths > 0
    if not bool(np.any(nonempty)):
        return averages
    safe_starts: Int[ndarray, "k"] = offsets[:-1][nonempty]
    seg_sums = np.add.reduceat(filled, safe_starts)
    seg_counts = np.add.reduceat(finite_mask.astype(np.int64), safe_starts)
    averages[nonempty] = np.where(seg_counts > 0, seg_sums / np.maximum(seg_counts, 1), np.nan).astype(np.float32)
    return averages


class _ConfidenceAwareColumnList(rr.ComponentColumnList):
    """Extend a column list with confidence and per-frame averages for send_columns.

    The helper mirrors the built-in archetype column helpers while quietly
    appending the extra confidence-related components before partitioning.
    """

    def __init__(
        self,
        base_columns: rr.ComponentColumnList,
        confidences: Float[ndarray, "n"] | None,
        confidence_descriptor: rr.ComponentDescriptor,
        average_descriptor: rr.ComponentDescriptor,
        *,
        average_confidences: Float[ndarray, "m"] | None = None,
    ) -> None:
        base_list: list[rr.ComponentColumn] = list(base_columns)
        self._average_descriptor: rr.ComponentDescriptor = average_descriptor
        self._provided_average: Float[ndarray, "m"] | None = (
            None if average_confidences is None else np.asarray(average_confidences, dtype=np.float32).reshape(-1)
        )
        if confidences is None:
            self._raw_confidences: Float[ndarray, "0"] | None = None
            super().__init__(base_list)
            return

        raw_conf: Float[ndarray, "n"] = _flatten_confidences(confidences)
        self._raw_confidences = raw_conf
        base_list.append(rr.ComponentColumn(confidence_descriptor, ConfidenceBatch(raw_conf)))
        super().__init__(base_list)

    def partition(self, lengths: ArrayLike) -> rr.ComponentColumnList:
        partitioned: rr.ComponentColumnList = super().partition(lengths)
        if self._raw_confidences is None:
            return partitioned

        lengths_arr: Int[ndarray, "m"] = np.asarray(lengths, dtype=np.int64)
        total_length: int = int(lengths_arr.sum())
        if total_length != int(self._raw_confidences.size):
            raise ValueError("Sum of partition lengths does not match number of confidences.")

        if self._provided_average is not None:
            if self._provided_average.shape[0] != lengths_arr.shape[0]:
                raise ValueError("Provided average confidences must match number of partitions.")
            averages = self._provided_average.astype(np.float32, copy=False)
        else:
            averages = _segment_nanmean(self._raw_confidences, lengths_arr)

        avg_column = rr.ComponentColumn(
            self._average_descriptor,
            AverageConfidenceBatch(averages),
            lengths=np.ones_like(averages, dtype=np.int32),
        )

        columns_with_average: list[rr.ComponentColumn] = list(partitioned)
        columns_with_average.append(avg_column)
        return rr.ComponentColumnList(columns_with_average)


class Points2DWithConfidence(rr.AsComponents):
    """Custom Points2D archetype with per-keypoint and average confidences.

    When ``colors`` is omitted, point colors are derived from ``confidences``
    with the shared red -> yellow -> green gradient, so per-point colors and the
    logged confidence components can never disagree.
    """

    def __init__(
        self: Any,
        positions: Float[ndarray, "n_kpts 2"],
        confidences: Float[ndarray, "n_kpts"],
        class_ids: int | None = None,
        keypoint_ids: list[int] | Integer[ndarray, "n_kpts"] | None = None,
        show_labels: bool | Int[ndarray, "..."] = False,
        colors: UInt8[ndarray, "n_kpts 3"] | None = None,
        radii: float | None = None,
    ) -> None:
        show_labels_bool: bool = bool(np.all(show_labels)) if np.size(show_labels) else bool(show_labels)
        confidences_arr: Float[ndarray, "n_kpts"] = np.asarray(confidences, dtype=np.float32)
        if colors is None:
            colors = confidence_scores_to_rgb(confidences_arr[None, :, None])[0]
        self.points2d = rr.Points2D(
            positions=positions,
            class_ids=class_ids,
            keypoint_ids=keypoint_ids,
            show_labels=show_labels_bool,
            colors=colors,
            radii=radii,
        )
        self._include_confidence: bool = True
        confidence_descriptor: rr.ComponentDescriptor = _confidence_component_descriptor(
            "simplecv.KeypointConfidence2D"
        )
        average_descriptor: rr.ComponentDescriptor = _confidence_component_descriptor(
            "simplecv.KeypointConfidence2D",
            field_name="average_confidence",
            component_type="simplecv.components.KeypointConfidenceMean",
        )
        mean_confidence: float = float(np.nanmean(confidences_arr)) if confidences_arr.size else float("nan")
        self.confidences = ConfidenceBatch(confidences_arr).described(confidence_descriptor)
        self.average_confidence = AverageConfidenceBatch(mean_confidence).described(average_descriptor)

    def as_component_batches(self) -> list[rr.DescribedComponentBatch]:
        batches: list[rr.DescribedComponentBatch] = list(self.points2d.as_component_batches())
        if self._include_confidence:
            batches.extend([self.confidences, self.average_confidence])
        return batches

    @classmethod
    def columns(
        cls,
        *,
        positions: Float[ndarray, "n 2"] | None = None,
        confidences: Float[ndarray, "n"] | None = None,
        average_confidences: Float[ndarray, "m"] | None = None,
        class_ids: Int[ndarray, "n"] | int | None = None,
        keypoint_ids: Integer[ndarray, "n"] | list[int] | None = None,
        show_labels: bool | ndarray | None = None,
        colors: UInt8[ndarray, "n 3"] | UInt32[ndarray, "n"] | None = None,
        radii: float | Float[ndarray, "n"] | None = None,
    ) -> rr.ComponentColumnList:
        """Return column components mirroring `rr.Points2D.columns` plus confidences.

        Inputs are already flattened to `(n_frames * n_kpts)` by the caller so the
        returned list can be partitioned with per-frame lengths before handing it
        to `rr.send_columns`.

        Unlike ``__init__``, this columnar path derives NO default colors when
        ``colors`` is omitted: exoego ingest deliberately passes no colors here
        so annotation-context class colors win (quest3_oakd_loader,
        ingest_exoego_recording). Do not "fix" the asymmetry.
        """
        show_labels_param: list[bool] | None = (
            None if show_labels is None else [bool(np.all(show_labels)) if np.size(show_labels) else bool(show_labels)]
        )

        base_columns: rr.ComponentColumnList = rr.Points2D.columns(
            positions=positions,
            radii=radii,
            colors=colors,
            show_labels=show_labels_param,
            class_ids=class_ids,
            keypoint_ids=keypoint_ids,
        )

        confidence_descriptor: rr.ComponentDescriptor = _confidence_component_descriptor(
            "simplecv.KeypointConfidence2D"
        )
        average_descriptor: rr.ComponentDescriptor = _confidence_component_descriptor(
            "simplecv.KeypointConfidence2D",
            field_name="average_confidence",
            component_type="simplecv.components.KeypointConfidenceMean",
        )

        if confidences is None and average_confidences is None:
            return base_columns

        return _ConfidenceAwareColumnList(
            base_columns,
            confidences,
            confidence_descriptor,
            average_descriptor,
            average_confidences=average_confidences,
        )

    @classmethod
    def from_fields(cls, **fields: Any) -> Self:
        """Create a static placeholder matching `rr.Points2D.from_fields`.

        The returned instance excludes confidence data so it can be safely logged
        as a static archetype while columnar updates provide the dynamic values.
        """
        instance = cls.__new__(cls)
        instance.points2d = rr.Points2D.from_fields(**fields)
        instance._include_confidence = False
        confidence_descriptor: rr.ComponentDescriptor = _confidence_component_descriptor(
            "simplecv.KeypointConfidence2D"
        )
        average_descriptor: rr.ComponentDescriptor = _confidence_component_descriptor(
            "simplecv.KeypointConfidence2D",
            field_name="average_confidence",
            component_type="simplecv.components.KeypointConfidenceMean",
        )
        empty_conf: Float[ndarray, "0"] = np.empty(0, dtype=np.float32)
        instance.confidences = ConfidenceBatch(empty_conf).described(confidence_descriptor)
        instance.average_confidence = AverageConfidenceBatch(empty_conf).described(average_descriptor)
        return instance


# ---- Camera distortion components -------------------------------------------

_DISTORTION_MODEL_COMPONENT: str = "simplecv.components.DistortionModel"
_DISTORTION_COEFF_COMPONENT: str = "simplecv.components.DistortionCoefficients"
_INVERSE_DISTORTION_COEFF_COMPONENT: str = "simplecv.components.InverseDistortionCoefficients"


def _distortion_component_descriptor(component: str) -> rr.ComponentDescriptor:
    return rr.ComponentDescriptor(component=component, component_type=component)


class DistortionModelBatch(rr.ComponentBatchMixin):
    """Single-string distortion model identifier (e.g., 'brown_conrady')."""

    def __init__(self, model: str) -> None:
        self.model = model

    def component_descriptor(self) -> rr.ComponentDescriptor:
        return _distortion_component_descriptor(_DISTORTION_MODEL_COMPONENT)

    def as_arrow_array(self) -> pa.Array:
        return pa.array([self.model], type=pa.string())


class DistortionCoefficientsBatch(rr.ComponentBatchMixin):
    """Variable-length vector of distortion coefficients."""

    def __init__(self, coefficients: Float[ndarray, "n"]) -> None:
        coeffs_arr: Float[ndarray, "n"] = np.asarray(coefficients, dtype=np.float32).reshape(-1)
        self.coefficients: Float[ndarray, "n"] = coeffs_arr

    def component_descriptor(self) -> rr.ComponentDescriptor:
        return _distortion_component_descriptor(_DISTORTION_COEFF_COMPONENT)

    def as_arrow_array(self) -> pa.Array:
        coeff_list = self.coefficients.tolist()
        return pa.array([coeff_list], type=pa.list_(pa.float32()))


class InverseDistortionCoefficientsBatch(DistortionCoefficientsBatch):
    """Variable-length vector of inverse distortion coefficients."""

    def component_descriptor(self) -> rr.ComponentDescriptor:
        return _distortion_component_descriptor(_INVERSE_DISTORTION_COEFF_COMPONENT)


class CameraDistortion(rr.AsComponents):
    """Bundle distortion model + coefficients as custom components."""

    def __init__(
        self,
        model: str,
        coefficients: Float[ndarray, "n"],
        inverse_coefficients: Float[ndarray, "n_inverse"] | None = None,
    ) -> None:
        self.model: str = model
        coeffs_arr: Float[ndarray, "n"] = np.asarray(coefficients, dtype=np.float32).reshape(-1)
        self.coefficients: Float[ndarray, "n"] = coeffs_arr
        self.inverse_coefficients: Float[ndarray, "n_inverse"] | None = (
            None if inverse_coefficients is None else np.asarray(inverse_coefficients, dtype=np.float32).reshape(-1)
        )

    def as_component_batches(self) -> list[rr.DescribedComponentBatch]:
        model_batch: DistortionModelBatch = DistortionModelBatch(self.model)
        coeff_batch: DistortionCoefficientsBatch = DistortionCoefficientsBatch(self.coefficients)
        batches: list[rr.DescribedComponentBatch] = [
            model_batch.described(model_batch.component_descriptor()),
            coeff_batch.described(coeff_batch.component_descriptor()),
        ]
        if self.inverse_coefficients is not None:
            inverse_batch: InverseDistortionCoefficientsBatch = InverseDistortionCoefficientsBatch(self.inverse_coefficients)
            batches.append(inverse_batch.described(inverse_batch.component_descriptor()))
        return batches


class PinholeWithDistortion(rr.AsComponents):
    """Wrap standard Pinhole archetype while appending custom distortion components."""

    def __init__(self, pinhole: rr.archetypes.Pinhole, distortion: CameraDistortion | None) -> None:
        self.pinhole = pinhole
        self.distortion = distortion

    def as_component_batches(self) -> list[rr.DescribedComponentBatch]:
        batches: list[rr.DescribedComponentBatch] = list(self.pinhole.as_component_batches())
        if self.distortion is not None:
            batches.extend(self.distortion.as_component_batches())
        return batches

    @classmethod
    def from_camera(
        cls,
        camera: PinholeParameters | Fisheye62Parameters | MeiParameters,
        *,
        image_plane_distance: float | int = 0.5,
        include_distortion: bool = True,
    ) -> "PinholeWithDistortion":
        if isinstance(camera, MeiParameters):
            # The viewer gets the paraxial pinhole; the model's own intrinsics ride in the coefficients (exoego:v2 section 4).
            intrinsics = camera.paraxial_intrinsics()
            model, coefficients = camera.catalog_distortion()
            return cls(
                pinhole=rr.Pinhole(
                    image_from_camera=intrinsics.k_matrix,
                    height=intrinsics.height,
                    width=intrinsics.width,
                    camera_xyz=rr.ViewCoordinates.RDF,
                    image_plane_distance=image_plane_distance,
                ),
                distortion=CameraDistortion(model=model, coefficients=coefficients) if include_distortion else None,
            )
        if camera.intrinsics.camera_conventions == "RDF":
            view_coords = rr.ViewCoordinates.RDF
        elif camera.intrinsics.camera_conventions == "RUB":
            view_coords = rr.ViewCoordinates.RUB
        else:
            raise ValueError(f"Unsupported camera convention: {camera.intrinsics.camera_conventions}")

        pinhole = rr.Pinhole(
            image_from_camera=camera.intrinsics.k_matrix,
            height=camera.intrinsics.height,
            width=camera.intrinsics.width,
            camera_xyz=view_coords,
            image_plane_distance=image_plane_distance,
        )

        distortion_obj: CameraDistortion | None = None
        if include_distortion:
            dist: BrownConradyDistortion | KannalaBrandtDistortion | None = camera.distortion
            if isinstance(dist, BrownConradyDistortion):
                # Fixed Brown–Conrady ordering for clarity:
                # [k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, tau_x, tau_y]
                coeffs: list[float] = [
                    dist.k1,
                    dist.k2,
                    dist.p1,
                    dist.p2,
                    dist.k3,
                    dist.k4,
                    dist.k5,
                    dist.k6,
                    dist.s1,
                    dist.s2,
                    dist.s3,
                    dist.s4,
                    dist.tau_x,
                    dist.tau_y,
                ]
                distortion_obj = CameraDistortion(
                    model="brown_conrady", coefficients=np.array(coeffs, dtype=np.float32)
                )
            elif isinstance(dist, KannalaBrandtDistortion):
                # Fixed Kannala–Brandt ordering:
                # [k1, k2, k3, k4, k5, k6, p1, p2]
                coeffs: list[float] = [
                    dist.k1,
                    dist.k2,
                    dist.k3,
                    dist.k4,
                    dist.k5,
                    dist.k6,
                    dist.p1,
                    dist.p2,
                ]
                distortion_obj = CameraDistortion(
                    model="kannala_brandt", coefficients=np.array(coeffs, dtype=np.float32)
                )
            else:
                distortion_obj = None

        return cls(pinhole=pinhole, distortion=distortion_obj)


class Points3DWithConfidence(rr.AsComponents):
    """Custom Points3D archetype with per-keypoint and average confidences.

    When ``colors`` is omitted, point colors are derived from ``confidences``
    with the shared red -> yellow -> green gradient, so per-point colors and the
    logged confidence components can never disagree.
    """

    def __init__(
        self: Any,
        positions: Float[ndarray, "n_kpts 3"],
        confidences: Float[ndarray, "n_kpts"],
        class_ids: int | None = None,
        keypoint_ids: list[int] | Integer[ndarray, "n_kpts"] | None = None,
        show_labels: bool | Int[ndarray, "..."] = False,
        colors: UInt8[ndarray, "n_kpts 3"] | None = None,
        radii: float | None = None,
    ) -> None:
        show_labels_bool: bool = bool(np.all(show_labels)) if np.size(show_labels) else bool(show_labels)
        confidences_arr: Float[ndarray, "n_kpts"] = np.asarray(confidences, dtype=np.float32)
        if colors is None:
            colors = confidence_scores_to_rgb(confidences_arr[None, :, None])[0]
        self.points3d = rr.Points3D(
            positions=positions,
            class_ids=class_ids,
            keypoint_ids=keypoint_ids,
            show_labels=show_labels_bool,
            colors=colors,
            radii=radii,
        )
        self._include_confidence: bool = True
        confidence_descriptor: rr.ComponentDescriptor = _confidence_component_descriptor(
            "simplecv.KeypointConfidence3D"
        )
        average_descriptor: rr.ComponentDescriptor = _confidence_component_descriptor(
            "simplecv.KeypointConfidence3D",
            field_name="average_confidence",
            component_type="simplecv.components.KeypointConfidenceMean",
        )
        mean_confidence: float = float(np.nanmean(confidences_arr)) if confidences_arr.size else float("nan")
        self.confidences = ConfidenceBatch(confidences_arr).described(confidence_descriptor)
        self.average_confidence = AverageConfidenceBatch(mean_confidence).described(average_descriptor)

    def as_component_batches(self) -> list[rr.DescribedComponentBatch]:
        batches: list[rr.DescribedComponentBatch] = list(self.points3d.as_component_batches())
        if self._include_confidence:
            batches.extend([self.confidences, self.average_confidence])
        return batches

    @classmethod
    def columns(
        cls,
        *,
        positions: Float[ndarray, "n 3"] | None = None,
        confidences: Float[ndarray, "n"] | None = None,
        average_confidences: Float[ndarray, "m"] | None = None,
        class_ids: Int[ndarray, "n"] | int | None = None,
        keypoint_ids: Integer[ndarray, "n"] | list[int] | None = None,
        show_labels: bool | ndarray | None = None,
        colors: UInt8[ndarray, "n 3"] | UInt32[ndarray, "n"] | None = None,
        radii: float | Float[ndarray, "n"] | None = None,
    ) -> rr.ComponentColumnList:
        """Return column components mirroring `rr.Points3D.columns` plus confidences."""
        show_labels_param: list[bool] | None = (
            None if show_labels is None else [bool(np.all(show_labels)) if np.size(show_labels) else bool(show_labels)]
        )

        base_columns: rr.ComponentColumnList = rr.Points3D.columns(
            positions=positions,
            colors=colors,
            radii=radii,
            show_labels=show_labels_param,
            class_ids=class_ids,
            keypoint_ids=keypoint_ids,
        )

        confidence_descriptor: rr.ComponentDescriptor = _confidence_component_descriptor(
            "simplecv.KeypointConfidence3D"
        )
        average_descriptor: rr.ComponentDescriptor = _confidence_component_descriptor(
            "simplecv.KeypointConfidence3D",
            field_name="average_confidence",
            component_type="simplecv.components.KeypointConfidenceMean",
        )

        if confidences is None and average_confidences is None:
            return base_columns

        return _ConfidenceAwareColumnList(
            base_columns,
            confidences,
            confidence_descriptor,
            average_descriptor,
            average_confidences=average_confidences,
        )

    @classmethod
    def from_fields(cls, **fields: Any) -> Self:
        """Create a static placeholder for `Points3DWithConfidence` headers."""
        instance = cls.__new__(cls)
        instance.points3d = rr.Points3D.from_fields(**fields)
        instance._include_confidence = False
        confidence_descriptor: rr.ComponentDescriptor = _confidence_component_descriptor(
            "simplecv.KeypointConfidence3D"
        )
        average_descriptor: rr.ComponentDescriptor = _confidence_component_descriptor(
            "simplecv.KeypointConfidence3D",
            field_name="average_confidence",
            component_type="simplecv.components.KeypointConfidenceMean",
        )
        empty_conf: Float[ndarray, "0"] = np.empty(0, dtype=np.float32)
        instance.confidences = ConfidenceBatch(empty_conf).described(confidence_descriptor)
        instance.average_confidence = AverageConfidenceBatch(empty_conf).described(average_descriptor)
        return instance
