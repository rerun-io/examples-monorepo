"""Behavior tests for the confidence-carrying point archetypes."""

from __future__ import annotations

from typing import Any

import numpy as np
from jaxtyping import Float32
from numpy import ndarray

from simplecv.rerun_custom_types import (
    Points2DWithConfidence,
    Points3DWithConfidence,
    confidence_scores_to_rgb,
    confidence_scores_to_rgba_u32,
)


def _batches_by_component(archetype: Any) -> dict[str, Any]:
    return {batch.component_descriptor().component: batch for batch in archetype.as_component_batches()}


def _unpack_rgba(packed: int) -> tuple[int, int, int]:
    return (packed >> 24) & 0xFF, (packed >> 16) & 0xFF, (packed >> 8) & 0xFF


def test_points2d_with_confidence_derives_gradient_colors_when_none() -> None:
    positions: Float32[ndarray, "3 2"] = np.asarray([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=np.float32)
    confidences: Float32[ndarray, "3"] = np.asarray([0.0, 0.5, 1.0], dtype=np.float32)

    archetype: Points2DWithConfidence = Points2DWithConfidence(positions=positions, confidences=confidences)

    batches: dict[str, Any] = _batches_by_component(archetype)
    packed_colors: list[int] = batches["Points2D:colors"].as_arrow_array().to_pylist()
    assert _unpack_rgba(packed_colors[0]) == (255, 0, 0), "confidence 0.0 must derive red"
    assert _unpack_rgba(packed_colors[1]) == (255, 255, 0), "confidence 0.5 must derive yellow"
    assert _unpack_rgba(packed_colors[2]) == (0, 255, 0), "confidence 1.0 must derive green"


def test_points2d_columns_derive_no_default_colors() -> None:
    positions: Float32[ndarray, "2 2"] = np.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    confidences: Float32[ndarray, "2"] = np.asarray([0.0, 1.0], dtype=np.float32)

    columns: Any = Points2DWithConfidence.columns(positions=positions, confidences=confidences)

    components: set[str] = {column.component_descriptor().component for column in columns}
    assert "Points2D:positions" in components
    assert "simplecv.KeypointConfidence2D:confidences" in components
    # The columnar path must NOT invent colors: exoego ingest relies on
    # annotation-context class colors winning when none are passed.
    assert "Points2D:colors" not in components


def test_points3d_with_confidence_derives_gradient_colors_when_none() -> None:
    positions: Float32[ndarray, "2 3"] = np.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)
    confidences: Float32[ndarray, "2"] = np.asarray([0.0, 1.0], dtype=np.float32)

    archetype: Any = Points3DWithConfidence(positions=positions, confidences=confidences)

    batches: dict[str, Any] = _batches_by_component(archetype)
    packed_colors: list[int] = batches["Points3D:colors"].as_arrow_array().to_pylist()
    assert _unpack_rgba(packed_colors[0]) == (255, 0, 0), "confidence 0.0 must derive red"
    assert _unpack_rgba(packed_colors[1]) == (0, 255, 0), "confidence 1.0 must derive green"


def test_points2d_with_confidence_keeps_explicit_colors() -> None:
    positions: Float32[ndarray, "2 2"] = np.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    confidences: Float32[ndarray, "2"] = np.asarray([0.0, 1.0], dtype=np.float32)
    explicit: np.ndarray = np.asarray([[1, 2, 3], [4, 5, 6]], dtype=np.uint8)

    archetype: Points2DWithConfidence = Points2DWithConfidence(positions=positions, confidences=confidences, colors=explicit)

    batches: dict[str, Any] = _batches_by_component(archetype)
    packed_colors: list[int] = batches["Points2D:colors"].as_arrow_array().to_pylist()
    assert _unpack_rgba(packed_colors[0]) == (1, 2, 3)
    assert _unpack_rgba(packed_colors[1]) == (4, 5, 6)


def test_confidence_scores_to_rgba_u32_matches_rgb_and_columns_accept_u32() -> None:
    """Packed uint32 RGBA matches confidence_scores_to_rgb and passes Points{2,3}DWithConfidence.columns under beartype."""
    scores: Float32[ndarray, "8"] = np.array([-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, np.nan], dtype=np.float32)
    for color_range in ((0.0, 1.0), (0.7, 1.0)):
        low, high = color_range
        rgb = confidence_scores_to_rgb(((scores - low) / (high - low)).reshape(1, -1, 1))[0]
        expected = np.array([int.from_bytes(bytes([*c, 255]), "big") for c in rgb.tolist()], dtype=np.uint32)
        got = confidence_scores_to_rgba_u32(scores, color_range)
        np.testing.assert_array_equal(got, expected)

    binary: Float32[ndarray, "4"] = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float32)
    got_bin = confidence_scores_to_rgba_u32(binary)
    np.testing.assert_array_equal(got_bin, np.array([0xFF0000FF, 0x00FF00FF, 0x00FF00FF, 0xFF0000FF], dtype=np.uint32))

    pts2 = np.zeros((4, 2), dtype=np.float32)
    pts3 = np.zeros((4, 3), dtype=np.float32)
    cols2 = Points2DWithConfidence.columns(positions=pts2, confidences=binary, colors=got_bin).partition([2, 2])
    cols3 = Points3DWithConfidence.columns(positions=pts3, confidences=binary, colors=got_bin).partition([2, 2])
    assert any(c.component_descriptor().component == "Points2D:colors" for c in cols2)
    assert any(c.component_descriptor().component == "Points3D:colors" for c in cols3)
