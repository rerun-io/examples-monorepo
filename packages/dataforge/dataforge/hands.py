"""Shared hand vocabulary and measurements; positions are metres or shipped image pixels.

One side vocabulary: ``Side`` names a hand and ``HAND_SIDES`` lists both in schema order
with their UmeTrack source key and model index. Sources whose files use another order
(HO-Cap's right/left MANO arrays) keep that order typed with ``Side``.

Two adapters, one policy. ``coco133_from_hands`` uses simplecv's ``assembly21_to_coco133_batch``
mapping: COCO thumb-base slots 92/113 are wrist–thumb CMC midpoints (palm is unused), and
wrist slots 9/10 copy hand wrists 91/112. These derived slots carry the source hand
confidence, as SHOW3D does. ``coco133_from_coco_hands`` serves sources that ship
COCO-WholeBody hand order (HO-Cap): they get their shipped slots and nothing derived.
Class 0 uses the root COCO-133 AnnotationContext. Derived projections use a separate entity from shipped 2D.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, TypeAlias, cast

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.chunk as rrc
from jaxtyping import Bool, Float32, Float64, Int64, UInt32
from numpy import ndarray
from simplecv.data.skeleton.assembly_hands import assembly21_to_coco133_batch
from simplecv.data.skeleton.coco_133 import COCO_133_IDS, LEFT_HAND_IDX, RIGHT_HAND_IDX
from simplecv.rerun_custom_types import Points2DWithConfidence, Points3DWithConfidence, confidence_scores_to_rgba_u32
from simplecv.umetrack_temp.generic_hand_model_numpy import LEFT_HAND_INDEX, RIGHT_HAND_INDEX

from dataforge import paths, schema
from dataforge.logging_toolkit import frame_index_column, time_column

HAND_OF_SLOT: Int64[ndarray, "133"] = np.full(133, -1, dtype=np.int64)
"""Owning hand index, or -1 for uncovered COCO slots."""
HAND_OF_SLOT[9] = HAND_OF_SLOT[LEFT_HAND_IDX] = 0
HAND_OF_SLOT[10] = HAND_OF_SLOT[RIGHT_HAND_IDX] = 1
_COVERED_HAND_SLOTS: Bool[ndarray, "133"] = HAND_OF_SLOT >= 0
_COVERED_HAND_INDICES: Int64[ndarray, "k"] = HAND_OF_SLOT[_COVERED_HAND_SLOTS]


Side: TypeAlias = Literal["left", "right"]
"""Schema hand name."""


@dataclass(frozen=True, slots=True)
class HandSide:
    """One hand: schema name, UmeTrack source key and UmeTrack handedness index."""

    key: Literal["0", "1"]
    """Source hand key in UmeTrack JSON (SHOW3D, HOT3D)."""
    name: Side
    """Schema side name."""
    model_index: int
    """UmeTrack handedness index."""


HAND_SIDES: tuple[HandSide, HandSide] = (HandSide("0", "left", LEFT_HAND_INDEX), HandSide("1", "right", RIGHT_HAND_INDEX))
"""Both hands in schema order; a position in this tuple is the hand index of every [.., 2, ..] array."""
assert (LEFT_HAND_INDEX, RIGHT_HAND_INDEX) == (0, 1)


HAND_ALBEDO: dict[Side, tuple[int, int, int, int]] = {"left": (90, 160, 240, 110), "right": (240, 170, 130, 110)}
"""Shared per-side mesh RGBA."""
BODY_ALBEDO: tuple[int, int, int, int] = (160, 190, 200, 110)
"""Shared body mesh RGBA."""
PERSON_COLOURS: list[tuple[int, int, int]] = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240)]
"""Mask and box colour of each person, cycled."""


def coco133_from_coco_hands(joints_lr: Float32[ndarray, "2 21 d"]) -> Float32[ndarray, "133 d"]:
    """Copy Float32[2,21,d] left/right COCO hands; missing joints enter as NaN."""
    result: Float32[ndarray, "133 d"] = np.full((133, joints_lr.shape[-1]), np.nan, dtype=np.float32)
    result[LEFT_HAND_IDX] = joints_lr[0]
    result[RIGHT_HAND_IDX] = joints_lr[1]
    return result


def coco133_from_coco_hands_batch(joints_lr: Float32[ndarray, "n 2 21 d"]) -> Float32[ndarray, "n 133 d"]:
    """Copy Float32[n,2,21,d] left/right COCO hands into COCO-133 hand slots (no derived slots)."""
    result: Float32[ndarray, "n 133 d"] = np.full((len(joints_lr), 133, joints_lr.shape[-1]), np.nan, dtype=np.float32)
    result[:, LEFT_HAND_IDX] = joints_lr[:, 0]
    result[:, RIGHT_HAND_IDX] = joints_lr[:, 1]
    return result


def coco133_scores_from_hands(confidence: Float32[ndarray, "n 2"]) -> Float32[ndarray, "n 133"]:
    """Expand Float32[n,2] per-hand scores into the covered COCO-133 hand and wrist slots."""
    scores: Float32[ndarray, "n 133"] = np.zeros((len(confidence), 133), dtype=np.float32)
    scores[:, _COVERED_HAND_SLOTS] = confidence[:, _COVERED_HAND_INDICES]
    return scores


def coco133_from_hands(
    joints: Float32[ndarray, "n 2 21 d"], confidence: Float32[ndarray, "n 2"]
) -> tuple[Float32[ndarray, "n 133 d"], Float32[ndarray, "n 133"]]:
    """Map Float32[n,2,21,d] Assembly joints and Float32[n,2] hand scores to COCO rows.

    d is 2 (shipped pixels) or 3 (metres); absent hands contain NaN.
    Writers apply confidence_rule to clear confidence on non-finite slots.
    """
    if joints.shape[-1] not in (2, 3):
        raise ValueError("hand landmarks must have 2 or 3 coordinates")
    return assembly21_to_coco133_batch(joints), coco133_scores_from_hands(confidence)


def confidence_rule(
    positions: Float32[ndarray, "t 133 d"], confidence: Float32[ndarray, "t 133"] | None
) -> tuple[Float32[ndarray, "t 133 d"], Float32[ndarray, "t 133"]]:
    """Apply the port-wide keypoint rule to dense COCO rows.

    A present joint keeps its shipped confidence, or 1.0 when the source ships none
    (explicit None). A joint with any non-finite coordinate is missing: every
    coordinate becomes NaN and its confidence 0.0.

    Args:
        positions: Float32[ndarray, "t 133 d"], metres (d=3) or shipped pixels (d=2).
        confidence: Float32[ndarray, "t 133"] or None.

    Returns:
        The masked positions and the Float32[ndarray, "t 133"] confidence.
    """
    if confidence is not None and confidence.shape != positions.shape[:2]:
        raise ValueError("confidence must match the keypoint rows")
    valid: Bool[ndarray, "t 133"] = np.isfinite(positions).all(axis=-1)
    masked: Float32[ndarray, "t 133 d"] = np.where(valid[..., None], positions, np.float32(np.nan))
    scores: Float32[ndarray, "t 133"] = np.where(valid, np.float32(1.0) if confidence is None else confidence, np.float32(0.0))
    return masked, scores


def _object_store_rows_per_batch(dimension: Literal[2, 3]) -> int:
    """Dense COCO-133 rows per chunk fitting ``OptimizationProfile.OBJECT_STORE.max_bytes``.

    Reserves 4 KiB for chunk headers/metadata and 64 B per row for timeline/list-offset overhead,
    with 133 points × (d float32 coords + float32 confidence + uint32 RGBA color) per row.
    """
    max_bytes: int = cast(int, rrc.OptimizationProfile.OBJECT_STORE.max_bytes)
    row_bytes: int = 133 * (dimension * 4 + 4 + 4) + 64
    return (max_bytes - 4096) // row_bytes


ROWS_PER_2D_BATCH: int = _object_store_rows_per_batch(2)
"""Object-store chunk row target for dense COCO-133 2D columns."""
ROWS_PER_3D_BATCH: int = _object_store_rows_per_batch(3)
"""Object-store chunk row target for dense COCO-133 3D columns."""


def log_keypoint_descriptors(recording: rr.RecordingStream, path: str, *, dimension: Literal[2, 3]) -> None:
    """Write invariant keypoint fields; the caller owns one-time setup."""
    fields = (
        Points3DWithConfidence.from_fields(class_ids=0, keypoint_ids=COCO_133_IDS, show_labels=False, radii=0.004)
        if dimension == 3 else Points2DWithConfidence.from_fields(class_ids=0, keypoint_ids=COCO_133_IDS, show_labels=False, radii=3.0)
    )
    rr.log(path, fields, static=True, recording=recording)


def log_keypoints3d(
    recording: rr.RecordingStream,
    *,
    times_ns: Int64[ndarray, "t"],
    frame_indices: Int64[ndarray, "t"] | None,
    positions: Float32[ndarray, "t 133 3"],
    confidence: Float32[ndarray, "t 133"] | None,
    path: str = schema.coco133_xyz_path(),
    describe: bool = True,
    color_range: tuple[float, float] = (0.0, 1.0),
) -> None:
    """Write dense COCO rows with confidence colours to ``path``; None means no shipped confidence.

    Args:
        recording: Destination stream.
        times_ns: Int64[ndarray, "t"] video times in nanoseconds.
        frame_indices: Int64[ndarray, "t"] source indices, or None when the source has only the video_time clock.
        positions: Float32[ndarray, "t 133 3"], metres; missing slots contain NaN.
        confidence: Float32[ndarray, "t 133"] or None; preserve shipped values.
        color_range: Raw score bounds mapped to red and green; only colours are rescaled.
        path: Entity; each person of a multi-person sequence has its own (``schema.person_coco133_xyz_path``).
    """
    if describe:
        log_keypoint_descriptors(recording, path, dimension=3)
    _send_keypoint_rows(recording, path, times_ns=times_ns, frame_indices=frame_indices, positions=positions, confidence=confidence, dimension=3, color_range=color_range)


def log_keypoints2d(
    recording: rr.RecordingStream,
    path: str,
    *,
    times_ns: Int64[ndarray, "t"],
    frame_indices: Int64[ndarray, "t"] | None,
    positions: Float32[ndarray, "t 133 2"],
    confidence: Float32[ndarray, "t 133"] | None,
    describe: bool = True,
    color_range: tuple[float, float] = (0.0, 1.0),
) -> None:
    """Write Float32[t,133,2] pixels and raw confidence; color_range controls only display colours."""
    if describe:
        log_keypoint_descriptors(recording, path, dimension=2)
    _send_keypoint_rows(
        recording, path, times_ns=times_ns, frame_indices=frame_indices, positions=positions, confidence=confidence, dimension=2, color_range=color_range
    )


def sparse_keypoint_columns(
    positions: Float32[ndarray, "t 133 2"],
    confidence: Float32[ndarray, "t 133"],
    keep: Bool[ndarray, "t 133"],
    color_range: tuple[float, float] = (0.0, 1.0),
) -> rr.ComponentColumnList:
    """Columns of each row's kept points, each with its COCO-133 id, raw score and score colour."""
    kept: Float32[ndarray, "n"] = confidence[keep]
    return Points2DWithConfidence.columns(
        positions=positions[keep],
        confidences=kept,
        keypoint_ids=np.broadcast_to(np.arange(133, dtype=np.uint16), keep.shape)[keep],
        class_ids=np.zeros(kept.size, dtype=np.int32),
        colors=confidence_scores_to_rgba_u32(kept, color_range),
    ).partition(keep.sum(axis=1).tolist())


def _send_keypoint_rows(
    recording: rr.RecordingStream,
    path: str,
    *,
    times_ns: Int64[ndarray, "t"],
    frame_indices: Int64[ndarray, "t"] | None,
    positions: Float32[ndarray, "t 133 d"],
    confidence: Float32[ndarray, "t 133"] | None,
    dimension: Literal[2, 3],
    color_range: tuple[float, float],
) -> None:
    """Bound temporal columns before allocation using the publication byte target."""
    low: float = color_range[0]
    high: float = color_range[1]
    if not np.isfinite(color_range).all() or low >= high:
        raise ValueError("color_range must contain finite, increasing bounds")
    rows_per_batch: int = ROWS_PER_3D_BATCH if dimension == 3 else ROWS_PER_2D_BATCH
    archetype = Points3DWithConfidence if dimension == 3 else Points2DWithConfidence
    for start in range(0, len(positions), rows_per_batch):
        stop: int = start + rows_per_batch
        masked, scores = confidence_rule(positions[start:stop], None if confidence is None else confidence[start:stop])
        flat_scores: Float32[ndarray, "n"] = scores.reshape(-1)
        colors: UInt32[ndarray, "n"] = confidence_scores_to_rgba_u32(flat_scores, color_range)
        columns = archetype.columns(
            positions=masked.reshape(-1, dimension),
            confidences=flat_scores,
            colors=colors,
        )
        indexes = [time_column(times_ns[start:stop]), *([] if frame_indices is None else [frame_index_column(frame_indices[start:stop])])]
        rr.send_columns(path, indexes=indexes, columns=columns.partition([133] * len(masked)), recording=recording)


@dataclass(frozen=True, slots=True)
class ShownKeypoints:
    """Static point style and sparse temporal columns for a 2D display copy."""

    columns: rr.ComponentColumnList
    """Kept points with COCO ids, raw confidence and score colours."""
    style: rr.ComponentColumnList
    """Three-pixel points without labels, on a static clock."""


def shown_keypoint_columns(
    positions: Float32[ndarray, "t 133 2"], scores: Float32[ndarray, "t 133"], keep: Bool[ndarray, "t 133"]
) -> ShownKeypoints:
    """Build the shown copy of Float32[t,133,2] pixels using the shared confidence colour floor."""
    return ShownKeypoints(
        sparse_keypoint_columns(positions, scores, keep, (schema.SHOWN_MIN_CONFIDENCE, 1.0)),
        rr.Points2D.columns(radii=[3.0], show_labels=[False]),
    )


def log_projections_property(recording: rr.RecordingStream, *, camera_model: str, calibration_source: str | None = None) -> None:
    """Record the lens model and source of an episode's derived projections."""
    recording.send_property(
        paths.PROJECTIONS_LAYER,
        rr.AnyValues(drop_untyped_nones=True, derived_from="coco133_xyz", camera_model=camera_model, calibration_source=calibration_source),
    )


def log_projections(
    recording: rr.RecordingStream,
    pixels_by_camera: Iterable[tuple[str, Float32[ndarray, "t 133 2"]]],
    *,
    times_ns: Int64[ndarray, "t"],
    frame_indices: Int64[ndarray, "t"] | None,
    confidence: Float32[ndarray, "t 133"] | None,
    describe: bool = True,
    color_range: tuple[float, float] = (0.0, 1.0),
) -> None:
    """Write each entity's lens-projected COCO-133 pixels, consuming one camera at a time."""
    for entity, pixels in pixels_by_camera:
        log_keypoints2d(
            recording, entity, times_ns=times_ns, frame_indices=frame_indices, positions=pixels,
            confidence=confidence, describe=describe, color_range=color_range,
        )


def log_hand_confidence(
    recording: rr.RecordingStream, side: Side, *, times_ns: Int64[ndarray, "t"], frame_indices: Int64[ndarray, "t"], confidence: Float64[ndarray, "t"]
) -> None:
    """Preserve Float64[ndarray, "t"] per-hand confidence on both Int64[t] clocks."""
    rr.send_columns(
        schema.hand_confidence_path(side),
        indexes=[time_column(times_ns), frame_index_column(frame_indices)],
        columns=rr.Scalars.columns(scalars=confidence),
        recording=recording,
    )


def log_joint_angles(
    recording: rr.RecordingStream, side: Side, *, times_ns: Int64[ndarray, "t"], frame_indices: Int64[ndarray, "t"], angles: Float32[ndarray, "t j"]
) -> None:
    """Write shipped Float32[ndarray, 't j'] joint parameters on their sparse clock."""
    if len(angles):
        rr.send_columns(
            schema.hand_joint_angles_path(side),
            indexes=[time_column(times_ns), frame_index_column(frame_indices)],
            columns=rr.AnyValues.columns(joint_angles=pa.FixedSizeListArray.from_arrays(pa.array(angles.reshape(-1)), angles.shape[1])),
            recording=recording,
        )
