"""Scores of person id images: mask overlap, missed people, and identity over time and between cameras.

An observation is one reference person visible in one camera and frame. In each image, reference people and predicted ids
are matched one-to-one by overlap, so a person who is nearly hidden does not count as the person in front. An observation
without a match is missed. The id numbers carry no meaning: each reference person is paired with the
predicted id that overlaps it most over the whole clip (one-to-one), and identity errors count against that pairing.
"""

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float64, Int64, UInt8
from numpy import ndarray
from scipy.optimize import linear_sum_assignment

COVERED_FRACTION: float = 0.3
"""A reference person is found when one predicted id covers at least this fraction of its pixels."""


@dataclass(frozen=True, slots=True)
class PeopleIdScores:
    """Counts over all observations of a clip."""

    observations: int
    """Reference people visible, summed over cameras and frames."""
    mean_iou: float
    """Mean IoU of each reference person with the mask of its paired id (0 where missed or under another id)."""
    mean_found_iou: float
    """Mean IoU with the best-covering id over the found observations: mask quality apart from identity."""
    missed: int
    """Observations that no predicted id covers."""
    missed_at: tuple[tuple[int, int, int, int], ...]
    """``(camera, frame, reference id, visible reference pixels)`` of those observations."""
    wrong_id: int
    """Found observations under another id than the paired one."""
    wrong_at: tuple[tuple[int, int, int], ...]
    """``(camera, frame, reference id)`` of those observations."""
    switches: int
    """Changes of the predicted id of one reference person in one camera between two found frames."""
    camera_disagreements: int
    """Found observations whose id differs from the id most cameras give that person in the same frame."""
    extra_ids: int
    """Predicted ids that never are the best cover of a reference person (people the reference does not label, or ghosts)."""


def score_people_ids(predicted: UInt8[ndarray, "c f h w"], reference: UInt8[ndarray, "c f h w"], *, min_area_px: int) -> PeopleIdScores:
    """Score predicted id images against reference id images (0 = background in both).

    Args:
        predicted: Predicted ids per camera and frame.
        reference: Reference ids on the same cameras, frames and pixels.
        min_area_px: Reference people with fewer visible pixels are not scored.

    Returns:
        The clip's scores.
    """
    n_cameras, n_frames = predicted.shape[:2]
    n_ref, n_pred = int(reference.max()) + 1, int(predicted.max()) + 1
    overlap: Int64[ndarray, "c f r p"] = np.zeros((n_cameras, n_frames, n_ref, n_pred), dtype=np.int64)
    for camera in range(n_cameras):
        for frame in range(n_frames):
            pairs: Int64[ndarray, "n"] = reference[camera, frame].astype(np.int64).ravel() * n_pred + predicted[camera, frame].ravel()
            overlap[camera, frame] = np.bincount(pairs, minlength=n_ref * n_pred).reshape(n_ref, n_pred)
    ref_area: Int64[ndarray, "c f r"] = overlap.sum(axis=3)[:, :, 1:]
    pred_area: Int64[ndarray, "c f p"] = overlap.sum(axis=2)[:, :, 1:]
    hit: Int64[ndarray, "c f r p"] = overlap[:, :, 1:, 1:]
    visible: Bool[ndarray, "c f r"] = ref_area >= min_area_px

    def missed_at(missed: Bool[ndarray, "c f r"]) -> tuple[tuple[int, int, int, int], ...]:
        return tuple((int(c), int(f), int(r) + 1, int(ref_area[c, f, r])) for c, f, r in np.argwhere(missed))

    if n_pred == 1 or n_ref == 1:
        return PeopleIdScores(int(visible.sum()), 0.0, 0.0, int(visible.sum()), missed_at(visible), 0, (), 0, 0, int(pred_area.any(axis=(0, 1)).sum()))
    best: Int64[ndarray, "c f r"] = np.zeros((n_cameras, n_frames, n_ref - 1), dtype=np.int64)
    found: Bool[ndarray, "c f r"] = np.zeros_like(visible)
    for camera in range(n_cameras):
        for frame in range(n_frames):
            enough: Bool[ndarray, "r p"] = hit[camera, frame] >= np.maximum(1.0, COVERED_FRACTION * ref_area[camera, frame, :, None])
            table: Int64[ndarray, "r p"] = np.where(visible[camera, frame, :, None] & enough, hit[camera, frame], 0)
            for person, predicted_id in zip(*linear_sum_assignment(-table), strict=True):
                best[camera, frame, person] = predicted_id
                found[camera, frame, person] = table[person, predicted_id] > 0
    paired_rows: tuple[ndarray, ndarray] = linear_sum_assignment(-(hit * visible[..., None]).sum(axis=(0, 1)))
    paired: Int64[ndarray, "r"] = np.full(n_ref - 1, -1, dtype=np.int64)
    paired[paired_rows[0]] = paired_rows[1]

    union: Int64[ndarray, "c f r p"] = ref_area[..., None] + pred_area[:, :, None, :] - hit
    iou: Float64[ndarray, "c f r p"] = hit / np.maximum(union, 1)
    paired_iou: Float64[ndarray, "c f r"] = np.where(found & (best == paired), iou[:, :, np.arange(n_ref - 1), paired], 0.0)
    found_iou: Float64[ndarray, "c f r"] = np.take_along_axis(iou, best[..., None], axis=3)[..., 0]

    switches: int = 0
    disagreements: int = 0
    for person in range(n_ref - 1):
        for camera in range(n_cameras):
            seen: Int64[ndarray, "n"] = best[camera, found[camera, :, person], person]
            switches += int((seen[1:] != seen[:-1]).sum())
        for frame in range(n_frames):
            ids: Int64[ndarray, "n"] = best[found[:, frame, person], frame, person]
            if len(ids):
                disagreements += len(ids) - int(np.bincount(ids).max())
    return PeopleIdScores(
        observations=int(visible.sum()),
        mean_iou=float(paired_iou[visible].mean()) if visible.any() else 0.0,
        mean_found_iou=float(found_iou[found].mean()) if found.any() else 0.0,
        missed=int((visible & ~found).sum()),
        missed_at=missed_at(visible & ~found),
        wrong_id=int((found & (best != paired)).sum()),
        wrong_at=tuple((int(c), int(f), int(r) + 1) for c, f, r in np.argwhere(found & (best != paired))),
        switches=switches,
        camera_disagreements=disagreements,
        extra_ids=len(set(np.flatnonzero(pred_area.any(axis=(0, 1))).tolist()) - set(best[found].tolist())),
    )
