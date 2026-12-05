"""Held-out evaluation of EgoHand RT-DETR hand detectors (stock vs fine-tuned) through ONNX Runtime.

Every model runs as an ONNX graph with the stock I/O (``images`` Float32[b, 3, 640, 640] in [0, 1] and ``orig_target_sizes`` ->
``labels``, ``boxes``, ``scores``: top-300 over queries x classes). ``onnx_detections`` turns those rows into one detection per query
(its best hand side), the top 100, as the training validation's ``train.rtdetr_metrics.query_detections`` does, and the metrics are that
module's ``DetectionAccumulator`` (no second AP implementation).

Two scorings per dataset: ``all_hands`` (every hand with >= 5 visible keypoints is a target, the fine-tune's label rule) and
``whole_hands`` (only hands with >= 17 visible keypoints, the old rule; detections that match a 5-16 hand at IoU 0.5 are dropped
first, so they count neither as hits nor as false positives).
"""
from dataclasses import dataclass

import numpy as np
import torch
from jaxtyping import Bool, Float32, Int64
from numpy import ndarray
from serde import serde
from torch import Tensor

from handtrack.labels.validity import MIN_VISIBLE_KEYPOINTS
from handtrack.train.rtdetr_augment import LEFT, RIGHT
from handtrack.train.rtdetr_metrics import DetectionAccumulator, greedy_match

TOP_K: int = 100
WHOLE_HAND_VISIBLE: int = MIN_VISIBLE_KEYPOINTS
"""The KeyNet/DetNet hand-label rule (17 visible keypoints): the ``whole_hands`` scoring keeps only these hands."""


@dataclass(frozen=True, slots=True)
class Detections:
    """One image's detections, one per query, score-descending; boxes normalised xyxy."""

    boxes: Float32[Tensor, "p 4"]
    scores: Float32[Tensor, " p"]
    labels: Int64[Tensor, " p"]
    """1 = left hand, 2 = right hand."""


@dataclass(frozen=True, slots=True)
class ImageResult:
    """One held-out camera image: its ground truth and every model's detections (``detections[model]``)."""

    dataset: str
    segment: str
    frame: int
    camera: int
    truth_boxes: Float32[Tensor, "g 4"]
    """Normalised xyxy target boxes (hands with >= 5 visible keypoints)."""
    truth_labels: Int64[Tensor, " g"]
    visible: Int64[Tensor, " g"]
    detections: dict[str, Detections]
    jpeg: bytes | None = None
    """The 640x640 detector input as JPEG, kept for the visuals."""


def eval_frames(bounds: dict[str, tuple[int, int]], exclude: dict[str, list[int]], runs: int, run_length: int, seed: int) -> dict[str, list[int]]:
    """Per episode (``bounds``: first and last ``frame_index``), ``runs`` runs of ``run_length`` consecutive frames, one at a seeded offset in
    each of ``runs`` equal stretches of the episode (spread over its length; runs decode one GOP per camera), never on an ``exclude`` frame
    (the training validation's frames, so model selection never saw them). A stretch without room for a clean run gives none."""
    rng: np.random.Generator = np.random.default_rng(seed)
    out: dict[str, list[int]] = {}
    for segment in sorted(bounds):
        first, last = bounds[segment]
        first = max(first, 0)
        banned: set[int] = set(exclude.get(segment, []))
        edges: Int64[ndarray, "r1"] = np.linspace(first, last + 1, runs + 1).astype(np.int64)
        frames: list[int] = []
        for low, high in zip(edges[:-1].tolist(), edges[1:].tolist(), strict=True):
            starts: list[int] = [s for s in range(low, high - run_length + 1) if not banned & set(range(s, s + run_length))]
            if starts:
                start: int = starts[int(rng.integers(len(starts)))]
                frames.extend(range(start, start + run_length))
        if frames:
            out[segment] = frames
    return out


def onnx_detections(labels: Int64[ndarray, "q"], boxes: Float32[ndarray, "q 4"], scores: Float32[ndarray, "q"], size: int, top_k: int = TOP_K) -> Detections:
    """The stock graph's rows of one image (boxes in pixels of an ``size`` x ``size`` original) as one detection per query.

    The graph ranks queries x classes, so a query can appear once per class with the same box: keep its best hand class (class 0 is
    unused), i.e. the first row of each distinct box among the hand rows, which are score-sorted.
    """
    hand: Bool[ndarray, "q"] = (labels == LEFT) | (labels == RIGHT)
    order: Int64[ndarray, "h"] = np.flatnonzero(hand)
    order = order[np.argsort(-scores[order], kind="stable")]
    _, first = np.unique(boxes[order], axis=0, return_index=True)
    kept: Int64[ndarray, "k"] = order[np.sort(first)][:top_k]
    return Detections(boxes=torch.from_numpy(boxes[kept] / size).float(), scores=torch.from_numpy(scores[kept]).float(),
                      labels=torch.from_numpy(labels[kept]).long())


def drop_matched(detections: Detections, ignored: Float32[Tensor, "i 4"]) -> Detections:
    """``detections`` without those that greedily match an ``ignored`` box at IoU 0.5 (COCO-style ignore regions)."""
    if ignored.shape[0] == 0:
        return detections
    keep: Bool[Tensor, " p"] = greedy_match(detections.boxes, detections.scores, ignored, 0.5) < 0
    return Detections(boxes=detections.boxes[keep], scores=detections.scores[keep], labels=detections.labels[keep])


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class ScoredMetrics:
    """``DetectionAccumulator.summary`` of one model on one image set; None where nothing was scored."""

    images: int
    truth_boxes: int
    ap50: float | None
    """Class-agnostic COCO AP at IoU 0.5 (101 points)."""
    ap75: float | None
    ap50_left: float | None
    ap50_right: float | None
    ap75_left: float | None
    ap75_right: float | None
    recall_vis5_16: float | None
    """Recall at score >= threshold, IoU 0.5, of hands with 5-16 visible keypoints (always None in ``whole_hands``)."""
    recall_vis17_21: float | None
    fp_per_image: float | None
    """Detections at score >= threshold that match no target, per image."""
    side_accuracy: float | None
    """Share of matched detections (score >= threshold) whose side is right."""


def score(results: list[ImageResult], model: str, threshold: float, whole_hands: bool) -> ScoredMetrics:
    """``model``'s metrics over ``results``: all targets, or (``whole_hands``) hands with >= 17 visible, 5-16 hands ignored."""
    accumulator: DetectionAccumulator = DetectionAccumulator(score_threshold=threshold)
    boxes: int = 0
    for result in results:
        detections: Detections = result.detections[model]
        keep: Bool[Tensor, " g"] = torch.ones_like(result.visible, dtype=torch.bool)
        if whole_hands:
            keep = result.visible >= WHOLE_HAND_VISIBLE
            detections = drop_matched(detections, result.truth_boxes[~keep])
        boxes += int(keep.sum())
        accumulator.add(detections.boxes, detections.scores, detections.labels, result.truth_boxes[keep], result.truth_labels[keep], result.visible[keep])
    summary: dict[str, float | None] = accumulator.summary()
    return ScoredMetrics(images=len(results), truth_boxes=boxes, ap50=summary.get("ap50"), ap75=summary.get("ap75"), ap50_left=summary.get("ap50_left"),
                         ap50_right=summary.get("ap50_right"), ap75_left=summary.get("ap75_left"), ap75_right=summary.get("ap75_right"),
                         recall_vis5_16=summary.get("recall_vis5-16"), recall_vis17_21=summary.get("recall_vis17-21"),
                         fp_per_image=summary.get("fp_per_image"), side_accuracy=summary.get("side_accuracy"))


def count_histogram(counts: list[int]) -> dict[str, int]:
    """Images per count: "0", "1", "2", "3+"."""
    out: dict[str, int] = {"0": 0, "1": 0, "2": 0, "3+": 0}
    for count in counts:
        out[str(count) if count < 3 else "3+"] += 1
    return out


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class DatasetReport:
    """One model on one dataset's held-out sample."""

    dataset: str
    episodes: int
    frames: int
    images: int
    truth_vis5_16: int
    truth_vis17_21: int
    all_hands: ScoredMetrics
    """Targets = hands with >= 5 visible keypoints (the fine-tune's label rule)."""
    whole_hands: ScoredMetrics
    """Targets = hands with >= 17 visible keypoints (the old rule); detections on 5-16 hands ignored."""
    detections_per_image: dict[str, int]
    """Images per number of detections at score >= threshold."""
    truth_per_image: dict[str, int]
    """Images per number of target hands."""
    side_accuracy_by_camera: dict[str, float | None]
    """Camera index -> share of matched detections (score >= threshold, IoU 0.5) with the right side: a camera near 0 means a side
    convention flip there, near 0.5 a side head that guesses."""


def side_accuracy_by_camera(results: list[ImageResult], model: str, threshold: float) -> dict[str, float | None]:
    """``DatasetReport.side_accuracy_by_camera`` of ``model`` over ``results``."""
    counts: dict[int, list[int]] = {}
    for result in results:
        detections: Detections = result.detections[model]
        confident: Bool[Tensor, " p"] = detections.scores >= threshold
        matched: Int64[Tensor, " c"] = greedy_match(detections.boxes[confident], detections.scores[confident], result.truth_boxes, 0.5)
        hit: Bool[Tensor, " c"] = matched >= 0
        tally: list[int] = counts.setdefault(result.camera, [0, 0])
        tally[0] += int((detections.labels[confident][hit] == result.truth_labels[matched[hit]]).sum())
        tally[1] += int(hit.sum())
    return {str(camera): (right / total if total else None) for camera, (right, total) in sorted(counts.items())}


def dataset_report(results: list[ImageResult], dataset: str, model: str, threshold: float) -> DatasetReport:
    """``model``'s report on the ``results`` of ``dataset``."""
    mine: list[ImageResult] = [r for r in results if r.dataset == dataset]
    visible: Int64[Tensor, " n"] = torch.cat([r.visible for r in mine]) if mine else torch.zeros(0, dtype=torch.int64)
    return DatasetReport(dataset=dataset, episodes=len({r.segment for r in mine}), frames=len({(r.segment, r.frame) for r in mine}), images=len(mine),
                         truth_vis5_16=int((visible < WHOLE_HAND_VISIBLE).sum()), truth_vis17_21=int((visible >= WHOLE_HAND_VISIBLE).sum()),
                         all_hands=score(mine, model, threshold, whole_hands=False), whole_hands=score(mine, model, threshold, whole_hands=True),
                         detections_per_image=count_histogram([int((r.detections[model].scores >= threshold).sum()) for r in mine]),
                         truth_per_image=count_histogram([int(r.visible.numel()) for r in mine]),
                         side_accuracy_by_camera=side_accuracy_by_camera(mine, model, threshold))


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class ModelReport:
    """One model's held-out report (``eval/<model>.json``)."""

    model: str
    onnx: str
    onnx_sha256: str
    runtime: str
    """How the graph ran, e.g. ``onnxruntime 1.30.0 CUDAExecutionProvider``."""
    threshold: float
    """Operating point of recall, false positives and detection counts (posekit ``EgoHandDetectorConfig.threshold``)."""
    holdout: str
    sample: str
    """How the frames were chosen."""
    datasets: list[DatasetReport]


__all__ = ("DatasetReport", "Detections", "ImageResult", "ModelReport", "ScoredMetrics", "count_histogram", "dataset_report", "drop_matched",
           "onnx_detections", "score")
