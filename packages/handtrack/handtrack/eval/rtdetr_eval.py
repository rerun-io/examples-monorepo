"""Held-out evaluation of EgoHand RT-DETR hand detectors (stock vs fine-tuned) through ONNX Runtime.

Every model runs as an ONNX graph with the stock I/O (``images`` Float32[b, 3, 640, 640] in [0, 1] and ``orig_target_sizes`` ->
``labels``, ``boxes``, ``scores``: top-300 over queries x classes). ``onnx_detections`` turns those rows into one detection per query
(its best hand side), the top 100, as the training validation's ``train.rtdetr_metrics.query_detections`` does, and the metrics are that
module's ``DetectionAccumulator`` (no second AP implementation). Every hand with >= 5 visible keypoints is a target (the fine-tune's
label rule); recall is split into 5-16 and 17-21 visible keypoints.
"""
from dataclasses import dataclass, fields

import numpy as np
import torch
from jaxtyping import Bool, Float32, Int64
from numpy import ndarray
from serde import serde
from torch import Tensor

from handtrack.labels.validity import MIN_VISIBLE_KEYPOINTS
from handtrack.models.egohand_rtdetr import LEFT, RIGHT
from handtrack.train.rtdetr_metrics import DetectionAccumulator

TOP_K: int = 100
WHOLE_HAND_VISIBLE: int = MIN_VISIBLE_KEYPOINTS
"""The KeyNet/DetNet hand-label rule (17 visible keypoints): hands below it are partial."""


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
    """The 640x640 detector input as JPEG, kept for the recording."""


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
    """Recall at score >= threshold, IoU 0.5, of hands with 5-16 visible keypoints."""
    recall_vis17_21: float | None
    fp_per_image: float | None
    """Detections at score >= threshold that match no target, per image."""
    side_accuracy: float | None
    """Share of matched detections (score >= threshold) whose side is right."""


def score(results: list[ImageResult], model: str, threshold: float) -> ScoredMetrics:
    """``model``'s metrics over ``results``."""
    accumulator: DetectionAccumulator = DetectionAccumulator(score_threshold=threshold)
    boxes: int = 0
    for result in results:
        detections: Detections = result.detections[model]
        boxes += result.truth_boxes.shape[0]
        accumulator.add(detections.boxes, detections.scores, detections.labels, result.truth_boxes, result.truth_labels, result.visible)
    summary: dict[str, float | None] = accumulator.summary()
    return ScoredMetrics(len(results), boxes, **{f.name: summary.get(f.name) for f in fields(ScoredMetrics)[2:]})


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
    metrics: ScoredMetrics
    """Targets = hands with >= 5 visible keypoints (the fine-tune's label rule)."""


def dataset_report(results: list[ImageResult], dataset: str, model: str, threshold: float) -> DatasetReport:
    """``model``'s report on the ``results`` of ``dataset``."""
    mine: list[ImageResult] = [r for r in results if r.dataset == dataset]
    visible: Int64[Tensor, " n"] = torch.cat([r.visible for r in mine]) if mine else torch.zeros(0, dtype=torch.int64)
    return DatasetReport(dataset=dataset, episodes=len({r.segment for r in mine}), frames=len({(r.segment, r.frame) for r in mine}), images=len(mine),
                         truth_vis5_16=int((visible < WHOLE_HAND_VISIBLE).sum()), truth_vis17_21=int((visible >= WHOLE_HAND_VISIBLE).sum()),
                         metrics=score(mine, model, threshold))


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


__all__ = ("DatasetReport", "Detections", "ImageResult", "ModelReport", "ScoredMetrics", "dataset_report", "onnx_detections", "score")
