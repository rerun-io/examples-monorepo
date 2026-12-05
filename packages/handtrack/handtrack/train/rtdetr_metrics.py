"""Validation metrics for the EgoHand RT-DETR: COCO-style box AP, recall by visible-keypoint count and false positives per image.

AP follows COCO: per image, detections sorted by score greedily take the unmatched ground truth of highest IoU at or above the
threshold; the precision envelope is sampled at 101 recall points. Class-agnostic AP ignores the side; per-side AP matches only
within one class. Recall and false positives use the operating point ``score >= 0.5`` and IoU 0.5, class-agnostic.
"""
from dataclasses import asdict, dataclass, field

import torch
from jaxtyping import Bool, Float32, Int64
from serde import serde
from torch import Tensor
from torchvision.ops import box_convert, box_iou

from handtrack.models.egohand_rtdetr import LEFT, RIGHT

VISIBLE_SPLITS: dict[str, tuple[int, int]] = {"5_16": (5, 16), "17_21": (17, 21)}
"""Visible-keypoint ranges (inclusive) for the recall split: partial hands vs (nearly) whole hands."""


def greedy_match(pred: Float32[Tensor, "p 4"], scores: Float32[Tensor, " p"], truth: Float32[Tensor, "g 4"], threshold: float) -> Int64[Tensor, " p"]:
    """COCO matching: the matched truth index of each prediction (score order), or -1."""
    matched: Int64[Tensor, " p"] = torch.full((pred.shape[0],), -1, dtype=torch.int64)
    if pred.shape[0] == 0 or truth.shape[0] == 0:
        return matched
    iou: Float32[Tensor, "p g"] = box_iou(pred, truth)
    taken: Bool[Tensor, " g"] = torch.zeros(truth.shape[0], dtype=torch.bool)
    for index in torch.argsort(scores, descending=True, stable=True).tolist():
        candidates: Float32[Tensor, " g"] = torch.where(taken, -1.0, iou[index])
        best: int = int(candidates.argmax())
        if float(candidates[best]) >= threshold:
            matched[index] = best
            taken[best] = True
    return matched


def average_precision(scores: Float32[Tensor, " d"], hits: Bool[Tensor, " d"], positives: int) -> float | None:
    """101-point interpolated AP of pooled detections; None without ground truth."""
    if positives == 0:
        return None
    if scores.numel() == 0:
        return 0.0
    order: Int64[Tensor, " d"] = torch.argsort(scores, descending=True, stable=True)
    true_positives: Float32[Tensor, " d"] = hits[order].float().cumsum(0)
    precision: Float32[Tensor, " d"] = true_positives / torch.arange(1, scores.numel() + 1, dtype=torch.float32)
    recall: Float32[Tensor, " d"] = true_positives / positives
    envelope: Float32[Tensor, " d"] = precision.flip(0).cummax(0).values.flip(0)
    samples: Float32[Tensor, " 101"] = torch.linspace(0, 1, 101)
    index: Int64[Tensor, " 101"] = torch.searchsorted(recall, samples, side="left")
    padded: Float32[Tensor, " d1"] = torch.cat([envelope, torch.zeros(1)])
    return float(padded[index.clamp(max=scores.numel())].mean())


@dataclass(slots=True)
class DetectionAccumulator:
    """Pools per-image predictions and ground truth; ``summary`` computes every metric once at the end."""

    score_threshold: float = 0.5
    images: int = 0
    pooled: dict[str, list[tuple[Tensor, Tensor]]] = field(default_factory=dict)
    """Per AP key: (scores, hits) per image."""
    positives: dict[str, int] = field(default_factory=dict)
    recalled: dict[str, list[int]] = field(default_factory=dict)
    """Per visible split: [matched at the operating point, total]."""
    false_positives: int = 0
    side_correct: list[int] = field(default_factory=lambda: [0, 0])
    """[matched detections with the right side, matched detections] at the operating point."""

    def add(self, boxes: Float32[Tensor, "p 4"], scores: Float32[Tensor, " p"], labels: Int64[Tensor, " p"],
            truth_boxes: Float32[Tensor, "g 4"], truth_labels: Int64[Tensor, " g"], visible: Int64[Tensor, " g"]) -> None:
        """One image; boxes in any shared xyxy frame (normalized is fine)."""
        boxes, scores, labels = boxes.float().cpu(), scores.float().cpu(), labels.cpu()
        truth_boxes, truth_labels, visible = truth_boxes.float().cpu(), truth_labels.cpu(), visible.cpu()
        self.images += 1
        for threshold in (0.5, 0.75):
            tag: str = f"ap{int(threshold * 100)}"
            matched: Int64[Tensor, " p"] = greedy_match(boxes, scores, truth_boxes, threshold)
            self.pooled.setdefault(tag, []).append((scores, matched >= 0))
            self.positives[tag] = self.positives.get(tag, 0) + truth_boxes.shape[0]
            for side, name in ((LEFT, "left"), (RIGHT, "right")):
                pred_mask: Bool[Tensor, " p"] = labels == side
                truth_mask: Bool[Tensor, " g"] = truth_labels == side
                side_match: Int64[Tensor, " q"] = greedy_match(boxes[pred_mask], scores[pred_mask], truth_boxes[truth_mask], threshold)
                key: str = f"{tag}_{name}"
                self.pooled.setdefault(key, []).append((scores[pred_mask], side_match >= 0))
                self.positives[key] = self.positives.get(key, 0) + int(truth_mask.sum())
        confident: Bool[Tensor, " p"] = scores >= self.score_threshold
        operating: Int64[Tensor, " c"] = greedy_match(boxes[confident], scores[confident], truth_boxes, 0.5)
        self.false_positives += int((operating < 0).sum())
        hit_truth: Bool[Tensor, " g"] = torch.zeros(truth_boxes.shape[0], dtype=torch.bool)
        hit_truth[operating[operating >= 0]] = True
        matched_labels: Int64[Tensor, " m"] = labels[confident][operating >= 0]
        self.side_correct[0] += int((matched_labels == truth_labels[operating[operating >= 0]]).sum())
        self.side_correct[1] += int(matched_labels.numel())
        for split, (low, high) in VISIBLE_SPLITS.items():
            in_split: Bool[Tensor, " g"] = (visible >= low) & (visible <= high)
            counts: list[int] = self.recalled.setdefault(split, [0, 0])
            counts[0] += int((hit_truth & in_split).sum())
            counts[1] += int(in_split.sum())

    def summary(self) -> "DetectionMetrics":
        """Every metric of the pooled images (``DetectionMetrics``)."""
        def ap(key: str) -> float | None:
            parts: list[tuple[Tensor, Tensor]] = self.pooled.get(key, [])
            if not parts:
                return None
            return average_precision(torch.cat([part[0] for part in parts]), torch.cat([part[1] for part in parts]), self.positives[key])

        def recall(split: str) -> float | None:
            hit, total = self.recalled.get(split, [0, 0])
            return hit / total if total else None

        return DetectionMetrics(images=self.images, ap50=ap("ap50"), ap75=ap("ap75"), ap50_left=ap("ap50_left"), ap50_right=ap("ap50_right"),
                                ap75_left=ap("ap75_left"), ap75_right=ap("ap75_right"), recall_vis5_16=recall("5_16"), recall_vis17_21=recall("17_21"),
                                fp_per_image=self.false_positives / self.images if self.images else None,
                                side_accuracy=self.side_correct[0] / self.side_correct[1] if self.side_correct[1] else None)


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class DetectionMetrics:
    """One scoring pass (training validation or held-out eval); None where nothing was scored."""

    images: int
    ap50: float | None
    """Class-agnostic COCO AP at IoU 0.5 (101 points)."""
    ap75: float | None
    ap50_left: float | None
    """Per-side AP: predictions and targets of that side only."""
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

    def rates(self) -> dict[str, float | None]:
        """Every metric but the image count, as ``MetricRecord`` and ``best.json`` hold them."""
        return {name: value for name, value in asdict(self).items() if name != "images"}


def query_detections(logits: Float32[Tensor, "b q c"], pred_boxes: Float32[Tensor, "b q 4"], top_k: int = 100
                ) -> tuple[Float32[Tensor, "b k"], Int64[Tensor, "b k"], Float32[Tensor, "b k 4"]]:
    """RT-DETR focal decoding over the hand classes only (class 0 is unused): one detection per query (its best side), the top-k
    queries by sigmoid score, as (scores, labels, xyxy boxes). One box per query keeps class-agnostic AP and false positives honest."""
    probabilities: Float32[Tensor, "b q 2"] = logits.float().sigmoid()[..., LEFT:RIGHT + 1]
    best, side = probabilities.max(dim=-1)
    k: int = min(top_k, best.shape[1])
    scores, query = best.topk(k, dim=1)
    labels: Int64[Tensor, "b k"] = torch.gather(side, 1, query) + LEFT
    boxes: Float32[Tensor, "b k 4"] = torch.gather(pred_boxes.float(), 1, query[..., None].expand(-1, -1, 4))
    return scores, labels, box_convert(boxes, "cxcywh", "xyxy")


def slot_truth(targets: Float32[Tensor, "2 4"], visible: Int64[Tensor, "2"]) -> tuple[Float32[Tensor, "g 4"], Int64[Tensor, " g"], Int64[Tensor, " g"]]:
    """One image's hand slots as ground truth: xyxy boxes, classes (slot + 1) and visible counts of the slots that are targets."""
    present: Bool[Tensor, "2"] = torch.isfinite(targets).all(-1)
    return box_convert(targets[present], "cxcywh", "xyxy"), (torch.arange(2, device=targets.device) + LEFT)[present], visible[present]
