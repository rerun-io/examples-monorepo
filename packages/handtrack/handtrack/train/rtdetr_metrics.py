"""Validation metrics for the EgoHand RT-DETR: COCO-style box AP, recall by visible-keypoint count and false positives per image.

AP follows COCO: per image, detections sorted by score greedily take the unmatched ground truth of highest IoU at or above the
threshold; the precision envelope is sampled at 101 recall points. Class-agnostic AP ignores the side; per-side AP matches only
within one class. Recall and false positives use the operating point ``score >= 0.5`` and IoU 0.5, class-agnostic.
"""
from dataclasses import dataclass, field

import torch
from jaxtyping import Bool, Float32, Int64
from torch import Tensor

from handtrack.train.rtdetr_augment import LEFT, RIGHT

VISIBLE_SPLITS: dict[str, tuple[int, int]] = {"5_16": (5, 16), "17_21": (17, 21)}
"""Visible-keypoint ranges (inclusive) for the recall split: partial hands vs (nearly) whole hands."""


def box_iou(a: Float32[Tensor, "n 4"], b: Float32[Tensor, "m 4"]) -> Float32[Tensor, "n m"]:
    """IoU of xyxy boxes."""
    top_left: Float32[Tensor, "n m 2"] = torch.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right: Float32[Tensor, "n m 2"] = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter: Float32[Tensor, "n m"] = (bottom_right - top_left).clamp(min=0).prod(-1)
    area_a: Float32[Tensor, " n"] = (a[:, 2:] - a[:, :2]).prod(-1)
    area_b: Float32[Tensor, " m"] = (b[:, 2:] - b[:, :2]).prod(-1)
    return inter / (area_a[:, None] + area_b[None, :] - inter).clamp(min=1e-12)


def cxcywh_to_xyxy(boxes: Float32[Tensor, "n 4"]) -> Float32[Tensor, "n 4"]:
    """Centre-size boxes as corner boxes, in the same units."""
    return torch.cat([boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2], dim=1)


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

    def summary(self) -> dict[str, float | None]:
        """ap50, ap75 (class-agnostic), ap50/ap75 per side, recall@0.5 per visible split, false positives per image, side accuracy."""
        out: dict[str, float | None] = {}
        for key, parts in self.pooled.items():
            scores: Float32[Tensor, " d"] = torch.cat([part[0] for part in parts]) if parts else torch.zeros(0)
            hits: Bool[Tensor, " d"] = torch.cat([part[1] for part in parts]) if parts else torch.zeros(0, dtype=torch.bool)
            out[key] = average_precision(scores, hits, self.positives[key])
        for split, (hit, total) in self.recalled.items():
            out[f"recall_vis{split}"] = hit / total if total else None
        out["fp_per_image"] = self.false_positives / self.images if self.images else None
        out["side_accuracy"] = self.side_correct[0] / self.side_correct[1] if self.side_correct[1] else None
        return out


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
    return scores, labels, cxcywh_to_xyxy(boxes.reshape(-1, 4)).reshape(boxes.shape)
