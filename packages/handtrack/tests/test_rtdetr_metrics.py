"""COCO-style AP, recall split and false positives of the EgoHand RT-DETR validation."""
import torch


def test_average_precision_known_curve() -> None:
    from handtrack.train.rtdetr_metrics import average_precision

    # Two positives: hit, miss, hit -> precision envelope 1.0 up to recall 0.5, then 2/3 up to recall 1.
    ap = average_precision(torch.tensor([0.9, 0.8, 0.7]), torch.tensor([True, False, True]), 2)
    expected = (51 * 1.0 + 50 * (2 / 3)) / 101
    assert abs(ap - expected) < 1e-6
    assert average_precision(torch.zeros(0), torch.zeros(0, dtype=torch.bool), 0) is None
    assert abs(average_precision(torch.tensor([0.9]), torch.tensor([True]), 4) - 26 / 101) < 1e-6


def test_accumulator_perfect_and_wrong_side() -> None:
    from handtrack.train.rtdetr_metrics import DetectionAccumulator

    acc = DetectionAccumulator()
    truth = torch.tensor([[0.1, 0.1, 0.3, 0.3], [0.6, 0.6, 0.9, 0.9]])
    # Exact boxes, but the second one has the wrong side; plus one confident false positive and one low-score one.
    boxes = torch.cat([truth, torch.tensor([[0.4, 0.0, 0.5, 0.1], [0.0, 0.8, 0.1, 0.9]])])
    acc.add(boxes, torch.tensor([0.9, 0.8, 0.7, 0.1]), torch.tensor([1, 1, 2, 2]), truth, torch.tensor([1, 2]), torch.tensor([8, 20]))
    out = acc.summary()
    assert out.ap50 == 1.0 and out.ap75 == 1.0
    assert out.ap50_left == 1.0
    assert out.ap50_right == 0.0  # the only right prediction overlaps no right hand
    assert out.recall_vis5_16 == 1.0 and out.recall_vis17_21 == 1.0
    assert out.fp_per_image == 1.0
    assert out.side_accuracy == 0.5


def test_recall_split_and_iou_threshold() -> None:
    from handtrack.train.rtdetr_metrics import DetectionAccumulator

    acc = DetectionAccumulator()
    truth = torch.tensor([[0.0, 0.0, 0.2, 0.2], [0.5, 0.5, 0.7, 0.7]])
    shifted = torch.tensor([[0.0, 0.0, 0.2, 0.32]])  # IoU 0.625 with the first truth: a hit at 0.5, a miss at 0.75
    acc.add(shifted, torch.tensor([0.9]), torch.tensor([1]), truth, torch.tensor([1, 1]), torch.tensor([6, 18]))
    acc.add(torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, dtype=torch.int64), torch.zeros(0, 4), torch.zeros(0, dtype=torch.int64),
            torch.zeros(0, dtype=torch.int64))
    out = acc.summary()
    assert out.images == 2 and out.recall_vis5_16 == 1.0 and out.recall_vis17_21 == 0.0
    assert abs(out.ap50 - 51 / 101) < 1e-6  # pyrefly: ignore[unsupported-operation]
    assert out.ap75 == 0.0
    assert out.fp_per_image == 0.0


def test_query_detections_one_box_per_query() -> None:
    from handtrack.train.rtdetr_metrics import query_detections

    logits = torch.tensor([[[5.0, -5.0, 2.0], [0.0, 3.0, -3.0], [9.0, -9.0, -9.0]]])  # class 0 is ignored
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.25, 0.25, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1]]])
    scores, labels, xyxy = query_detections(logits, boxes, top_k=2)
    assert labels.tolist() == [[1, 2]]
    torch.testing.assert_close(scores, torch.sigmoid(torch.tensor([[3.0, 2.0]])))
    torch.testing.assert_close(xyxy[0, 1], torch.tensor([0.4, 0.4, 0.6, 0.6]))
