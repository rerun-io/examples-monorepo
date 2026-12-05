"""Unit tests of the RT-DETR held-out evaluation: ONNX row decoding, frame sampling, whole-hand scoring, visual grouping."""
from pathlib import Path

import numpy as np
import pytest
import torch

from handtrack.eval.rtdetr_eval import Detections, ImageResult, count_histogram, drop_matched, eval_frames, onnx_detections, score
from handtrack.eval.rtdetr_visuals import outcome, pick


def detections(boxes: list[list[float]], scores: list[float], labels: list[int]) -> Detections:
    return Detections(boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), scores=torch.tensor(scores, dtype=torch.float32),
                      labels=torch.tensor(labels, dtype=torch.int64))


def image(truth: list[list[float]], visible: list[int], models: dict[str, Detections], segment: str = "s0", dataset: str = "d") -> ImageResult:
    return ImageResult(dataset=dataset, segment=segment, frame=0, camera=0, truth_boxes=torch.tensor(truth, dtype=torch.float32).reshape(-1, 4),
                       truth_labels=torch.tensor([1, 2][: len(truth)], dtype=torch.int64), visible=torch.tensor(visible, dtype=torch.int64), detections=models)


def test_onnx_detections_keeps_one_hand_row_per_query() -> None:
    # rows score-sorted as the graph emits them: query A as right then left, a class-0 row, query B as left
    box_a, box_b = [64.0, 64.0, 128.0, 128.0], [320.0, 0.0, 640.0, 320.0]
    labels = np.array([2, 0, 1, 1], dtype=np.int64)
    boxes = np.array([box_a, box_b, box_a, box_b], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.3, 0.2], dtype=np.float32)
    out: Detections = onnx_detections(labels, boxes, scores, 640)
    assert out.labels.tolist() == [2, 1]
    assert out.scores.tolist() == [np.float32(0.9), np.float32(0.2)]
    assert torch.allclose(out.boxes[0], torch.tensor([0.1, 0.1, 0.2, 0.2]))


def test_onnx_detections_empty() -> None:
    out: Detections = onnx_detections(np.zeros(3, dtype=np.int64), np.zeros((3, 4), dtype=np.float32), np.zeros(3, dtype=np.float32), 640)
    assert out.boxes.shape == (0, 4)


def test_eval_frames_spreads_runs_and_avoids_validation_frames() -> None:
    frames: dict[str, list[int]] = eval_frames({"a": (0, 99), "b": (0, 3)}, {"a": [10, 11, 12]}, runs=2, run_length=5, seed=1)
    assert len(frames["a"]) == 10
    assert not {10, 11, 12} & set(frames["a"])
    assert min(frames["a"][5:]) >= 50  # the second run lies in the second half
    assert "b" not in frames  # 4 frames: no room for a run of 5 in either half
    assert frames == eval_frames({"a": (0, 99), "b": (0, 3)}, {"a": [10, 11, 12]}, runs=2, run_length=5, seed=1)


def test_drop_matched_removes_detections_on_ignored_hands() -> None:
    dets: Detections = detections([[0.0, 0.0, 0.2, 0.2], [0.5, 0.5, 0.7, 0.7]], [0.9, 0.8], [1, 2])
    kept: Detections = drop_matched(dets, torch.tensor([[0.0, 0.0, 0.2, 0.21]]))
    assert kept.labels.tolist() == [2]


def test_whole_hands_ignores_partial_hands_instead_of_counting_false_positives() -> None:
    partial, whole = [0.0, 0.0, 0.2, 0.2], [0.5, 0.5, 0.7, 0.7]
    result: ImageResult = image([partial, whole], [8, 20], {"m": detections([partial, whole], [0.9, 0.8], [1, 2])})
    all_hands = score([result], "m", 0.5, whole_hands=False)
    whole_hands = score([result], "m", 0.5, whole_hands=True)
    assert all_hands.recall_vis5_16 == 1.0 and all_hands.fp_per_image == 0.0
    assert whole_hands.truth_boxes == 1 and whole_hands.fp_per_image == 0.0 and whole_hands.ap50 == 1.0
    assert whole_hands.recall_vis5_16 is None


def test_count_histogram() -> None:
    assert count_histogram([0, 1, 2, 2, 5]) == {"0": 1, "1": 1, "2": 2, "3+": 1}


def test_outcome_groups() -> None:
    hand = [0.1, 0.1, 0.3, 0.3]
    stray = [0.6, 0.6, 0.8, 0.8]
    none = detections([], [], [])
    assert outcome(image([hand], [10], {"a": none, "b": detections([hand], [0.9], [1])}), "a", "b", 0.5).group == "candidate_wins"
    assert outcome(image([hand], [10], {"a": detections([hand], [0.9], [1]), "b": none}), "a", "b", 0.5).group == "candidate_loses"
    assert outcome(image([hand], [20], {"a": detections([hand, stray], [0.9, 0.6], [1, 2]), "b": detections([hand], [0.9], [1])}), "a", "b", 0.5).group == "false_positives"
    assert outcome(image([hand], [20], {"a": detections([hand], [0.9], [1]), "b": detections([hand], [0.7], [2])}), "a", "b", 0.5).group == "both_right"
    assert outcome(image([hand], [20], {"a": detections([hand], [0.4], [1]), "b": none}), "a", "b", 0.5).group == "both_miss"


def test_pick_cycles_episodes_and_splits_datasets() -> None:
    results: list[ImageResult] = [image([], [], {}, segment=f"s{i % 3}", dataset="d1") for i in range(9)]
    results += [image([], [], {}, segment="t", dataset="d2") for _ in range(4)]
    chosen: list[int] = pick(range(len(results)), results, 6, seed=0)
    assert len(chosen) == 6
    assert sorted({results[i].segment for i in chosen if results[i].dataset == "d1"}) == ["s0", "s1", "s2"]
    assert sum(results[i].dataset == "d2" for i in chosen) == 3


@pytest.mark.integration
def test_eval_main_scores_stock_on_one_episode_per_dataset(tmp_path: Path) -> None:
    """End to end on the catalog: decode, ONNX Runtime, reports, recording and gallery (stock against itself)."""
    import socket

    from handtrack.apis.eval_egohand_rtdetr import WORK, Config, main

    if not (WORK / "holdout.json").exists():
        pytest.skip(f"needs the RT-DETR hold-out {WORK / 'holdout.json'}")
    try:
        socket.create_connection(("127.0.0.1", 51235), timeout=2).close()
    except OSError:
        pytest.skip("needs the catalog server rerun+http://127.0.0.1:51235")
    results = main(Config(names=("stock", "again"), models=(Path("stock"), Path("stock")), out_dir=tmp_path / "eval", max_episodes=1,
                          visuals=True, media_dir=tmp_path / "media"))
    assert {r.dataset for r in results} == {"dataforge-gsi-robocap", "dataforge-gen-humanego"}
    assert (tmp_path / "eval" / "stock.json").exists() and (tmp_path / "eval" / "comparison.md").exists()
    assert (tmp_path / "media" / "rerun" / "egohand-rtdetr-heldout.rrd").stat().st_size > 0
    assert list((tmp_path / "media" / "gallery").glob("*.jpg"))
