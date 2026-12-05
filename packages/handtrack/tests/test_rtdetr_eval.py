"""Unit tests of the RT-DETR held-out evaluation: frame sampling, recording picks."""
from pathlib import Path

import pytest
import torch

from handtrack.eval.rtdetr_eval import Detections, ImageResult, eval_frames
from handtrack.eval.rtdetr_visuals import outcome, pick


def detections(boxes: list[list[float]], scores: list[float], labels: list[int]) -> Detections:
    return Detections(boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), scores=torch.tensor(scores, dtype=torch.float32),
                      labels=torch.tensor(labels, dtype=torch.int64))


def image(truth: list[list[float]], visible: list[int], models: dict[str, Detections], segment: str = "s0", dataset: str = "d") -> ImageResult:
    return ImageResult(dataset=dataset, segment=segment, frame=0, camera=0, truth_boxes=torch.tensor(truth, dtype=torch.float32).reshape(-1, 4),
                       truth_labels=torch.tensor([1, 2][: len(truth)], dtype=torch.int64), visible=torch.tensor(visible, dtype=torch.int64), detections=models)


def test_eval_frames_spreads_runs_and_avoids_validation_frames() -> None:
    frames: dict[str, list[int]] = eval_frames({"a": (0, 99), "b": (0, 3)}, {"a": [10, 11, 12]}, runs=2, run_length=5, seed=1)
    assert len(frames["a"]) == 10
    assert not {10, 11, 12} & set(frames["a"])
    assert min(frames["a"][5:]) >= 50  # the second run lies in the second half
    assert "b" not in frames  # 4 frames: no room for a run of 5 in either half
    assert frames == eval_frames({"a": (0, 99), "b": (0, 3)}, {"a": [10, 11, 12]}, runs=2, run_length=5, seed=1)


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
    """End to end on the catalog (``RTDETR_CATALOG_URL``, default the standing :51235): decode, score, reports and the recording."""
    import os
    import socket
    from urllib.parse import urlparse

    from serde.json import from_json

    from handtrack.apis.eval_egohand_rtdetr import Config, main
    from handtrack.eval.rtdetr_eval import ModelReport

    url: str = os.environ.get("RTDETR_CATALOG_URL", "rerun+http://127.0.0.1:51235")
    try:
        socket.create_connection((urlparse(url).hostname, urlparse(url).port), timeout=2).close()
    except OSError:
        pytest.skip(f"needs the catalog server {url}")
    results = main(Config(names=("stock", "again"), models=(Path("stock"), Path("stock")), catalog_url=url, out_dir=tmp_path, max_episodes=1, visuals=True))
    assert {r.dataset for r in results} == {"dataforge-gsi-robocap", "dataforge-gen-humanego"}
    report: ModelReport = from_json(ModelReport, (tmp_path / "stock.json").read_text())
    for dataset in report.datasets:
        assert dataset.truth_vis5_16 + dataset.truth_vis17_21 > 0 and dataset.metrics.ap50 is not None and dataset.metrics.ap50 > 0.5
    assert "torch" in report.runtime and (tmp_path / "comparison.md").exists()
    assert (tmp_path / "rerun" / "egohand-rtdetr-heldout.rrd").stat().st_size > 0
