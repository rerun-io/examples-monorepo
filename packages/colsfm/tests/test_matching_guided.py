from pathlib import Path

import numpy as np
import pycolmap
import pytest
import torch

from colsfm.frames_meta import KeyframeMeta
from colsfm.loop_pose import bearings_of
from colsfm.matching_guided import epipolar_mask, mutual_matches, roll_deg, select_revisit_anchors, split_pairs


@pytest.mark.parametrize("model", ["PINHOLE", "OPENCV_FISHEYE", "FULL_OPENCV"])
def test_translation_and_rotation(model: str) -> None:
    camera = pycolmap.Camera.create_from_model_name(1, model, 400.0, 800, 600)
    rays = torch.tensor(bearings_of(camera, np.array([[400.0, 300.0], [500.0, 300.0], [400.0, 400.0]])), dtype=torch.float32)[None]
    rotation = torch.eye(3)[None]
    translation = torch.tensor([[0.01, 0.0, 0.0]])
    assert epipolar_mask(rays, rays, rotation, translation, 3.0)[0].tolist() == [[True, True, False], [True, True, False], [False, False, True]]
    quarter_turn = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    assert epipolar_mask(rays, rays, quarter_turn, translation * 0.001, 3.0)[0].tolist() == [
        [True, False, False],
        [False, False, True],
        [False, False, False],
    ]


def test_hybrid_routes_only_high_roll() -> None:
    turn = pycolmap.Rigid3d(pycolmap.Rotation3d(np.array([0.0, 0.0, -np.pi / 2])), np.zeros(3))
    assert roll_deg(turn) == pytest.approx(90.0)
    poses = {1: pycolmap.Rigid3d(), 2: pycolmap.Rigid3d(), 3: turn}
    low, high = split_pairs([(1, 2), (1, 3), (3, 2)], poses, 30.0)
    assert low == [(1, 2)]
    assert high == [(1, 3), (3, 2)]


def test_mutual_ratio_and_minimum_cosine() -> None:
    similarities = torch.tensor([[[0.96, 0.2, 0.1, 0.3], [0.95, 0.4, 0.2, 0.1], [0.2, 0.90, 0.89, 0.2], [0.3, 0.2, 0.1, 0.74]]])
    assert mutual_matches(similarities, 0.85, 0.75).tolist() == [[0, -1, -1, -1]]


def test_fisheye_near_horizon() -> None:
    camera = pycolmap.Camera.create_from_model_name(1, "OPENCV_FISHEYE", 290.0, 1000, 1000)
    rays = torch.tensor(bearings_of(camera, np.array([[955.0, 500.0], [500.0, 955.0]])), dtype=torch.float32)[None]
    assert torch.isfinite(rays).all() and rays[0, 0, 0] > 0.999
    assert epipolar_mask(rays, rays, torch.eye(3)[None], torch.zeros(1, 3), 3.0)[0].tolist() == [[True, False], [False, True]]


def test_guided_rejects_cpu_runtime(tmp_path: Path) -> None:
    from colsfm.run_config import PipelineOptions, resolve_run

    with pytest.raises(ValueError, match="TensorRT"):
        resolve_run(PipelineOptions(input_dir=tmp_path, output_dir=tmp_path, raco_precision="fp32", matching_backend="hybrid", inference_runtime="onnxruntime"))


def test_single_candidate_ties_and_squared_ratio() -> None:
    scores = torch.tensor(
        [[[0.8, -torch.inf, -torch.inf, -torch.inf], [0.1, 0.9, 0.87, 0.1], [0.1, 0.1, 1.0, 1.0], [-torch.inf, -torch.inf, -torch.inf, -torch.inf]]]
    )
    assert mutual_matches(scores, 0.85, 0.75).tolist() == [[0, -1, -1, -1]]


def test_anchor_partition() -> None:
    frames = {
        i: KeyframeMeta(i, i % 2, 100 * (i // 2), str(i), pycolmap.Rigid3d(), i // 2, 0)
        for i in range(10)
    }
    pairs = [(9, 0), (0, 2), (3, 1), (2, 8)]
    assert select_revisit_anchors([], frames, rig_stride=2, min_per_camera_pair=0) == ([], [])
    assert select_revisit_anchors(pairs, frames, rig_stride=1, min_per_camera_pair=0) == (pairs, [])
    assert select_revisit_anchors(pairs, frames, rig_stride=2, min_per_camera_pair=0) == (pairs[:2], pairs[2:])


def test_anchor_overlap_and_camera_coverage() -> None:
    frames = {i: KeyframeMeta(i, i % 2, i * 50, str(i), pycolmap.Rigid3d(), i, 0) for i in range(10)}
    frames[1].world_T_cam.rotation = pycolmap.Rotation3d(np.array([0.0, np.pi / 2, 0.0]))
    frames[2].world_T_cam.translation = np.ones(3)
    pairs = [(1, 0), (0, 2), (0, 3), (5, 0), (0, 7), (0, 9)]
    assert select_revisit_anchors(pairs, frames, rig_stride=10, min_per_camera_pair=0) == ([(0, 3)], pairs[:2] + pairs[3:])
    anchors, remaining = select_revisit_anchors(pairs, frames, rig_stride=10, min_per_camera_pair=2)
    assert anchors == pairs[:3]
    assert remaining == pairs[3:]
    assert set(anchors).isdisjoint(remaining)
    assert sorted(anchors + remaining) == sorted(pairs)
    assert select_revisit_anchors(pairs, frames, rig_stride=10, min_per_camera_pair=12) == (pairs, [])


def test_anchor_floor_samples_in_time_order() -> None:
    frames = {i: KeyframeMeta(i, int(i != 0), i * 10, str(i), pycolmap.Rigid3d(), i, 0) for i in range(7)}
    pairs = [(0, 1), (6, 0), (0, 5), (0, 2), (3, 0), (4, 0)]
    anchors, remaining = select_revisit_anchors(pairs, frames, rig_stride=8, min_per_camera_pair=3)
    assert anchors == [(0, 1), (0, 5), (3, 0)]
    assert remaining == [(6, 0), (0, 2), (4, 0)]
