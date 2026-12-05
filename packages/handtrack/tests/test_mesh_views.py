import math

import numpy as np
import pyarrow as pa
import torch

from handtrack.data.mesh_views import hidden_by_other_hand, mesh_circles, mesh_vertices, to_cameras
from handtrack.data.rerun_source import MAX_SPANS, SPAN_EVERY, SPAN_FRAMES, frame_spans
from handtrack.geometry.camera import CameraRig
from handtrack.geometry.letterbox import letterbox_for
from handtrack.labels.coco2d import COCO_SLOTS, coco133_hands
from handtrack.labels.validity import HandLabel

CPU: torch.device = torch.device("cpu")


def _pinhole() -> CameraRig:
    """One 640x480 pinhole camera at the rig origin looking down +z, f = 320 px."""
    return CameraRig(names=("/world/rig_00/cam_00",), image_size=torch.tensor([[640.0, 480.0]]), cam_from_rig=torch.eye(4)[None],
                     focal=torch.tensor([[320.0, 320.0]]), principal=torch.tensor([[319.5, 239.5]]), fisheye62=None)


def test_mesh_circle_encloses_the_projected_vertices_in_front_and_inside_the_image() -> None:
    # A ring of radius 0.1 m at 1 m depth projects to a 32 px circle about the principal point; a vertex behind the camera is ignored.
    ring = [[0.1 * math.cos(a), 0.1 * math.sin(a), 1.0] for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
    vertices = torch.tensor([[ring + [[0.0, 0.0, -1.0]], ring + [[0.0, 0.0, -1.0]]]], dtype=torch.float32)  # (k=1, 2, 17, 3)
    vertices[0, 1] = torch.nan  # the right hand has no mesh on this frame
    rig = _pinhole()
    circles = mesh_circles(rig, to_cameras(rig, torch.eye(4)[None], vertices), [letterbox_for(640, 480)])
    torch.testing.assert_close(circles[0, 0, 0], torch.tensor([319.5, 239.5, 32.0]), atol=0.2, rtol=0.0)
    assert bool(circles[0, 0, 1].isnan().all())


def test_a_keypoint_behind_the_other_hands_mesh_is_hidden_and_an_unblocked_one_is_not() -> None:
    points = torch.full((1, 1, 2, 21, 3), torch.nan)
    points[0, 0, 0, 0] = torch.tensor([0.0, 0.0, 1.0])  # left wrist, straight ahead
    points[0, 0, 0, 1] = torch.tensor([0.5, 0.0, 1.0])  # left thumb, off to the side
    vertices = torch.full((1, 1, 2, 3, 3), torch.nan)
    vertices[0, 0, 1] = torch.tensor([[-0.1, -0.1, 0.5], [0.1, -0.1, 0.5], [0.0, 0.1, 0.5]])  # right-hand triangle between camera and wrist
    hidden = hidden_by_other_hand(points, vertices, torch.tensor([[0, 1, 2]]), device=CPU)
    assert hidden[0, 0, 0, :2].tolist() == [True, False]
    assert not bool(hidden[0, 0, 1].any()), "a hand without points is hidden nowhere"


def test_mesh_rows_that_are_cleared_or_nan_are_not_usable() -> None:
    mesh = [[0.0, 0.0, 1.0]] * 3
    column = pa.array([mesh, None, [[math.nan, 0.0, 1.0]] * 3], type=pa.list_(pa.list_(pa.float32(), 3)))
    table = pa.table({"/world/gt/hands/left/mesh:Mesh3D:vertex_positions": column, "/world/gt/hands/right/mesh:Mesh3D:vertex_positions": column})
    vertices, ok = mesh_vertices(table, 3)
    assert vertices.shape == (3, 2, 3, 3)
    assert ok.tolist() == [[True, True], [False, False], [False, False]]


def test_frames_without_any_mesh_keep_the_topology_size_and_are_not_trusted() -> None:
    # A group of frames where both hands' mesh rows are cleared: the vertex count comes from the topology, not from the rows.
    column = pa.array([None] * 4, type=pa.list_(pa.list_(pa.float32(), 3)))
    table = pa.table({"/world/gt/hands/left/mesh:Mesh3D:vertex_positions": column, "/world/gt/hands/right/mesh:Mesh3D:vertex_positions": column})
    vertices, ok = mesh_vertices(table, 3)
    assert vertices.shape == (4, 2, 3, 3) and bool(vertices.isnan().all())
    assert not bool(ok.any())


def test_hidden_keypoints_do_not_count_towards_presence() -> None:
    slots = sorted(COCO_SLOTS)
    uv = torch.full((1, 133, 2), math.nan)
    confidence = torch.zeros((1, 133))
    for i, slot in enumerate(slots):
        uv[0, slot] = torch.tensor([100.0 + i, 200.0])
        confidence[0, slot] = 1.0
    hidden = torch.zeros((1, 2, 21), dtype=torch.bool)
    hidden[0, 0, [COCO_SLOTS[s] for s in slots[:5]]] = True  # 15 of 20 left)
    both = torch.tensor([[True, True]])
    assert coco133_hands(uv, confidence, both, letterbox_for(640, 480)).hand_label[0, 0] == int(HandLabel.PRESENT)
    hands = coco133_hands(uv, confidence, both, letterbox_for(640, 480), hidden=hidden)
    assert hands.hand_label[0, 0] == int(HandLabel.PARTIAL)
    assert int(hands.in_front[0, 0].sum()) == 15


def test_frame_spans_sample_three_fps_with_a_per_episode_cap() -> None:
    rng = np.random.default_rng(0)
    short = frame_spans(100, 100 + 553, rng)  # an 18 s GSI episode at 30 fps
    assert len(short) == 554 // SPAN_EVERY
    long = frame_spans(0, 3043, rng)  # a 101 s Gen-HumanEgo episode
    assert len(long) == MAX_SPANS
    for spans, (lo, hi) in ((short, (100, 653)), (long, (0, 3043))):
        assert all(lo <= a <= b <= hi and b - a + 1 == SPAN_FRAMES for a, b in spans)
        assert all(b1 < a2 for (_, b1), (a2, _) in zip(spans, spans[1:], strict=False)), "spans do not overlap"
    assert frame_spans(0, 3, rng) == [(0, 3)], "an episode shorter than a span is one clipped span"


def test_training_keeps_only_episodes_with_one_known_non_held_shard() -> None:
    from handtrack.data.rerun_source import known_shard_segments

    ids = ["kept", "held-at-freeze", "held-registered-later", "no-provenance", "empty", "two-shards"]
    shards = [["shard-0001"], ["shard-0072"], ["shard-0072"], None, [], ["shard-0001", "shard-0002"]]
    assert known_shard_segments(ids, shards, {"shard-0072"}) == ["kept"]
