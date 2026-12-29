import numpy as np
import trimesh

from simtwin.person_shoes import build_foot_last


def fixture_last():
    rng = np.random.default_rng(0)
    pts = rng.uniform([-0.06, -0.04, 0], [0.18, 0.04, 0.07], (500, 3))
    return build_foot_last(np.vstack([pts, [0.4, 0, 0.149]]))


def test_closed_flat_last():
    vertices, faces, uv = fixture_last()
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    assert mesh.is_volume and mesh.is_watertight
    assert vertices[:, 0].max() < 0.20
    assert np.allclose(vertices[48:96, 2], 0.012)
    assert 1800 <= len(faces) <= 2400
    assert vertices[:, 2].min() == 0
    assert (vertices[:, 2] == 0).sum() == 49
    assert np.ptp(uv[:-96, :, 0], axis=1).max() < 0.022
    assert (uv >= 0).all() and (uv <= 0.99999).all()
    assert uv[:, :, 1].max() < 0.5
    assert np.all(np.abs(np.linalg.det(uv[:, 1:] - uv[:, :1])) > 1e-8)


def test_training_observations_use_available_labels(tmp_path):
    from types import SimpleNamespace

    import h5py

    from simtwin.person_shoes import observations

    key = ("front", 0)
    cache = SimpleNamespace(
        human_mask={key: np.ones((1, 3), bool)},
        object_mask={key: np.array([[False, False, True]])},
        rgb={key: np.array([[[0] * 3, [120] * 3, [120] * 3]], np.uint8)},
        depth_m={key: np.ones((1, 3), np.float32)},
        cam_poses={"front": np.eye(4)},
        cam_K={"front": np.eye(3)},
    )
    cal = SimpleNamespace(cameras=["front"], gains=[[1] * 3], biases=[[0] * 3])
    assert next(observations(cache, (0,), tmp_path, cal))[3].tolist() == [[False, True, False]]
    with h5py.File(tmp_path / "front.h5", "w") as h:
        h["frame_indices"] = [0]
        h["labels"] = np.array([[[5, 0, 5]]], np.uint8)
    assert next(observations(cache, (0,), tmp_path, cal))[3].tolist() == [[True, False, False]]


def test_containment_after_motion():
    from simtwin.person_shoes import outside

    vertices, faces, _ = fixture_last()
    points = np.array([[0.061, 0.001, 0.0045], [0.061, 0.001, -0.006]])
    for shift in (0.0, 1.2):
        np.testing.assert_array_equal(outside(points + shift, vertices + shift, faces), [False, True])


def test_reject_held_out_frames():
    import pytest

    from simtwin.person_eval import MAIN_HELD_OUT_FRAMES
    from simtwin.person_shoes import observations

    with pytest.raises(ValueError, match="Held-out"):
        next(observations(None, MAIN_HELD_OUT_FRAMES, None, None))

    with pytest.raises(ValueError, match="Held-out"):
        next(observations(None, (6,), None, None, held_out_frames=(6,)))
