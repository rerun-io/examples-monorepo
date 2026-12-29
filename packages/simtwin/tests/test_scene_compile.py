import numpy as np
import pytest
import trimesh

from simtwin.scene_compile import depth_errors, merge_specs, refine, scores


def test_merge(tmp_path):
    for i in range(2):
        (tmp_path / f"specs_{i}.json").write_text(
            '{"instances":[{"object_id":"aINDEX","design_id":"desk","category":"desk","pose_pos_m":[0.0,0.0,0.0],"yaw_rad":0.0,"movable":true,"params":{}}]}'.replace(
                "INDEX", str(i)
            )
        )
    assert len(merge_specs(tmp_path)) == 2
    (tmp_path / "specs_x.json").write_bytes((tmp_path / "specs_0.json").read_bytes())
    with pytest.raises(ValueError):
        merge_specs(tmp_path)


def test_refine():
    mesh = trimesh.creation.box([1, 0.5, 1])
    points = mesh.sample(3000, seed=12)
    transform = trimesh.transformations.rotation_matrix(0.08, [0, 0, 1])
    transform[:2, 3] = [0.05, -0.04]
    assert refine(mesh, trimesh.transform_points(points, transform)) == pytest.approx([0.05, -0.04, 0.08], abs=0.01)


def test_metrics():
    a = np.zeros((32, 32, 3), np.uint8)
    assert scores(a, a)[1] == pytest.approx(1)
    assert scores(a, a + 10)[0] == pytest.approx(28.13, abs=0.01)
    assert depth_errors(np.array([1.0, 0, 2]), np.array([1.1, 1.0, 0])) == pytest.approx([0.1])


def test_project_calibration():
    from simtwin.scene_compile import View, project

    view = View("front", np.eye(4).tolist(), (400.0, 400.0, 384.0, 288.0))
    mask, (rows, cols), depth = project(np.array([[0.0, 0.0, 2.0], [0.5, -0.5, 2.0], [0.0, 0.0, -1.0]]), view)
    assert mask.tolist() == [True, True, False]
    assert rows.tolist() == [72, 47]
    assert cols.tolist() == [96, 121]
    assert depth.tolist() == [2.0, 2.0]


def test_room_layout():
    from pathlib import Path

    specs = {s.object_id: s for s in merge_specs(Path(__file__).parents[1] / "scenes/form_hoi_office")}
    assert sum(s.design_id == "office_chair" for s in specs.values()) == 5
    assert specs["chair_jacket_01"].pose_pos_m == specs["office_chair_01"].pose_pos_m
    assert abs(np.cos(specs["workstation_desk_01"].yaw_rad - specs["workstation_desk_02"].yaw_rad)) < 0.05


def test_carton_ignores_occluded_plate(tmp_path):
    import cv2

    from simtwin.room_textures import bake
    from simtwin.scene_compile import Spec, View

    # Camera on the negative Y axis, looking horizontally at a two-tone carton.
    pose = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, -2.0], [0.0, -1.0, 0.0, 0.5], [0.0, 0.0, 0.0, 1.0]]
    view = View("front", pose, (400.0, 400.0, 384.0, 288.0))
    box = Spec("box", "cardboard_box", "box", (0.0, 0.0, 0.0), 0.0, True, {"size": [1.0, 1.0, 1.0]})
    plate = np.full((1152, 1536, 3), 60, np.uint8)
    plate[:576] = [90, 110, 130]
    (tmp_path / "plates").mkdir()
    assert cv2.imwrite(str(tmp_path / "plates/front.png"), plate)
    bake((box,), [view], tmp_path, tmp_path / "textures", np.empty((0, 3)))
    assert not list((tmp_path / "textures").glob("box*"))


def test_floor_overlap_and_blend():
    from simtwin.room_textures import blend_floor

    colors = np.full((2, 64, 64, 3), 80, np.float32)
    colors[1] = [60, 65, 70]
    weights = np.ones(colors.shape[:3], np.float32)
    weights[0, :, 48:] = 0
    colors[1, :, 48:] = [66, 71.5, 77]
    colors[1, 32, 32] *= 0.4
    result = blend_floor(colors, weights, 0)
    assert result[32, 32] == pytest.approx([80] * 3, abs=1)
    assert result[32, 60] == pytest.approx([86] * 3, abs=2)


def test_floor_preserves_detail_from_both_views():
    from simtwin.room_textures import blend_floor

    colors = np.full((2, 64, 64, 3), 80, np.float32)
    colors[:, 32, 32] = [[70] * 3, [90] * 3]
    quality = np.ones(colors.shape[:3], np.float32)
    assert blend_floor(colors, quality, 0)[32, 32] == pytest.approx([80] * 3, abs=1)
    quality[1] = 2
    assert blend_floor(colors, quality, 0)[32, 32] == pytest.approx([88] * 3, abs=1)
