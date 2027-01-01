"""The people: a start cloud on every person's own body, somebody without joints left out, and a model that holds between the cameras."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")

from open4dgs.init_cloud import read_init_cloud  # noqa: E402
from open4dgs.prior import ClipPriors, camera_normals, encode_normals  # noqa: E402
from open4dgs.properties import rrd_cells  # noqa: E402
from open4dgs.trigs_adapter import TrainConfig, TrainedClip, camera_config, untrained_clip  # noqa: E402
from rerun.chunk import RrdReader  # noqa: E402
from simplecv.run_record import start_run  # noqa: E402
from synthetic_scene import COLOURS, RADII, SyntheticScene, synthetic_scene  # noqa: E402

from studiorecon.clip import raster_clip  # noqa: E402
from studiorecon.contract import PRED_ROOT, checkpoint_file, layer_file  # noqa: E402
from studiorecon.people import PeopleConfig, PeopleStart, read_people_layer, start_people, train_people, write_people  # noqa: E402

CPU = torch.device("cpu")
CONFIG = PeopleConfig(keyframe_step=2, points_per_view=500)


def moge_maps(scene: SyntheticScene) -> ClipPriors:
    """What MoGe-2 gives of the scene: the right shape, but every camera with a scale and a shift of its own."""
    depth = [torch.from_numpy(scene.depth_m[camera] * (0.8 + 0.1 * camera) + 0.2 * camera) for camera in range(4)]
    truth = torch.from_numpy(scene.depth_m)
    normals = [camera_normals(truth[c], scene.clip.K[c].expand(truth.shape[1], 3, 3)) for c in range(4)]
    return ClipPriors(
        camera_names=scene.clip.camera_names,
        frame_indices=scene.clip.frame_indices,
        depth=tuple(d.half() for d in depth),
        normals=tuple(encode_normals(n, n.norm(dim=-1) > 0.5) for n in normals),
    )


def without_joints(scene: SyntheticScene, people: list[int]) -> SyntheticScene:
    """The scene with people whom no two cameras agree on."""
    xyz, confidence = scene.joints.xyz.copy(), scene.joints.confidence.copy()
    xyz[people], confidence[people] = np.nan, 0.0
    return dataclasses.replace(scene, joints=dataclasses.replace(scene.joints, xyz=xyz, confidence=confidence))


def start(scene: SyntheticScene) -> PeopleStart:
    return start_people("take", scene.clip, scene.people, scene.joints, moge_maps(scene), CONFIG, CPU)


def test_every_start_point_is_on_the_person_of_its_colour_and_moves_along() -> None:
    scene = synthetic_scene(size=(320, 240))
    begin = start(scene)
    cloud = begin.cloud
    assert begin.people == (0, 1) and begin.left_out == {}
    assert cloud.keyframes.tolist() == [0, 2, 4, 6]
    who = np.linalg.norm(cloud.colors[:, None] / cloud.colors.sum(axis=1)[:, None, None] - COLOURS / COLOURS.sum(axis=1)[:, None], axis=-1).argmin(axis=1)
    for person, velocity in enumerate(([0.03, 0.0, 0.0], [0.0, -0.03, 0.0])):
        own = who == person
        assert own.sum() > 2000
        centres = np.array([[-0.7 + 0.03 * f, -0.5, 0.85] if person == 0 else [0.6, 0.7 - 0.03 * f, 0.85] for f in cloud.frames[own]])
        radius = np.linalg.norm((cloud.positions[own] - centres) / RADII, axis=1)
        # The joints lie inside the body and MoGe's depth on its skin: the fit puts the skin that much too deep, but not
        # by the 0.2 m and more that the cameras' own scales are off.
        assert np.median(np.abs(radius - 1.0)) * RADII[0] < 0.12 and np.quantile(radius, 0.99) < 1.3
        np.testing.assert_allclose(cloud.velocities[own], np.tile(velocity, (own.sum(), 1)), atol=1e-4)


def test_somebody_without_joints_is_left_out_and_the_others_stay() -> None:
    scene = synthetic_scene(size=(320, 240))
    alone = start(without_joints(scene, [1]))
    assert alone.people == (0,)
    assert list(alone.left_out) == [1] and alone.left_out[1].startswith("no start points; 0 joints")
    assert 0 < alone.cloud.num_rows < start(scene).cloud.num_rows


def test_a_window_without_anybody_is_refused() -> None:
    with pytest.raises(ValueError, match="nobody"):
        start(without_joints(synthetic_scene(), [0, 1]))


@pytest.mark.integration
def test_the_layer_says_who_is_in_the_model_and_holds_the_start_cloud(tmp_path: Path) -> None:
    scene = without_joints(synthetic_scene(size=(320, 240)), [0])
    begin = start(scene)
    model = dataclasses.replace(untrained_clip(scene.clip, begin.cloud, TrainConfig(), (), CPU), scalars={"loss/total": [(0, 0.5), (25, 0.25)]})
    write_people(tmp_path, "take", 3, begin, model, start_run(CONFIG, source=Path(__file__)))
    layer = layer_file(tmp_path, "people_w003", "take")
    cells = rrd_cells(RrdReader(layer), "people_w003")
    assert cells["people"] == [1] and cells["left_out"] == [0]
    assert cells["frames"] == [0, 8]
    assert read_people_layer(tmp_path, "take", 3) == ((1,), begin.left_out)
    assert cells["left_out_why"] == [begin.left_out[0]]
    assert rrd_cells(RrdReader(layer), "run_people_w003")["segment"] == ["take"]
    stored = read_init_cloud(layer, f"{PRED_ROOT}/window_003/start_cloud")
    np.testing.assert_array_equal(stored.positions, begin.cloud.positions)
    loaded = TrainedClip.load(checkpoint_file(tmp_path, "people_w003", "take"), CPU)
    assert loaded.num_frames == 8 and len(loaded.params["means"]) == begin.cloud.num_rows


@pytest.mark.integration
def test_the_trained_people_hold_in_a_camera_between_the_inputs() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU (gsplat rasterization)")
    scene, between = synthetic_scene(size=(320, 240)), synthetic_scene(size=(320, 240), start=np.pi / 4)
    priors = moge_maps(scene)
    config = dataclasses.replace(CONFIG, train=TrainConfig(steps=800))
    begin = start_people("take", scene.clip, scene.people, scene.joints, priors, config, torch.device("cuda"))
    model = train_people(scene.clip, scene.people, begin, priors, config)
    raster = raster_clip(between.clip)
    cameras = camera_config(raster.world_T_cam, raster.K, raster.sizes, torch.device("cuda"))
    for camera in range(4):
        rgb, alpha = model.render(cameras, camera, 5)
        truth = between.people.mask(camera)[5]
        drawn = alpha[..., 0].cpu() > 0.5
        assert float((drawn & truth).sum() / (drawn | truth).sum()) > 0.85
        both = drawn & truth
        assert float((rgb.cpu()[both] - between.clip.frames[camera][5][both] / 255.0).abs().mean()) < 0.1
