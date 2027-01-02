"""The people as splats on their bodies, as a way the stage `people` works: what it trains on, its checkpoint, its layer, and the trained people
in a camera between the inputs."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import torch

pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")

from open4dgs.catalog_clip import FRAME_TIMELINE  # noqa: E402
from open4dgs.properties import rrd_cells  # noqa: E402
from open4dgs.trigs_adapter import TrainedClip, camera_config  # noqa: E402
from rerun.chunk import RrdReader  # noqa: E402
from scene_files import SEGMENT, write_scene_folder  # noqa: E402
from simplecv.catalog_layers import atomic_recording  # noqa: E402
from simplecv.run_record import start_run  # noqa: E402
from synthetic_bodies import synthetic_bodies  # noqa: E402
from synthetic_scene import synthetic_scene  # noqa: E402
from test_body_fit import before_the_camera  # noqa: E402
from test_people import moge_maps, start  # noqa: E402

from studiorecon import people_on_bodies  # noqa: E402
from studiorecon.body_fit import log_bodies  # noqa: E402
from studiorecon.clip import raster_clip  # noqa: E402
from studiorecon.contract import checkpoint_file, layer_file  # noqa: E402
from studiorecon.held import Rod, write_held  # noqa: E402
from studiorecon.people import read_people_layer  # noqa: E402
from studiorecon.people_on_bodies import SkinnedClip, load_people, shown_masks, train_on_bodies, write_skinned_people  # noqa: E402
from studiorecon.skinned import SkinnedConfig, SkinnedPeople  # noqa: E402

CPU = torch.device("cpu")
SMALL = SkinnedConfig(splats=200, seed=7)


def untrained(scene) -> SkinnedClip:
    return SkinnedClip.for_clip(SkinnedPeople(synthetic_bodies(scene), SMALL, CPU), scene.clip)


def test_what_a_person_holds_is_shown_when_it_is_in_the_model() -> None:
    scene = synthetic_scene(frames=4)
    held = tuple(torch.zeros_like(image) for image in scene.people.ids)
    for image in held:
        image[:, :5, :5], image[:, 5:9, :5] = 1, 2  # held by person 0, and by person 1
    person = synthetic_bodies(scene)[1]
    shown = shown_masks(scene.people, [person, dataclasses.replace(person, person=101)], held)[0]
    np.testing.assert_array_equal(shown[:, 9:], scene.people.mask(0, (1,))[:, 9:])
    assert shown[:, 5:9, :5].all() and not shown[:, :5, :5].any()


def test_a_frame_without_a_fit_asks_the_others_for_nothing() -> None:
    """Splats of who is not there are clear, so their pixels must not be a target: not the person's, and not those of what they hold."""
    scene = synthetic_scene(frames=5)
    held = tuple(torch.zeros_like(image) for image in scene.people.ids)
    for image in held:
        image[:, :5, :5] = 2  # held by person 1
    first, second = synthetic_bodies(scene)
    gone = torch.tensor([True, True, False, True, True])
    bodies = [first, dataclasses.replace(second, present=gone), dataclasses.replace(second, person=101, present=gone)]
    for camera, shown in enumerate(shown_masks(scene.people, bodies, held)):
        both = scene.people.mask(camera, (0, 1)) | (held[camera] > 0)
        np.testing.assert_array_equal(shown[gone], both[gone])
        np.testing.assert_array_equal(shown[2], scene.people.mask(camera, (0,))[2])
    nobody = shown_masks(scene.people, bodies[1:], held)
    assert not any(shown[2].any() for shown in nobody)
    thing = dataclasses.replace(second, person=101)  # a thing has frames of its own
    assert shown_masks(scene.people, [bodies[1], thing], held)[0][2].sum() == 25


def test_who_has_no_right_body_is_left_out_with_what_they_hold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Person 1's body stands before a camera that never shows them; both people hold something."""
    body, clip, people = before_the_camera(2, sees_them=False)
    scene = dataclasses.replace(synthetic_scene(frames=4), people=people)
    write_scene_folder(tmp_path, scene)
    first = synthetic_bodies(scene)[0]
    fits = [dataclasses.replace(one, weights=torch.ones(len(one.rest_vertices), 1)) for one in (first, body)]
    run = start_run(SMALL, source=Path(__file__))
    with atomic_recording(layer_file(tmp_path, "bodies", SEGMENT), application_id="studiorecon", recording_id=SEGMENT, send_properties=False) as recording:
        log_bodies(recording, fits, rr.TimeColumn(FRAME_TIMELINE, sequence=clip.frame_indices.numpy()))
    rods = [Rod(person=person, places=np.zeros((4, 3)), ways=np.tile([1.0, 0.0, 0.0], (4, 1)), back=-0.1, tip=0.5) for person in (0, 1)]
    write_held(tmp_path, SEGMENT, clip, rods, [torch.zeros_like(ids) for ids in people.ids], run)
    trained: list[list[int]] = []

    def train(clip, masks, bodies, priors, config, device) -> SkinnedClip:
        trained.append([one.person for one in bodies])
        return SkinnedClip.for_clip(SkinnedPeople(bodies, SMALL, CPU), clip)

    monkeypatch.setattr(people_on_bodies, "MoGeV2TorchPredictor", lambda: None)
    monkeypatch.setattr(people_on_bodies, "compute_clip_priors", lambda clip, names, model: moge_maps(scene))
    monkeypatch.setattr(people_on_bodies, "train_on_bodies", train)
    first_frame = int(clip.frame_indices[0])
    people_on_bodies.build_people_on_bodies(tmp_path, SEGMENT, 0, (first_frame, first_frame + 4), dataclasses.replace(SMALL, held=True), 7)
    assert trained == [[0, 100]]
    members, left_out = read_people_layer(tmp_path, SEGMENT, 0)
    assert members == (0,) and list(left_out) == [1] and clip.camera_names[2] in left_out[1]


def test_the_checkpoint_gives_the_same_people_back(tmp_path: Path) -> None:
    scene = synthetic_scene(frames=6)
    clip = untrained(scene)
    with torch.no_grad():
        clip.people.places += 0.01 * torch.randn_like(clip.people.places)
        clip.people.root_change += 0.02
    clip.save(tmp_path / "people.pt")
    loaded = load_people(tmp_path / "people.pt", CPU)
    assert isinstance(loaded, SkinnedClip)
    for mine, theirs in zip(clip.people.at(4), loaded.people.at(4), strict=True):
        np.testing.assert_allclose(mine.detach(), theirs.detach(), atol=1e-6)
    assert [body.person for body in loaded.people.bodies] == [0, 1]
    assert loaded.num_frames == 6 and loaded.meta.train.seed == 7 and loaded.meta.sizes == scene.clip.sizes
    np.testing.assert_allclose(loaded.meta.K, raster_clip(scene.clip).K)
    np.testing.assert_allclose(loaded.meta.world_T_cam, scene.clip.world_T_cam)


def test_the_layer_says_who_has_no_body(tmp_path: Path) -> None:
    scene = synthetic_scene(frames=6)
    write_skinned_people(tmp_path, "take", 0, (10, 16), untrained(scene), {4: "no body was fitted"}, start_run(SMALL, source=Path(__file__)))
    assert read_people_layer(tmp_path, "take", 0) == ((0, 1), {4: "no body was fitted"})
    assert rrd_cells(RrdReader(layer_file(tmp_path, "people_w000", "take")), "people_w000")["frames"] == [10, 16]
    assert isinstance(load_people(checkpoint_file(tmp_path, "people_w000", "take"), CPU), SkinnedClip)


@pytest.mark.integration
def test_a_checkpoint_of_free_splats_is_still_one(tmp_path: Path) -> None:
    from open4dgs.trigs_adapter import TrainConfig, untrained_clip

    scene = synthetic_scene(size=(320, 240))
    untrained_clip(scene.clip, start(scene).cloud, TrainConfig(), (), CPU).save(tmp_path / "people.pt")
    assert isinstance(load_people(tmp_path / "people.pt", CPU), TrainedClip)


@pytest.mark.integration
def test_the_skinned_people_hold_in_a_camera_between_the_inputs() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU (gsplat rasterization)")
    scene, between = synthetic_scene(size=(320, 240)), synthetic_scene(size=(320, 240), start=np.pi / 4)
    off = [dataclasses.replace(body, places=body.places + torch.tensor([0.02, 0.0, 0.0])) for body in synthetic_bodies(scene)]  # a fit is never exact
    model = train_on_bodies(scene.clip, shown_masks(scene.people, off, None), off, moge_maps(scene), SkinnedConfig(steps=800, splats=4000), torch.device("cuda"))
    raster = raster_clip(between.clip)
    cameras = camera_config(raster.world_T_cam, raster.K, raster.sizes, torch.device("cuda"))
    for camera in range(4):
        rgb, alpha = model.render(cameras, camera, 5)
        truth, drawn = between.people.mask(camera)[5], alpha[..., 0].cpu() > 0.5
        assert float((drawn & truth).sum() / (drawn | truth).sum()) > 0.85
        both = drawn & truth
        assert float((rgb.cpu()[both] - between.clip.frames[camera][5][both] / 255.0).abs().mean()) < 0.1
