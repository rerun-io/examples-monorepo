"""The people as splats on their bodies, as a way the stage `people` works: what it trains on, its checkpoint, its layer, and the trained people
in a camera between the inputs."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")

from open4dgs.properties import rrd_cells  # noqa: E402
from open4dgs.trigs_adapter import TrainedClip, camera_config  # noqa: E402
from rerun.chunk import RrdReader  # noqa: E402
from simplecv.run_record import start_run  # noqa: E402
from synthetic_bodies import synthetic_bodies  # noqa: E402
from synthetic_scene import synthetic_scene  # noqa: E402
from test_people import moge_maps, start  # noqa: E402

from studiorecon.clip import raster_clip  # noqa: E402
from studiorecon.contract import checkpoint_file, layer_file  # noqa: E402
from studiorecon.people import read_people_layer  # noqa: E402
from studiorecon.people_on_bodies import SkinnedClip, films_of, load_people, train_on_bodies, write_skinned_people  # noqa: E402
from studiorecon.skinned import SkinnedConfig, SkinnedPeople  # noqa: E402

CPU = torch.device("cpu")
SMALL = SkinnedConfig(splats=200, seed=7)


def untrained(scene) -> SkinnedClip:
    return SkinnedClip.for_clip(SkinnedPeople(list(synthetic_bodies(scene)), SMALL, CPU), scene.clip)


def test_a_film_shows_only_the_people_with_a_body_and_has_the_rasterizers_lens() -> None:
    scene = synthetic_scene(frames=4)
    films = films_of(scene.clip, scene.people, moge_maps(scene), (1,))
    assert len(films) == 4 and films[2].people == (0,)
    np.testing.assert_array_equal(films[2].masks, scene.people.mask(2, (1,)))
    np.testing.assert_allclose(films[2].K[3] - scene.clip.K[2], [[0, 0, 0.5], [0, 0, 0.5], [0, 0, 0]])
    assert films[2].depth is not None and films[2].depth.dtype == torch.float32


def test_a_film_shows_what_a_person_holds_when_it_is_in_the_model() -> None:
    scene = synthetic_scene(frames=4)
    ids = tuple(torch.zeros_like(image) for image in scene.people.ids)
    for image in ids:
        image[:, :5, :5], image[:, 5:9, :5] = 1, 2  # held by person 0, and by person 1
    film = films_of(scene.clip, scene.people, moge_maps(scene), (0, 1, 101), ids)[0]
    extra = film.masks & ~scene.people.mask(0, (0, 1))
    assert extra[:, 5:9, :5].all() and not extra[:, :5, :5].any()


def test_the_checkpoint_gives_the_same_people_back(tmp_path: Path) -> None:
    scene = synthetic_scene(frames=6)
    clip = untrained(scene)
    with torch.no_grad():
        clip.people.places += 0.01 * torch.randn_like(clip.people.places)
        clip.people.root_change += 0.02
    clip.people.degree, clip.people.with_time = 1, True
    clip.save(tmp_path / "people.pt")
    loaded = load_people(tmp_path / "people.pt", CPU)
    assert isinstance(loaded, SkinnedClip)
    for mine, theirs in zip(clip.people.at(4), loaded.people.at(4), strict=True):
        np.testing.assert_allclose(mine.detach(), theirs.detach(), atol=1e-6)
    assert (loaded.people.degree, loaded.people.with_time, loaded.num_frames) == (1, True, 6)
    assert loaded.meta.train.seed == 7 and loaded.meta.sizes == scene.clip.sizes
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
    off = tuple(dataclasses.replace(body, places=body.places + torch.tensor([0.02, 0.0, 0.0])) for body in synthetic_bodies(scene))  # a fit is never exact
    model = train_on_bodies(scene.clip, scene.people, off, moge_maps(scene), SkinnedConfig(steps=800, splats=4000), torch.device("cuda"))
    raster = raster_clip(between.clip)
    cameras = camera_config(raster.world_T_cam, raster.K, raster.sizes, torch.device("cuda"))
    for camera in range(4):
        rgb, alpha = model.render(cameras, camera, 5)
        truth, drawn = between.people.mask(camera)[5], alpha[..., 0].cpu() > 0.5
        assert float((drawn & truth).sum() / (drawn | truth).sum()) > 0.85
        both = drawn & truth
        assert float((rgb.cpu()[both] - between.clip.frames[camera][5][both] / 255.0).abs().mean()) < 0.1
