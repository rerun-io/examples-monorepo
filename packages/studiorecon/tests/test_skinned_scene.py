"""Room and skinned people in one pass: the room alone looks as the room's own model draws it, and walls hide people."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")

from open4dgs.trigs_adapter import camera_config  # noqa: E402
from synthetic_bodies import synthetic_bodies  # noqa: E402
from synthetic_models import room_model  # noqa: E402
from synthetic_scene import COLOURS, SyntheticScene, synthetic_scene  # noqa: E402

from studiorecon.clip import raster_clip  # noqa: E402
from studiorecon.people_on_bodies import SkinnedClip  # noqa: E402
from studiorecon.skinned import SH_DC, SkinnedConfig, SkinnedPeople  # noqa: E402
from studiorecon.skinned_scene import SkinnedScene, load_models  # noqa: E402


def people_model(scene: SyntheticScene, move: tuple[float, float, float] = (0.0, 0.0, 0.0), shown: bool = True) -> SkinnedClip:
    """Untrained splats on the true bodies, opaque and in the people's own colours."""
    bodies = [dataclasses.replace(body, places=body.places + torch.tensor(move)) for body in synthetic_bodies(scene)]
    people = SkinnedPeople(bodies, SkinnedConfig(splats=3000), torch.device("cpu"))
    with torch.no_grad():
        people.opacity.fill_(6.0 if shown else -20.0)
        people.colour.copy_((torch.from_numpy(COLOURS).float().repeat_interleave(3000, dim=0) - 0.5) / SH_DC)
    return SkinnedClip.for_clip(people, scene.clip)


@pytest.mark.integration
def test_one_pass_shows_the_room_and_the_people_before_it_and_no_one_behind_the_wall(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU (gsplat rasterization)")
    cuda = torch.device("cuda")
    scene = synthetic_scene(size=(320, 240))
    raster = raster_clip(scene.clip)
    cameras = camera_config(raster.world_T_cam, raster.K, raster.sizes, cuda)
    room_model(scene).save(tmp_path / "room.pt")

    def drawn(people: SkinnedClip, camera: int) -> tuple[torch.Tensor, SkinnedScene]:
        people.save(tmp_path / "people.pt")
        joined, alone = load_models(tmp_path / "room.pt", tmp_path / "people.pt", cuda)
        assert isinstance(joined, SkinnedScene) and isinstance(alone, SkinnedClip) and joined.num_frames == 8
        return joined.render(cameras, camera, 5)[0], joined

    for camera in (0, 3):
        empty, model = drawn(people_model(scene, shown=False), camera)
        alone = model.room.render(cameras, camera, 0)[0]
        np.testing.assert_allclose(empty.cpu(), alone.cpu(), atol=0.02)
        behind, _ = drawn(people_model(scene, move=(0.0, 0.0, -40.0)), camera)  # far under the floor
        solid = model.room.render(cameras, camera, 0)[1][..., 0] > 0.999
        np.testing.assert_allclose(behind[solid].cpu(), alone[solid].cpu(), atol=0.03)
        before, model = drawn(people_model(scene, move=(0.0, 0.0, 0.15)), camera)  # off the floor, whose splats rightly cover the soles
        figure, alpha = model.people.render(cameras, camera, 5)
        people = alpha[..., 0] > 0.995
        assert people.sum() > 500
        np.testing.assert_allclose(before[people].cpu(), figure[people].cpu(), atol=0.03)


@pytest.mark.integration
def test_what_is_nearer_than_the_limit_is_not_drawn(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU (gsplat rasterization)")
    cuda = torch.device("cuda")
    scene = synthetic_scene(size=(320, 240))
    raster = raster_clip(scene.clip)
    cameras = camera_config(raster.world_T_cam, raster.K, raster.sizes, cuda)
    eye = raster.world_T_cam[0, :3, 3]
    small = [dataclasses.replace(body, rest_vertices=0.3 * body.rest_vertices, places=eye.expand(8, 3).clone()) for body in synthetic_bodies(scene)]  # at most 26 cm from the lens
    people = SkinnedPeople(small, SkinnedConfig(splats=3000), torch.device("cpu"))
    with torch.no_grad():
        people.opacity.fill_(6.0)
    room_model(scene).save(tmp_path / "room.pt")
    SkinnedClip.for_clip(people, scene.clip).save(tmp_path / "people.pt")
    joined, alone = load_models(tmp_path / "room.pt", tmp_path / "people.pt", cuda)
    assert isinstance(joined, SkinnedScene)
    empty = joined.room.render(cameras, 0, 0, near_m=0.3)[0]
    assert float((joined.render(cameras, 0, 5)[0] - empty).abs().mean()) > 0.05
    np.testing.assert_allclose(joined.render(cameras, 0, 5, near_m=0.3)[0].cpu(), empty.cpu(), atol=0.02)
    assert float(alone.render(cameras, 0, 5, near_m=0.3)[1].max()) < 1e-3
