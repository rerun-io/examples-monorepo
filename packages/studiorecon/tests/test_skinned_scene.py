"""Room and skinned people in one pass: the room alone looks as the room's own model draws it, and walls hide people."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")

from open4dgs.trigs_adapter import TrainedClip, camera_config  # noqa: E402
from synthetic_bodies import synthetic_bodies  # noqa: E402
from synthetic_models import room_model  # noqa: E402
from synthetic_scene import COLOURS, SyntheticScene, synthetic_scene  # noqa: E402
from trigs.core.camera import CameraConfig  # noqa: E402

from studiorecon.body import Body  # noqa: E402
from studiorecon.clip import raster_clip  # noqa: E402
from studiorecon.people_on_bodies import SkinnedClip  # noqa: E402
from studiorecon.skinned import SH_DC, SkinnedConfig, SkinnedPeople  # noqa: E402
from studiorecon.skinned_scene import SkinnedScene, load_models  # noqa: E402

CUDA = torch.device("cuda")
pytestmark = [pytest.mark.integration, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU (gsplat rasterization)")]


@pytest.fixture
def scene() -> SyntheticScene:
    return synthetic_scene(size=(320, 240))


@pytest.fixture
def cameras(scene: SyntheticScene) -> CameraConfig:
    raster = raster_clip(scene.clip)
    return camera_config(raster.world_T_cam, raster.K, raster.sizes, CUDA)


def joined(folder: Path, scene: SyntheticScene, bodies: list[Body], opacity: float = 6.0) -> SkinnedScene:
    """The room, and untrained splats on the bodies, opaque and in the people's own colours, both from their checkpoints."""
    people = SkinnedPeople(bodies, SkinnedConfig(splats=3000), torch.device("cpu"))
    with torch.no_grad():
        people.opacity.fill_(opacity)
        people.colour.copy_((torch.from_numpy(COLOURS).float().repeat_interleave(3000, dim=0) - 0.5) / SH_DC)
    SkinnedClip.for_clip(people, scene.clip).save(folder / "people.pt")
    room_model(scene).save(folder / "room.pt")
    both, alone = load_models(TrainedClip.load(folder / "room.pt", CUDA), folder / "people.pt", CUDA)
    assert isinstance(both, SkinnedScene) and isinstance(alone, SkinnedClip) and both.num_frames == 8
    return both


def moved(scene: SyntheticScene, by: tuple[float, float, float]) -> list[Body]:
    return [dataclasses.replace(body, places=body.places + torch.tensor(by)) for body in synthetic_bodies(scene)]


@pytest.mark.parametrize("camera", [0, 3])
def test_one_pass_shows_the_room_and_the_people_before_it_and_no_one_behind_the_wall(
    tmp_path: Path, scene: SyntheticScene, cameras: CameraConfig, camera: int
) -> None:
    model = joined(tmp_path, scene, synthetic_bodies(scene), opacity=-20.0)
    alone, alpha = model.room.render(cameras, camera, 0)
    np.testing.assert_allclose(model.render(cameras, camera, 5)[0].cpu(), alone.cpu(), atol=0.02)
    behind = joined(tmp_path, scene, moved(scene, (0.0, 0.0, -40.0))).render(cameras, camera, 5)[0]  # far under the floor
    solid = alpha[..., 0] > 0.999
    np.testing.assert_allclose(behind[solid].cpu(), alone[solid].cpu(), atol=0.03)
    model = joined(tmp_path, scene, moved(scene, (0.0, 0.0, 0.15)))  # off the floor, whose splats rightly cover the soles
    figure, alpha = model.people.render(cameras, camera, 5)
    people = alpha[..., 0] > 0.995
    assert people.sum() > 500
    np.testing.assert_allclose(model.render(cameras, camera, 5)[0][people].cpu(), figure[people].cpu(), atol=0.03)


def test_what_is_nearer_than_the_limit_is_not_drawn(tmp_path: Path, scene: SyntheticScene, cameras: CameraConfig) -> None:
    eye = scene.clip.world_T_cam[0, :3, 3].float()
    small = [dataclasses.replace(body, rest_vertices=0.3 * body.rest_vertices, places=eye.expand(8, 3).clone()) for body in synthetic_bodies(scene)]  # at most 26 cm from the lens
    model = joined(tmp_path, scene, small)
    empty = model.room.render(cameras, 0, 0, near_m=0.3)[0]
    assert float((model.render(cameras, 0, 5)[0] - empty).abs().mean()) > 0.05
    np.testing.assert_allclose(model.render(cameras, 0, 5, near_m=0.3)[0].cpu(), empty.cpu(), atol=0.02)
    assert float(model.people.render(cameras, 0, 5, near_m=0.3)[1].max()) < 1e-3
