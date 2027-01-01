"""The clean-up: what ArtiFixer is told about the cameras, and which picture comes back where."""

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from synthetic_models import room_model
from synthetic_scene import synthetic_scene

if TYPE_CHECKING:
    from open4dgs.catalog_clip import MultiViewClip

pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")


def poses_at(*places: tuple[float, float, float]) -> torch.Tensor:
    poses = torch.eye(4).repeat(len(places), 1, 1)
    poses[:, :3, 3] = torch.tensor(places)
    return poses


def lens(focal: float) -> torch.Tensor:
    """The lens of a 32x16 picture that looks at its middle; pixel centres at integers."""
    return torch.tensor([[focal, 0.0, 15.5], [0.0, focal, 7.5], [0.0, 0.0, 1.0]])


def test_cameras_become_opengl_centimetres_relative_to_the_first_view() -> None:
    from studiorecon.clean_up import camera_conditions

    # Five views one metre apart to the right, all in front of a reference that stands 1 m further back.
    path = poses_at((5, 0, 0), (6, 0, 0), (7, 0, 0), (8, 0, 0), (9, 0, 0))
    cameras = camera_conditions(lens(16.0).repeat(5, 1, 1), path, lens(32.0)[None], poses_at((5, 0, -1)), (32, 16))
    # One latent for the first view, one for the mean of the other four: 2.5 m to the right.
    torch.testing.assert_close(cameras.cam_T_first, poses_at((0, 0, 0), (-0.025, 0, 0)))
    torch.testing.assert_close(cameras.reference_T_first, poses_at((0, 0, -0.01)))  # behind is +z in OpenGL
    torch.testing.assert_close(cameras.lenses[1], torch.diag(torch.tensor([0.5, 1.0, 1.0])))
    torch.testing.assert_close(cameras.reference_lenses[0], torch.diag(torch.tensor([1.0, 2.0, 1.0])))
    # Pixel (31, 7): 15.5 px right of the middle and 0.5 px above it. Moment = (0.025, 0, 0) x direction.
    direction = torch.tensor([15.5, -0.5, 16.0]) / np.sqrt(15.5**2 + 0.5**2 + 16.0**2)
    torch.testing.assert_close(cameras.rays[1, 7, 31, 3:], direction, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(cameras.rays[1, 7, 31, :3], torch.stack([torch.zeros(()), -0.025 * direction[2], 0.025 * direction[1]]), atol=1e-6, rtol=0.0)


def test_a_turn_to_the_right_is_a_negative_turn_about_opengls_up() -> None:
    from studiorecon.clean_up import camera_conditions

    turned = torch.eye(4)
    turned[:3, :3] = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # looks along the world's +x
    poses = torch.stack([torch.eye(4), *[turned] * 4])
    cam_T_first = camera_conditions(lens(16.0).repeat(5, 1, 1), poses, lens(16.0)[None], poses[:1], (32, 16)).cam_T_first
    # The first camera's right (+x) is the turned one's forward, -z in OpenGL.
    torch.testing.assert_close(cam_T_first[1, :3, :3] @ torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 0.0, -1.0]))


class EchoPipeline:
    """Checks what upstream demands and gives the renders back."""

    local_attn_size = 0

    def denoise_to_latents(self, **inputs: torch.Tensor) -> torch.Tensor:
        self.inputs = inputs
        _, views, _, height, width = inputs["rendered_rgb"].shape
        assert (views + 3) % 28 == 0 and height % 16 == 0 and width % 16 == 0
        assert inputs["rendered_opacity"].shape == (1, views, height, width)
        assert inputs["camera_rays"].shape == (1, (views + 3) // 4, height, width, 6)
        return inputs["rendered_rgb"]

    def decode_latents_to_video(self, latents: torch.Tensor) -> torch.Tensor:
        return latents


@pytest.mark.parametrize(("views", "padded"), [(1, 25), (25, 25), (26, 53)])
def test_the_pictures_come_back_in_order_and_references_stay_references(monkeypatch: pytest.MonkeyPatch, views: int, padded: int) -> None:
    from studiorecon import clean_up

    pipeline = EchoPipeline()
    monkeypatch.setattr(clean_up, "load_pipeline", lambda: pipeline)
    monkeypatch.setattr(clean_up, "encode_caption", lambda caption: torch.zeros(512, 4096, dtype=torch.bfloat16))
    references: MultiViewClip = synthetic_scene(size=(40, 30), frames=2).clip
    renders = torch.randint(0, 256, (views, 30, 40, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    opacity = torch.linspace(0.1, 0.9, views)[:, None, None].expand(-1, 30, 40).contiguous()
    poses = references.world_T_cam[:1].repeat(views, 1, 1)
    cleaned = clean_up.clean_pictures(renders, opacity, references.K[:1].repeat(views, 1, 1), poses, references, "a room")
    assert torch.equal(cleaned, renders)

    given = pipeline.inputs
    assert given["rendered_rgb"].shape[1] == padded
    torch.testing.assert_close(given["rendered_rgb"][0, -1, :, :30, :40], renders[-1].permute(2, 0, 1) / 255.0)
    torch.testing.assert_close(given["rendered_opacity"][0, :views, 0, 0].float(), opacity[:, 0, 0], atol=0.01, rtol=0.0)
    pictures = torch.stack([frames[0] for frames in references.frames]).permute(0, 3, 1, 2) / 255.0
    torch.testing.assert_close(given["neighbors"][0, :, :, :30, :40], pictures)
    # The path stands at the first reference camera, a quarter turn of the ring before the second: 2.6 m * sqrt(2) apart.
    torch.testing.assert_close(given["neighbor_w2cs"][0, 0], torch.eye(4), atol=1e-6, rtol=0.0)
    assert float(given["neighbor_w2cs"][0, 1, :3, 3].norm()) == pytest.approx(0.026 * np.sqrt(2), abs=1e-5)


def test_the_path_to_a_camera_is_straight_and_slow_at_both_ends() -> None:
    from studiorecon.clean_up import path_to_camera

    ends = poses_at((0, 0, 0), (4, 0, 0))
    ends[1, :3, :3] = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    lenses, poses = path_to_camera(torch.stack([lens(16.0), lens(32.0)]), ends)
    torch.testing.assert_close(poses[[0, -1]], ends)
    torch.testing.assert_close(lenses[[0, -1]], torch.stack([lens(16.0), lens(32.0)]))
    torch.testing.assert_close(poses[12, :3, 3], torch.tensor([2.0, 0.0, 0.0]))
    torch.testing.assert_close(poses[12, :3, 2], torch.tensor([0.5**0.5, 0.0, 0.5**0.5]))  # it looks half way
    steps = poses[1:, 0, 3] - poses[:-1, 0, 3]
    assert steps[0] < 0.1 * steps[12] and steps[-1] < 0.1 * steps[12]


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="gsplat and ArtiFixer run on CUDA only")
def test_artifixer_keeps_the_synthetic_room() -> None:
    from huggingface_hub import try_to_load_from_cache
    from open4dgs.trigs_adapter import TrainedClip

    from studiorecon.clean_up import ARTIFIXER, TEXT_ENCODER, WAN, clean_view
    from studiorecon.room import Plates, room_clip

    pytest.importorskip("model_training", reason="ArtiFixer comes from recipes/artifixer-src")
    files = ((ARTIFIXER, "artifixer-1.3b.pt"), (WAN, "vae/config.json"), (TEXT_ENCODER, "text_encoder/config.json"))
    for (repository, revision), file in files:
        if not isinstance(try_to_load_from_cache(repository, file, revision=revision), str):
            pytest.skip(f"{repository} is not in the Hugging Face cache")
    scene = synthetic_scene(size=(640, 352), extra=(0.3,))
    plates = Plates(rgb=tuple(torch.from_numpy(scene.empty_rgb)), seen=scene.clip.valid)
    whole = room_clip(scene.clip, plates)
    inputs = dataclasses.replace(whole, frames=whole.frames[:4], camera_names=whole.camera_names[:4], valid=whole.valid[:4], K=whole.K[:4], world_T_cam=whole.world_T_cam[:4])
    model = room_model(scene, points_per_camera=40_000)
    room = TrainedClip.from_params(dict(model.params), model.meta, torch.device("cuda"))
    picture = clean_view(room, whole.K[4], whole.world_T_cam[4], inputs, "An empty room with checkered walls.")
    error = (picture.float() - torch.from_numpy(scene.empty_rgb[4]).float()) / 255.0
    assert -10 * float(torch.log10((error**2).mean())) > 18.0
