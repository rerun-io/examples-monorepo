"""Training data cropped to the person gives the trainer and the prior what the full-size data gives them."""

import pytest
import torch

from open4dgs.cropped import CroppedPriors, CroppedStack, matte_tiles

H, W = 100, 90


def _view() -> tuple[torch.Tensor, torch.Tensor]:
    """Three frames of noise, and mattes of a soft-edged person that moves."""
    rng = torch.Generator().manual_seed(0)
    frames = torch.randint(0, 256, (3, H, W, 3), dtype=torch.uint8, generator=rng)
    mattes = torch.zeros(3, H, W, dtype=torch.uint8)
    for f in range(3):
        mattes[f, 30:70, 25 + 3 * f : 50 + 3 * f] = 255
        mattes[f, 29, 25 + 3 * f : 50 + 3 * f] = 90
    return frames, mattes


def test_each_frame_keeps_only_the_tiles_its_matte_touches() -> None:
    mattes = torch.zeros(3, 40, 50, dtype=torch.uint8)  # 3 x 4 tiles of 16 px, the last row and column cut
    mattes[0, 15:17, 20] = 255
    mattes[2, 39, 49] = 1
    tiles = matte_tiles(mattes)
    assert (tiles.ids.tolist(), tiles.starts) == ([1, 5, 11], (0, 2, 2, 3))
    kept = CroppedStack.crop(torch.full((3, 40, 50), 7, dtype=torch.uint8), tiles, torch.device("cpu"))
    assert kept.shape == (3, 40, 50)
    assert [int((kept.frame(f, torch.device("cpu")) == 7).sum()) for f in range(3)] == [512, 0, 8 * 2], "whole tiles, cut at the frame"


def test_a_stack_of_some_frames_keeps_nothing_of_the_others() -> None:
    frames, mattes = _view()
    tiles = matte_tiles(mattes)
    some = CroppedStack.crop(frames, tiles.only(range(1, 3)), torch.device("cpu"))
    every = CroppedStack.crop(frames, tiles, torch.device("cpu"))
    assert some.shape == every.shape and not some.frame(0, torch.device("cpu")).any()
    assert all(torch.equal(some.frame(f, torch.device("cpu")), every.frame(f, torch.device("cpu"))) for f in (1, 2))


def test_what_the_loss_sees_is_unchanged() -> None:
    frames, mattes = _view()
    tiles = matte_tiles(mattes)
    colours, soft = (CroppedStack.crop(full, tiles, torch.device("cpu"), unit) for full, unit in ((frames, False), (mattes, True)))
    assert colours.shape == frames.shape and colours.data.numel() < 0.35 * frames.numel()
    for f in range(3):
        matte = soft.frame(f, torch.device("cpu"))
        assert torch.equal(matte, (mattes[f].float() / 255.0).clamp(0.0, 1.0))
        assert torch.equal(colours.frame(f, torch.device("cpu")).float() * matte[..., None], frames[f].float() * matte[..., None])


@pytest.mark.parametrize("offset", [None, (1, 0)])
def test_the_prior_loss_on_cropped_maps_equals_the_full_one(offset: tuple[int, int] | None) -> None:
    pytest.importorskip("gsplat", reason="depth normals come from gsplat")
    from open4dgs.prior import ClipPriors, MonoPriorLoss, PriorConfig, encode_normals

    _, mattes = _view()
    v, u = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing="ij")
    depth = torch.stack([3.0 + 0.004 * u + 0.002 * v + 0.3 * (u > 40 + f).float() for f in range(3)])
    normals = encode_normals(torch.nn.functional.normalize(torch.stack([0.1 * torch.sin(u / 9), 0.1 * torch.cos(v / 7), -torch.ones_like(u)], -1), dim=-1), torch.ones(H, W, dtype=torch.bool))
    normals = normals.expand(3, H, W, 3)
    tiles, cpu = matte_tiles(mattes), torch.device("cpu")
    K = torch.tensor([[90.0, 0.0, W / 2], [0.0, 90.0, H / 2], [0.0, 0.0, 1.0]])[None]
    config = PriorConfig(start_step=0, ramp_end_step=0, log_every=1, min_valid_fraction=0.0)
    full = MonoPriorLoss(config, ClipPriors(("a",), torch.arange(3), (depth.half(),), (normals,)), ((mattes.float() / 255.0),), (0,), K)
    small = MonoPriorLoss(
        config,
        CroppedPriors((CroppedStack.crop(depth.half(), tiles, cpu),), (CroppedStack.crop(normals, tiles, cpu),)),
        (CroppedStack.crop(mattes, tiles, cpu, unit=True),),
        (0,),
        K,
    )
    rendered = (depth[1] + 0.05 * torch.sin(u / 5))[None]
    alphas = (mattes[1] > 0).float()[None]
    if offset is not None:
        rendered, alphas = (x[:, offset[0] :: 2, offset[1] :: 2] for x in (rendered, alphas))
    losses = [loss.batch(step=0, frame_idx=1, cams=[0], draws=[1], depth=rendered.contiguous(), alphas=alphas.contiguous(), offset=offset) for loss in (full, small)]
    assert losses[0] is not None and losses[1] is not None and float(losses[0]) > 0
    assert torch.equal(losses[0], losses[1])


@pytest.mark.integration
def test_cropped_frames_need_black_beside_the_mask() -> None:
    """``outside_mask="ignore"`` reads the picture beside the mask, and a cropped frame has none there."""
    if not torch.cuda.is_available():
        pytest.skip("train_clip checks the GPU's loss kernels first")
    pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")
    import numpy as np

    from open4dgs.catalog_clip import MultiViewClip
    from open4dgs.init_cloud import InitCloud
    from open4dgs.trigs_adapter import TrainConfig, train_clip

    frames, mattes = _view()
    tiles = matte_tiles(mattes)
    cropped = tuple((CroppedStack.crop(full, tiles, torch.device("cpu"), unit),) for full, unit in ((frames, False), (mattes, True)))
    clip = MultiViewClip(
        camera_names=("rig_00/cam_00",), frames=(frames,), valid=(torch.ones(H, W, dtype=torch.bool),), K=torch.eye(3)[None],
        world_T_cam=torch.eye(4)[None], fps=30.0, frame_indices=torch.arange(3), people=None,
    )  # fmt: skip
    point = np.zeros((1, 3), np.float32)
    cloud = InitCloud(
        positions=point, velocities=point, colors=point, times=point[:, :1], frames=np.zeros(1, np.int32), frame_start=0, frame_end=2,
        keyframe_step=1, fps=30.0, source_frame_start=0, dataset="", segment_id="", method="point",
    )  # fmt: skip
    with pytest.raises(ValueError, match="outside_mask"):
        train_clip(clip, (), cloud, TrainConfig(steps=1, outside_mask="ignore"), holdout_names=(), cropped=cropped)
