"""``TrainConfig.outside_mask``: what the pixels outside the mask teach the model (a real training run on the GPU)."""

import pytest
import torch

pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")

pytestmark = pytest.mark.integration

SIDE: int = 64
SSIM_REACH: int = 10
"""Two pixels of one 11-pixel window are at most this far apart."""
WALL: tuple[int, int, int] = (200, 120, 60)


def _train(outside_mask: str, outside_colour: int) -> tuple[torch.Tensor, list[tuple[int, float]]]:
    """A wall of one colour 2 m in front of a camera; the mask is the left half. The right half shows ``outside_colour``, but
    for the ``SSIM_REACH`` pixels beside the mask: an SSIM window that touches the mask still reads those.
    Returns the trained picture and the colour loss of every step."""
    import numpy as np

    from open4dgs.catalog_clip import MultiViewClip
    from open4dgs.init_cloud import InitCloud
    from open4dgs.trigs_adapter import TrainConfig, train_clip

    image = torch.tensor(WALL, dtype=torch.uint8).expand(2, SIDE, SIDE, 3).clone()
    image[:, :, SIDE // 2 + SSIM_REACH :] = outside_colour
    mask = torch.zeros(2, SIDE, SIDE)
    mask[:, :, : SIDE // 2] = 1.0
    clip = MultiViewClip(
        camera_names=("rig_00/cam_00",),
        frames=(image,),
        valid=(torch.ones(SIDE, SIDE, dtype=torch.bool),),
        K=torch.tensor([[[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]]]),
        world_T_cam=torch.eye(4)[None],
        fps=30.0,
        frame_indices=torch.arange(2),
        people=None,
    )
    x, y = np.meshgrid(np.linspace(-1.0, 1.0, 80, dtype=np.float32), np.linspace(-1.0, 1.0, 80, dtype=np.float32))
    n: int = x.size
    cloud = InitCloud(
        positions=np.stack([x.ravel(), y.ravel(), np.full(n, 2.0, np.float32)], axis=-1),
        velocities=np.zeros((n, 3), np.float32),
        colors=np.full((n, 3), 0.7, np.float32),
        times=np.zeros((n, 1), np.float32),
        frames=np.zeros(n, np.int32),
        frame_start=0,
        frame_end=1,
        keyframe_step=1,
        fps=30.0,
        source_frame_start=0,
        dataset="",
        segment_id="",
        method="wall",
        scales=np.full((n, 1), 0.03, np.float32),
        is_static=np.ones(n, bool),
        dynamic_allowed=np.zeros(n, bool),
    )
    config = TrainConfig(
        steps=600,
        cameras_per_step=1,
        sh_degree=0,
        outside_mask=outside_mask,  # pyrefly: ignore[bad-argument-type]
        lambda_alpha_mask=0.0,
        lambda_alpha_outside_mask=0.0,
        log_every=1,
        pixel_stride=1,
    )
    model = train_clip(clip, (mask,), cloud, config, holdout_names=())
    return model.render(model.cameras, 0, 0)[0].cpu(), model.scalars["loss/rgb"]


def test_ignored_pixels_change_neither_the_loss_nor_the_model() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU (gsplat rasterization)")
    white, white_loss = _train("ignore", 255)
    black, black_loss = _train("ignore", 0)
    # Later steps drift apart by a few 1e-4 from run to run (the rasterizer sums its gradients in no fixed order), and more
    # beside the mask, where nothing holds the colour.
    assert white_loss[0] == pytest.approx(black_loss[0], rel=1e-6)
    assert [value for _, value in white_loss] == pytest.approx([value for _, value in black_loss], abs=2e-3)
    torch.testing.assert_close(white[:, : SIDE // 2], black[:, : SIDE // 2], atol=0.05, rtol=0.0)
    wall = torch.tensor(WALL) / 255.0
    torch.testing.assert_close(white[8:-8, 8:24], wall.expand(48, 16, 3), atol=0.05, rtol=0.0)
    # Nothing pulls the splats of the other half down; the default does: it wants black there.
    matted, _ = _train("black", 255)
    assert white[8:-8, 40:56].mean() > 0.15 > 0.1 > matted[8:-8, 40:56].mean()
