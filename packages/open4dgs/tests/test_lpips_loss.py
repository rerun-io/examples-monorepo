"""``TrainConfig.lambda_lpips``: the perceptual term reaches the loss on both paths of the trainer (real training runs)."""

import pytest
import torch

pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")

pytestmark = pytest.mark.integration

SIDE: int = 96
WEIGHT: float = 0.1
"""StudioRecon's and studiorecon's. Ten times as much outweighs L1 and slows the first hundreds of steps on this wall."""


@pytest.mark.parametrize("outside_mask", ["black", "ignore"], ids=["one-batched-loss", "a-loss-per-camera"])
def test_the_term_adds_the_perceptual_distance_to_the_loss_and_lowers_it(outside_mask: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU (gsplat rasterization)")
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    from wall_helpers import wall_clip, wall_plane

    from open4dgs.trigs_adapter import TrainConfig, train_clip

    stripes = torch.where(torch.arange(SIDE) // 6 % 2 == 0, 220, 40).to(torch.uint8)[None, None, :, None].expand(2, SIDE, SIDE, 3).clone()
    clip, masks = wall_clip([stripes] * 2), (torch.ones(2, SIDE, SIDE),) * 2
    network = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).cuda()
    target = stripes[:1].permute(0, 3, 1, 2).cuda() / 255.0
    first: list[float] = []
    last: list[float] = []
    for weight in (0.0, WEIGHT):
        config = TrainConfig(
            steps=150,
            cameras_per_step=2,
            sh_degree=0,
            pixel_stride=1,
            outside_mask=outside_mask,  # pyrefly: ignore[bad-argument-type]
            lambda_alpha_mask=0.0,
            lambda_alpha_outside_mask=0.0,
            lambda_lpips=weight,
            log_every=1,
        )
        model = train_clip(clip, masks, wall_plane(1.2, 60, scale=0.04), config, holdout_names=())
        first.append(model.scalars["loss/rgb"][0][1])
        last.append(float(network(model.render(model.cameras, 0, 0)[0].permute(2, 0, 1)[None].clamp(0.0, 1.0), target)))
    grey = torch.full_like(target, 0.5)
    assert first[1] - first[0] == pytest.approx(WEIGHT * float(network(grey, target)), abs=0.01)
    assert last[1] < last[0], last
