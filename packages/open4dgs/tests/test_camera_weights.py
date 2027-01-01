"""``train_clip``'s ``camera_weights`` and ``camera_shares``: which of two cameras that disagree the model follows (real training runs)."""

import pytest
import torch

pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")

pytestmark = pytest.mark.integration

SIDE: int = 48
RED: tuple[int, int, int] = (200, 60, 60)
BLUE: tuple[int, int, int] = (60, 60, 200)


def _wall_colour(outside_mask: str, **choice: tuple[float, ...]) -> torch.Tensor:
    """The colour that a grey wall gets from two cameras at one place: the first one sees it red, the second one blue."""
    from wall_helpers import wall_clip, wall_plane

    from open4dgs.trigs_adapter import TrainConfig, train_clip

    clip = wall_clip([torch.tensor(colour, dtype=torch.uint8).expand(2, SIDE, SIDE, 3).clone() for colour in (RED, BLUE)])
    cloud = wall_plane(1.2, 60, scale=0.04, color=0.5)
    config = TrainConfig(
        steps=1000,
        cameras_per_step=2,
        sh_degree=0,
        outside_mask=outside_mask,  # pyrefly: ignore[bad-argument-type]
        lambda_alpha_mask=0.0,
        lambda_alpha_outside_mask=0.0,
    )
    model = train_clip(clip, (torch.ones(2, SIDE, SIDE),) * 2, cloud, config, holdout_names=(), **choice)  # pyrefly: ignore[bad-argument-type]
    return model.render(model.cameras, 0, 0)[0][8:-8, 8:-8].mean(dim=(0, 1)).cpu()


@pytest.mark.parametrize("outside_mask", ["black", "ignore"], ids=["one-batched-loss", "a-loss-per-camera"])
def test_the_wall_takes_the_colour_of_the_camera_that_counts_more_or_is_drawn_more(outside_mask: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU (gsplat rasterization)")
    for choice in ({"camera_weights": (5.0, 1.0)}, {"camera_shares": (0.9, 0.1)}):
        red, _, blue = _wall_colour(outside_mask, **choice).tolist()
        assert red - blue > 0.4, (choice, red, blue)  # 0.55 in the first camera's picture
        red, _, blue = _wall_colour(outside_mask, **{name: values[::-1] for name, values in choice.items()}).tolist()
        assert blue - red > 0.4, (choice, "mirrored", red, blue)


def test_one_value_per_camera_is_needed() -> None:
    if not torch.cuda.is_available():
        pytest.skip("train_clip checks the GPU's loss kernels first")
    with pytest.raises(ValueError, match="2 cameras"):
        _wall_colour("ignore", camera_weights=(1.0,))
