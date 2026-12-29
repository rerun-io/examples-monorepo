"""The cut-out: a person over a plain colour, and the blur behind the clean edges."""

import pytest
import torch

from photo_spin.matte import CutOut, _box_blur, composite


def test_composite_blends_by_alpha() -> None:
    cut: CutOut = CutOut(torch.full((1, 3, 1, 2), 200, dtype=torch.uint8), torch.tensor([[[255, 51]]], dtype=torch.uint8))
    assert composite(cut, (100, 100, 100))[0, 0].tolist() == [[200, 120]]


@pytest.mark.parametrize("size", [6, 7, 90])
@pytest.mark.parametrize("shape", [(120, 97), (31, 64)])
def test_the_blur_is_the_mean_of_a_square_with_repeated_borders(size: int, shape: tuple[int, int]) -> None:
    image: torch.Tensor = torch.rand(1, 3, *shape, generator=torch.Generator().manual_seed(0))
    before, after = size // 2, (size - 1) // 2
    square: torch.Tensor = torch.nn.functional.pad(image, (before, after, before, after), mode="replicate").unfold(2, size, 1).unfold(3, size, 1)
    assert (_box_blur(image, size) - square.mean(dim=(-1, -2))).abs().max() < 1e-5
