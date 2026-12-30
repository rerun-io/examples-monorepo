"""The cut-out: a person over a plain colour, and the blur behind the clean edges."""

import gc

import pytest
import torch
from minimax_h3.download import models_dir

from photo_spin.apis.download import BIREFNET
from photo_spin.matte import BiRefNet, CutOut, _box_blur, composite, cut_out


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


@pytest.mark.integration
def test_after_a_cut_out_the_gpu_is_empty_again() -> None:
    snapshot = models_dir() / BIREFNET.folder
    if not snapshot.is_dir():
        pytest.skip(f"needs {snapshot} (run: pixi run -e photo-spin _photo-spin-download)")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    torch.ones(8, 8, device="cuda") @ torch.ones(8, 8, device="cuda")  # cuBLAS takes 32 MiB with the first product and keeps them
    gc.collect()  # an earlier test's model
    before: int = torch.cuda.memory_allocated()
    model: BiRefNet = BiRefNet(snapshot)
    cut: CutOut = cut_out(model, torch.full((2, 3, 96, 64), 128, dtype=torch.uint8))
    assert cut.rgb.shape == (2, 3, 96, 64) and cut.alpha.shape == (2, 96, 64)
    assert torch.cuda.memory_allocated() == before
