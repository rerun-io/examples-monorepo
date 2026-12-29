"""Putting the real pixels back: numbers from the reference tool's own test, and what it does not cover."""

import pytest
import torch

from h3_edit.composite import composite


def test_the_references_numbers() -> None:
    """A grey source; the band above is too bright, the one below too red. The bands meet it, the far ends keep their tone."""
    drawn: torch.Tensor = torch.full((1, 3, 128, 64), 0.5)
    drawn[:, :, :48] += 0.1  # the band and the free border of the source, which H3 draws too
    drawn[:, 0, 80:] -= 0.2
    out: torch.Tensor = composite(drawn, torch.full((1, 3, 64, 64), 0.5), left=0, top=32, fade_x=16, fade_y=16)
    assert torch.equal(out[:, :, 48:80], torch.full((1, 3, 32, 64), 0.5))
    assert (out[:, :, 32:96] - 0.5).abs().max() < 1e-6
    assert out[0, 0, 30, 0].item() == pytest.approx(0.50313, abs=1e-4)
    assert out[0, 0, 97, 0].item() == pytest.approx(0.49375, abs=1e-4)
    assert out[0, 0, 0, 0].item() == pytest.approx(0.59688, abs=1e-4)
    assert out[0, 0, 127, 0].item() == pytest.approx(0.30625, abs=1e-4)


def test_bands_on_all_sides_have_no_steps() -> None:
    """Four different tone errors; the correction is smooth, also in the corners."""
    height, width = 160, 200
    source: torch.Tensor = torch.full((2, 3, 80, 120), 0.5)
    drawn: torch.Tensor = torch.full((2, 3, height, width), 0.5)
    ys, xs = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    drawn += 0.1 * ((ys - 80) / 80 + (xs - 100) / 100)[None, None]  # a slope over the whole picture
    out: torch.Tensor = composite(drawn, source, left=50, top=30, fade_x=16, fade_y=16)
    steps: float = max(out.diff(dim=2).abs().max().item(), out.diff(dim=3).abs().max().item())
    assert steps < 0.02
    assert torch.equal(out[:, :, 46:94, 66:154], source[:, :, 16:64, 16:104])


def test_a_side_without_a_band_is_the_source_to_its_edge() -> None:
    source: torch.Tensor = torch.rand(1, 3, 32, 40, generator=torch.Generator().manual_seed(0))
    out: torch.Tensor = composite(torch.zeros(1, 3, 32, 60), source, left=0, top=0, fade_x=16, fade_y=16)
    assert torch.equal(out[:, :, :, :24], source[:, :, :, :24])


def test_a_detail_at_the_seam_does_not_print_a_stripe() -> None:
    drawn: torch.Tensor = torch.full((1, 3, 64, 200), 0.5)
    drawn[:, :, 28:48, 10:14] = 1.0  # H3 draws something in the band and in the free border that the source does not have
    out: torch.Tensor = composite(drawn, torch.full((1, 3, 32, 200), 0.5), left=0, top=32, fade_x=16, fade_y=16)
    assert out[0, 0, 5].diff().abs().max() < 1e-3


def test_an_object_that_ends_at_the_seam_does_not_tint_the_band() -> None:
    """The bus of the first clip: white up to the seam, grey road after it. H3 drew it right, so nothing may change."""
    truth: torch.Tensor = torch.full((1, 3, 64, 96), 0.35)
    truth[:, :, 10:40, :64] = 0.95
    out: torch.Tensor = composite(truth.clone(), truth[:, :, :, :64], left=0, top=0, fade_x=16, fade_y=16)
    assert torch.allclose(out, truth, atol=1e-6)


def test_the_tone_may_change_along_the_seam() -> None:
    """Too bright at the top, too dark at the bottom: each part of the band gets its own correction."""
    slope: torch.Tensor = torch.linspace(0.05, -0.05, 200)[:, None]
    out: torch.Tensor = composite(torch.full((1, 3, 200, 120), 0.5) + slope, torch.full((1, 3, 200, 60), 0.5), left=0, top=0, fade_x=16, fade_y=16)
    assert (out[0, 0, 20:180, 61] - 0.5).abs().max() < 0.012
