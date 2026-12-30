"""How the figure is placed on the canvas, how a photo is fitted, and what a full GPU says."""

import numpy as np
import pytest
from jaxtyping import Float32, UInt8
from numpy import ndarray

from photo_spin.matte import GREY
from photo_spin.spin import MARGIN, GpuBusyError, fit_photo, place_figure, require_free_gpu


def figure(height: int, width: int, box: tuple[int, int, int, int]) -> tuple[UInt8[ndarray, "h w 3"], Float32[ndarray, "h w"]]:
    """A red box ``x0, y0, x1, y1`` on white, and its alpha."""
    x0, y0, x1, y1 = box
    rgb: UInt8[ndarray, "h w 3"] = np.full((height, width, 3), 255, dtype=np.uint8)
    alpha: Float32[ndarray, "h w"] = np.zeros((height, width), dtype=np.float32)
    rgb[y0:y1, x0:x1] = (255, 0, 0)
    alpha[y0:y1, x0:x1] = 1.0
    return rgb, alpha


def extent(canvas: UInt8[ndarray, "h w 3"]) -> tuple[int, int, int, int]:
    """The box of the pixels that are not background."""
    ys, xs = np.nonzero((np.abs(canvas.astype(np.int16) - GREY) > 8).any(axis=-1))
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def test_the_old_background_is_gone_and_a_tall_figure_keeps_its_margin_and_shape() -> None:
    rgb, alpha = figure(1000, 600, (200, 100, 400, 900))
    canvas: UInt8[ndarray, "h w 3"] = place_figure(rgb, alpha, "portrait").picture
    assert canvas.shape == (1344, 768, 3)
    assert tuple(canvas[0, 0]) == GREY
    assert tuple(canvas[672, 384]) == (255, 0, 0)
    x0, y0, x1, y1 = extent(canvas)
    assert y0 == pytest.approx(MARGIN * 1344, abs=8)
    assert 1344 - y1 == pytest.approx(MARGIN * 1344, abs=8)
    assert (y1 - y0) / (x1 - x0) == pytest.approx(4.0, rel=0.04)


def test_a_far_arm_has_room_on_both_sides_when_it_turns() -> None:
    """The body stays on the turn axis, so an arm that reaches right also fits when it points left."""
    rgb, alpha = figure(1000, 2000, (900, 100, 1100, 900))
    rgb[300:330, 1100:1900] = (255, 0, 0)
    alpha[300:330, 1100:1900] = 1.0
    canvas: UInt8[ndarray, "h w 3"] = place_figure(rgb, alpha, "portrait").picture
    x0, _, x1, _ = extent(canvas)
    axis: float = canvas.shape[1] / 2
    assert x1 - axis <= (0.5 - MARGIN) * canvas.shape[1] + 2
    assert axis - x0 < x1 - axis


def test_auto_orientation_takes_the_larger_figure() -> None:
    assert place_figure(*figure(200, 100, (40, 10, 60, 190)), "auto").picture.shape == (1344, 768, 3)
    assert place_figure(*figure(100, 200, (10, 40, 190, 60)), "auto").picture.shape == (768, 1344, 3)


def test_a_photo_without_a_person_is_an_error() -> None:
    with pytest.raises(ValueError, match="No person"):
        place_figure(*figure(100, 60, (0, 0, 0, 0)), "portrait")


def test_a_whole_photo_is_shrunk_to_the_size_of_the_video_and_never_enlarged() -> None:
    assert fit_photo(np.zeros((2688, 1536, 3), dtype=np.uint8), (768, 1344)).shape == (1344, 768, 3)
    assert fit_photo(np.zeros((640, 320, 3), dtype=np.uint8), (768, 1344)).shape == (640, 320, 3)


def test_a_full_gpu_gives_one_clear_line() -> None:
    with pytest.raises(GpuBusyError, match=r"needs 19 GB and 11\.4 GB are free"):
        require_free_gpu(11.4, ["cut_out", "video"])
    require_free_gpu(30.0, ["cut_out", "video"])
    require_free_gpu(11.4, ["cut_out"])
    require_free_gpu(0.5, [])
