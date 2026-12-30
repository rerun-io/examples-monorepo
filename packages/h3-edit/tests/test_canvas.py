"""Where the source sits in the picture that H3 draws."""

import pytest

from h3_edit.canvas import Canvas, Margins, fit_canvas, margins_for

NONE: Margins = Margins(0, 0, 0, 0)


@pytest.mark.parametrize(
    ("size", "margins"),
    [
        ((640, 704), Margins(320, 0, 320, 0)),
        ((1280, 384), Margins(0, 160, 0, 160)),
        ((800, 512), Margins(0, 0, 480, 0)),
        ((1920, 1080), Margins(100, 37, 5, 640)),
        ((1080, 1920), Margins(1167, 0, 1167, 0)),
        ((352, 288), Margins(0, 0, 0, 90)),
    ],
)
def test_every_canvas_obeys_h3(size: tuple[int, int], margins: Margins) -> None:
    canvas: Canvas = fit_canvas(size, margins)
    for total, start, source, before, after, pixels, scale in (
        (canvas.width, canvas.left, canvas.source_width, margins.left, margins.right, size[0], canvas.scale_x),
        (canvas.height, canvas.top, canvas.source_height, margins.top, margins.bottom, size[1], canvas.scale_y),
    ):
        end: int = total - start - source
        assert total % 2 == 0  # whole 32 px tokens
        assert source * 16 == pytest.approx(pixels * scale)
        # the bands hold the margins, and at most two cells more
        for band, margin in ((start, before), (end, after)):
            assert (band == 0) == (margin == 0)
            assert margin * scale <= band * 16 < margin * scale + 33
    top, bottom, left, right = canvas.kept
    assert not any(edge % 2 for edge in (top, bottom, left, right))  # no token is half known
    assert canvas.width * canvas.height * 256 <= 1_100_000
    assert abs(canvas.scale_x / canvas.scale_y - 1) < 0.05


def test_a_source_that_fits_keeps_its_pixels() -> None:
    canvas: Canvas = fit_canvas((640, 704), Margins(320, 0, 320, 0))
    assert (canvas.source_width, canvas.source_height, canvas.scale_x, canvas.scale_y) == (40, 44, 1.0, 1.0)
    assert canvas.left == 21 and canvas.width == 82  # 320 px are 20 cells; 21 keep the tokens whole
    assert canvas.kept == (0, 44, 22, 60)  # one cell free on both sides, where the source's edge looks like an edge


def test_a_side_without_a_margin_is_kept_to_its_edge() -> None:
    assert fit_canvas((800, 512), Margins(0, 0, 480, 0)).kept[2] == 0


def test_nothing_to_add_is_an_error() -> None:
    with pytest.raises(ValueError, match="margin"):
        fit_canvas((640, 480), NONE)


def test_a_shape_that_h3_cannot_draw_is_an_error() -> None:
    with pytest.raises(ValueError, match="1:4"):
        fit_canvas((400, 400), Margins(2000, 0, 0, 0))


@pytest.mark.parametrize(
    ("size", "shape", "place", "expected"),
    [
        ((1080, 1920), (16, 9), 0.5, Margins(1167, 0, 1166, 0)),  # portrait to landscape
        ((1920, 1080), (9, 16), 0.5, Margins(0, 1166, 0, 1168)),  # landscape to portrait; the result has even sides
        ((1280, 720), (1, 1), 0.0, Margins(0, 0, 0, 560)),  # the source at the top
        ((1280, 720), (1, 1), 1.0, Margins(0, 560, 0, 0)),
        ((1280, 720), (16, 9), 0.5, NONE),
    ],
)
def test_margins_from_a_target_shape(size: tuple[int, int], shape: tuple[int, int], place: float, expected: Margins) -> None:
    margins: Margins = margins_for(size, shape, place)
    width, height = size[0] + margins.left + margins.right, size[1] + margins.top + margins.bottom
    assert width % 2 == height % 2 == 0  # H.264 needs it
    assert width / height == pytest.approx(shape[0] / shape[1], abs=2e-3)
    for got, want in zip((margins.left, margins.top, margins.right, margins.bottom), (expected.left, expected.top, expected.right, expected.bottom), strict=True):
        assert abs(got - want) <= 1


def test_a_tiny_source_in_a_huge_picture_is_refused() -> None:
    """The source cannot get smaller than two cells, so the canvas never becomes small enough."""
    with pytest.raises(ValueError, match="small"):
        fit_canvas((64, 64), Margins(1280, 1280, 1280, 1280))


def test_a_result_that_does_not_fit_on_the_card_is_refused() -> None:
    """H3 draws it small, but it is enlarged on the GPU: 16384x16384 would need more than 36 GB."""
    with pytest.raises(ValueError, match="megapixels"):
        fit_canvas((512, 512), Margins(7936, 7936, 7936, 7936))
    assert fit_canvas((3840, 2160), Margins(1920, 1080, 1920, 1080)).width  # 8K is possible
