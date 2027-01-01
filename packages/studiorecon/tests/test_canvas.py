"""Photos of any shape on ViewNeXt's canvases and the views back in the photo's shape: one geometry, and no bar in a view."""

import cv2
import numpy as np
import pytest

from studiorecon.canvas import fit_canvas

K = np.array([[500.0, 0.0, 310.0], [0.0, 505.0, 250.0], [0.0, 0.0, 1.0]])


@pytest.mark.parametrize(
    ("photo_wh", "aspect", "canvas_wh", "window"),
    [
        ((1280, 720), "16:9", (1376, 768), (0, 0, 1376, 768)),
        ((640, 480), "4:3", (1024, 768), (0, 0, 1024, 768)),
        ((480, 640), "3:4", (768, 1024), (0, 0, 768, 1024)),
        ((600, 600), "1:1", (768, 768), (0, 0, 768, 768)),
        ((1080, 1920), "9:16", (768, 1376), (0, 0, 768, 1376)),
        ((1200, 800), "4:3", (1024, 768), (0, 42, 1024, 725)),  # bars above and below
        ((500, 400), "4:3", (1024, 768), (32, 0, 992, 768)),  # bars left and right
        ((2100, 900), "16:9", (1376, 768), (0, 89, 1376, 679)),
    ],
)
def test_a_photo_goes_whole_onto_the_nearest_canvas(
    photo_wh: tuple[int, int], aspect: str, canvas_wh: tuple[int, int], window: tuple[int, int, int, int]
) -> None:
    canvas = fit_canvas(photo_wh)
    assert (canvas.aspect, canvas.size_wh, canvas.window) == (aspect, canvas_wh, window)
    x0, y0, x1, y1 = window
    assert (x1 - x0) / (y1 - y0) == pytest.approx(photo_wh[0] / photo_wh[1], rel=0.01), "no visible distortion"


@pytest.mark.parametrize("photo_wh", [(1280, 720), (640, 480), (480, 640), (600, 600), (1080, 1920), (1200, 800), (500, 400), (2100, 900)])
def test_a_point_lands_on_the_same_pixel_before_and_after_the_fit(photo_wh: tuple[int, int]) -> None:
    canvas = fit_canvas(photo_wh)
    width, height = photo_wh
    points = np.array([[-0.2, -0.15, 1.0], [0.25, 0.1, 1.3], [0.05, 0.2, 0.9]])
    lens = K.copy()
    lens[:2, 2] = (width - 1) / 2 + 3.0, (height - 1) / 2 - 2.0
    for point in points:
        u, v, z = lens @ point
        pixel = np.array([u, v]) / z
        u, v, z = canvas.canvas_from_view(canvas.view_from_photo(lens)) @ point
        on_canvas = np.array([u, v]) / z
        x0, y0, x1, y1 = canvas.window
        # By hand, in units of the picture's sides, from the corner of the first pixel.
        expected = (pixel + 0.5) / photo_wh * (x1 - x0, y1 - y0) + (x0, y0) - 0.5
        np.testing.assert_allclose(on_canvas, expected, atol=1e-9)
        back = (on_canvas - (x0, y0) + 0.5) / (x1 - x0, y1 - y0) * photo_wh - 0.5
        np.testing.assert_allclose(back, pixel, atol=1e-9)

        # The picture agrees with the lens: a bright spot at the point is where the canvas' lens puts it.
        yy, xx = np.mgrid[:height, :width]
        spot = np.exp(-((xx - pixel[0]) ** 2 + (yy - pixel[1]) ** 2) / (2 * 4.0**2))
        drawn = canvas.paste(np.repeat((spot * 255).astype(np.uint8)[..., None], 3, axis=2))
        weight = np.where(drawn[..., 0] > 40, drawn[..., 0], 0).astype(np.float64)
        rows, columns = np.mgrid[: drawn.shape[0], : drawn.shape[1]]
        centroid = np.array([(columns * weight).sum(), (rows * weight).sum()]) / weight.sum()
        np.testing.assert_allclose(centroid, on_canvas, atol=0.1)
    np.testing.assert_allclose(canvas.view_from_canvas(canvas.canvas_from_view(lens)), lens, atol=1e-12)


@pytest.mark.parametrize("photo_wh", [(640, 480), (1200, 800), (500, 400), (400, 500)])
def test_a_view_comes_back_without_the_bars(photo_wh: tuple[int, int]) -> None:
    canvas = fit_canvas(photo_wh)
    photo = np.full((photo_wh[1], photo_wh[0], 3), 200, dtype=np.uint8)
    drawn = canvas.paste(photo)
    assert drawn.shape == (canvas.size_wh[1], canvas.size_wh[0], 3)
    views = canvas.crop(np.stack([drawn, drawn]))
    assert (views == 200).all(), "only the photo's own pixels"
    assert (drawn == 0).all(axis=2).sum() == drawn.shape[0] * drawn.shape[1] - views[0, ..., 0].size
    assert canvas.spoiled().shape == views.shape[1:3]


def test_the_edge_beside_a_bar_and_the_mark_are_spoiled() -> None:
    """The generator smears a bar by some pixels into the picture. A side without a bar keeps its pixels."""
    whole = fit_canvas((640, 480)).spoiled()
    assert whole[708:745, 23:249].all() and whole.sum() == 37 * 226
    wide = fit_canvas((1200, 800)).spoiled()  # window 42 to 725: the mark begins at row 666 and runs to the lower edge's rim
    assert wide[:8].all() and wide[-8:].all() and not wide[8:600].any()
    assert wide[666:683, 23:249].all() and not wide[666:675, 249:].any()
    narrow = fit_canvas((500, 400)).spoiled()
    assert narrow[:, :8].all() and narrow[:, -8:].all() and not narrow[:700, 8:-8].any()
    assert narrow[708:745, :217].all() and not narrow[708:745, 217:-8].any()


def test_the_views_shrink_back_to_the_photo() -> None:
    """A view, scaled to the photo's size as the room does it, is the photo."""
    photo = cv2.GaussianBlur(np.random.default_rng(1).integers(0, 256, (480, 720, 3), dtype=np.uint8), (0, 0), 4.0)
    canvas = fit_canvas((720, 480))
    back = cv2.resize(canvas.crop(canvas.paste(photo)[None])[0], (720, 480), interpolation=cv2.INTER_AREA)
    assert np.abs(back.astype(int) - photo.astype(int)).mean() < 1.0
