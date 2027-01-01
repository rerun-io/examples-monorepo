"""Photos of any shape on ViewNeXt's canvases, and its views back in the photo's shape.

ViewNeXt draws on five canvases (``viewnext_rerun.studio.CANVASES``). A photo goes whole onto the one nearest to its shape, with
black bars where the shapes differ, and the same window is cut out of the generated views. So a *view* is always a picture of
what the photo's camera frames, without bars. Pixel centres are at integers.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np
from jaxtyping import Bool, Float64, UInt8
from numpy import ndarray
from open4dgs.catalog_clip import scale_intrinsics
from viewnext_rerun.studio import CANVASES, watermark_box

SAME_SHAPE: float = 0.02
"""A photo fills the canvas when the shapes differ by less than this, as 16:9 does from 1376x768; the lens takes up the stretch."""
RIM_PX: int = 8
"""Pixels of a view beside a bar that are not the room's: the generator moves and smears the edge of a bar."""


@dataclass(frozen=True, slots=True)
class Canvas:
    """Where the photos of one size lie on a canvas."""

    photo_wh: tuple[int, int]
    """Size of the photos."""
    aspect: str
    """ViewNeXt's name of the canvas, e.g. ``4:3``."""
    size_wh: tuple[int, int]
    """Size of the canvas."""
    window: tuple[int, int, int, int]
    """``x0, y0, x1, y1`` of the photo on the canvas: what a view keeps."""

    @property
    def view_wh(self) -> tuple[int, int]:
        """Size of a view."""
        x0, y0, x1, y1 = self.window
        return x1 - x0, y1 - y0

    def view_from_photo(self, K: Float64[ndarray, "3 3"]) -> Float64[ndarray, "3 3"]:
        """A photo's lens for a view."""
        return scale_intrinsics(K, self.photo_wh, self.view_wh)

    def canvas_from_view(self, K: Float64[ndarray, "*n 3 3"]) -> Float64[ndarray, "*n 3 3"]:
        """Lenses of views for the whole canvas."""
        moved: Float64[ndarray, "*n 3 3"] = K.copy()
        moved[..., :2, 2] += self.window[:2]
        return moved

    def view_from_canvas(self, K: Float64[ndarray, "*n 3 3"]) -> Float64[ndarray, "*n 3 3"]:
        """Lenses of whole canvases for the views in them."""
        moved: Float64[ndarray, "*n 3 3"] = K.copy()
        moved[..., :2, 2] -= self.window[:2]
        return moved

    def paste(self, photo: UInt8[ndarray, "h w 3"]) -> UInt8[ndarray, "canvas_h canvas_w 3"]:
        """A photo on the black canvas."""
        x0, y0, x1, y1 = self.window
        drawn: UInt8[ndarray, "canvas_h canvas_w 3"] = np.zeros((self.size_wh[1], self.size_wh[0], 3), dtype=np.uint8)
        shrinks: bool = self.view_wh[0] < self.photo_wh[0]
        drawn[y0:y1, x0:x1] = cv2.resize(photo, self.view_wh, interpolation=cv2.INTER_AREA if shrinks else cv2.INTER_CUBIC)
        return drawn

    def crop(self, pictures: UInt8[ndarray, "n canvas_h canvas_w 3"]) -> UInt8[ndarray, "n h w 3"]:
        """The views in generated pictures of the whole canvas."""
        x0, y0, x1, y1 = self.window
        return pictures[:, y0:y1, x0:x1]

    def spoiled(self) -> Bool[ndarray, "h w"]:
        """Pixels of every view that never show the room: the generator's mark, and the rim beside a bar."""
        x0, y0, x1, y1 = self.window
        pixels: Bool[ndarray, "canvas_h canvas_w"] = np.zeros((self.size_wh[1], self.size_wh[0]), dtype=bool)
        left, top, right, bottom = watermark_box(self.size_wh)
        pixels[top:bottom, left:right] = True
        if x0 > 0:
            pixels[:, : x0 + RIM_PX] = pixels[:, x1 - RIM_PX :] = True
        if y0 > 0:
            pixels[: y0 + RIM_PX] = pixels[y1 - RIM_PX :] = True
        return pixels[y0:y1, x0:x1]


def fit_canvas(photo_wh: tuple[int, int]) -> Canvas:
    """The canvas nearest in shape to photos of a size, with the photo as large as it fits, in the middle."""
    shape: float = photo_wh[0] / photo_wh[1]
    aspect: str = min(CANVASES, key=lambda name: abs(math.log(CANVASES[name][0] / CANVASES[name][1] / shape)))
    width, height = CANVASES[aspect]
    if abs(shape / (width / height) - 1.0) < SAME_SHAPE:
        return Canvas(photo_wh, aspect, (width, height), (0, 0, width, height))
    scale: float = min(width / photo_wh[0], height / photo_wh[1])
    view_w, view_h = round(photo_wh[0] * scale), round(photo_wh[1] * scale)
    x0, y0 = (width - view_w) // 2, (height - view_h) // 2
    return Canvas(photo_wh, aspect, (width, height), (x0, y0, x0 + view_w, y0 + view_h))
