"""The size at which H3 draws an outpainted video, and where the source sits in it."""

import math
from dataclasses import dataclass

from minimax_h3.layout import CELL

MAX_PIXELS: int = 768 * 1344
"""H3's own largest picture."""
SMALL_PIXELS: int = 640 * 1024
"""A smaller result is drawn at about this size: H3 is weak on tiny pictures."""
MAX_RESULT: int = 36_000_000
"""Pixels of the largest result, a little more than 8K. Four frames of it are made on the GPU at once and need 10 GB there."""
MAX_ASPECT: int = 4
"""H3 draws shapes from 1:4 to 4:1."""


@dataclass(frozen=True, slots=True)
class Margins:
    """Pixels to add around the source, at the source's own size."""

    left: int
    """On the left."""
    top: int
    """Above."""
    right: int
    """On the right."""
    bottom: int
    """Below."""

    def __post_init__(self) -> None:
        if min(self.left, self.top, self.right, self.bottom) < 0:
            raise ValueError("A margin cannot be negative.")

    def around(self, size: tuple[int, int]) -> tuple[int, int]:
        """Width and height of the result for a source of ``size``."""
        return size[0] + self.left + self.right, size[1] + self.top + self.bottom


@dataclass(frozen=True, slots=True)
class Canvas:
    """The picture that H3 draws, in latent cells of 16 pixels.

    A token of H3 is 2x2 cells. The bands are a little wider than the margins, so that every token is either known or drawn.
    """

    width: int
    """Of the whole canvas."""
    height: int
    """Of the whole canvas."""
    left: int
    """Of the source in it."""
    top: int
    """Of the source in it."""
    source_width: int
    """Of the source."""
    source_height: int
    """Of the source."""
    scale_x: float
    """Drawn pixels per pixel of the source, across."""
    scale_y: float
    """The same, down; it differs by a few percent, because the source fills whole cells."""

    @property
    def kept(self) -> tuple[int, int, int, int]:
        """Top, bottom, left and right end of the cells that keep the source.

        Next to a band the source's outermost cell stays free. The VAE saw the source alone, so that cell says "the picture
        ends here", and H3 would draw a border.
        """
        bottom, right = self.top + self.source_height, self.left + self.source_width
        return (
            self.top + (self.top > 0),
            bottom - (bottom < self.height),
            self.left + (self.left > 0),
            right - (right < self.width),
        )


def _axis(pixels: int, before: int, after: int, scale: float) -> tuple[int, int, int]:
    """Cells of the band before the source, of the source, and of the band after it."""
    # The kept cells must be whole tokens. Each band takes one cell of the source, so bands are odd, and the source is even
    # with none or two bands and odd with one.
    odd: int = (before > 0) != (after > 0)
    source: int = max(2 + odd, 2 * round((pixels * scale / CELL - odd) / 2) + odd)
    per_pixel: float = source * CELL / pixels

    def band(margin: int) -> int:
        return 0 if margin == 0 else math.ceil(margin * per_pixel / CELL - 1e-9) // 2 * 2 + 1

    return band(before), source, band(after)


def fit_canvas(size: tuple[int, int], margins: Margins, max_pixels: int = MAX_PIXELS, small_pixels: int = SMALL_PIXELS) -> Canvas:
    """Choose the size at which H3 draws.

    Args:
        size: Width and height of the source.
        margins: What to add around it.
        max_pixels: Largest picture; the source is made smaller if it has to.
        small_pixels: A smaller picture is drawn at about this size.

    Raises:
        ValueError: If there is nothing to add, H3 cannot draw the shape, or the result is too large.
    """
    width, height = margins.around(size)
    if (width, height) == size:
        raise ValueError("Add a margin on at least one side.")
    if max(width / height, height / width) > MAX_ASPECT:
        raise ValueError(f"H3 draws shapes from 1:{MAX_ASPECT} to {MAX_ASPECT}:1; {width}x{height} is outside.")
    if width * height > MAX_RESULT:
        raise ValueError(f"The result would be {width}x{height}; at most {MAX_RESULT // 10**6} megapixels are possible.")
    scale: float = min(math.sqrt(max_pixels / (width * height)), max(1.0, math.sqrt(small_pixels / (width * height))))
    while True:  # whole cells can come out a little larger than asked for
        left, source_width, right = _axis(size[0], margins.left, margins.right, scale)
        top, source_height, bottom = _axis(size[1], margins.top, margins.bottom, scale)
        canvas: Canvas = Canvas(
            width=left + source_width + right,
            height=top + source_height + bottom,
            left=left,
            top=top,
            source_width=source_width,
            source_height=source_height,
            scale_x=source_width * CELL / size[0],
            scale_y=source_height * CELL / size[1],
        )
        if canvas.width * canvas.height * CELL**2 <= max_pixels * 1.05:
            return canvas
        if source_width <= 3 and source_height <= 3:  # the fewest cells of _axis: a smaller scale changes nothing
            raise ValueError(f"The source is too small for these margins: {size[0]}x{size[1]} in {width}x{height}.")
        scale *= 0.98


def margins_for(size: tuple[int, int], shape: tuple[int, int], place: float = 0.5) -> Margins:
    """The margins that give a video another shape without cutting anything off.

    Args:
        size: Width and height of the source.
        shape: The wanted width to height, for example (16, 9).
        place: Where the source goes along the side that grows: 0 left or top, 0.5 the middle, 1 right or bottom.
    """
    width: int = max(size[0], round(size[1] * shape[0] / shape[1]))
    height: int = max(size[1], round(size[0] * shape[1] / shape[0]))
    width, height = width + width % 2, height + height % 2  # H.264 needs even sides
    if (width, height) == (size[0] + size[0] % 2, size[1] + size[1] % 2):
        return Margins(0, 0, 0, 0)
    left, top = round((width - size[0]) * place), round((height - size[1]) * place)
    return Margins(left, top, width - size[0] - left, height - size[1] - top)
