"""How long a run will take, from its plan."""

import math

from minimax_h3.layout import whole_frames

from h3_edit.canvas import Canvas
from h3_edit.outpaint import Settings
from h3_edit.windows import Window, plan_windows, window_frames

ROWS_PER_FRAME: float = 5 / 17 / 4
"""Tokens per cell of the canvas and frame."""
TEXT_ROWS: int = 1000
"""About what the prompt and its picture need."""
LINEAR_SECONDS: float = 2.6e-4
"""Seconds of a step per token, for the layers; measured on an RTX 5090."""
SQUARE_SECONDS: float = 3.4e-9
"""Seconds of a step per pair of tokens, for the attention."""
VAE_SECONDS: float = 1.6e-7
"""Seconds per pixel to encode or decode."""


def run_seconds(canvas: Canvas, frames: int, settings: Settings) -> tuple[int, float]:
    """The number of windows and the seconds of a run, with the models loaded."""
    cells: int = canvas.width * canvas.height
    count: int = whole_frames(frames)
    windows: list[Window] = plan_windows(count, settings.window or window_frames(cells), settings.stride)
    seconds: float = VAE_SECONDS * count * canvas.source_width * canvas.source_height * 256
    for window in windows:
        rows: float = window.frames * cells * ROWS_PER_FRAME + TEXT_ROWS
        new: int = window.frames - window.first_new_token * 17 // 5
        seconds += len(settings.steps) * (LINEAR_SECONDS * rows + SQUARE_SECONDS * rows**2) + 2 * VAE_SECONDS * new * cells * 256 + 2
    return len(windows), seconds


def spoken(seconds: float) -> str:
    """A rough time in words."""
    return f"{math.ceil(seconds / 5) * 5} s" if seconds < 90 else f"{math.ceil(seconds / 60)} min"
