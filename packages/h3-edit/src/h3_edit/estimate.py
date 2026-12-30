"""How long a run will take, from its plan."""

import math

from minimax_h3.layout import CELL, CLIP_FRAMES, CLIP_TOKENS, PATCH

from h3_edit.outpaint import Plan

ROWS_PER_FRAME: float = CLIP_TOKENS / CLIP_FRAMES / PATCH**2
"""Tokens per cell of the canvas and frame."""
TEXT_ROWS: int = 1000
"""About what the prompt and its picture need."""
LINEAR_SECONDS: float = 2.6e-4
"""Seconds of a step per token, for the layers; measured on an RTX 5090."""
SQUARE_SECONDS: float = 3.4e-9
"""Seconds of a step per pair of tokens, for the attention."""
VAE_SECONDS: float = 1.6e-7
"""Seconds per pixel to encode or decode."""


def run_seconds(plan: Plan, steps: int) -> float:
    """The seconds of a run, with the models loaded."""
    cells: int = plan.canvas.width * plan.canvas.height
    count: int = plan.windows[-1].start + plan.windows[-1].frames
    seconds: float = VAE_SECONDS * count * plan.canvas.source_width * plan.canvas.source_height * CELL**2
    for window in plan.windows:
        rows: float = window.frames * cells * ROWS_PER_FRAME + TEXT_ROWS
        new: int = window.frames - window.first_new_token * CLIP_FRAMES // CLIP_TOKENS
        seconds += steps * (LINEAR_SECONDS * rows + SQUARE_SECONDS * rows**2) + 2 * VAE_SECONDS * new * cells * CELL**2 + 2
    return seconds


def spoken(seconds: float) -> str:
    """A rough time in words."""
    return f"{math.ceil(seconds / 5) * 5} s" if seconds < 90 else f"{math.ceil(seconds / 60)} min"
