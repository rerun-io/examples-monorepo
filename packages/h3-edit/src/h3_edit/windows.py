"""Cutting a long video into parts that H3 can draw, each of which sees the end of the one before it."""

from dataclasses import dataclass

from minimax_h3.layout import CELL, CLIP_FRAMES, CLIP_TOKENS, video_length

WINDOWS: tuple[int, ...] = (107, 90, 73, 56)
"""Lengths of a window, the longest first."""
MAX_VOLUME: int = 90_000_000
"""Pixels times frames of one window: more does not fit on a 32 GB card in reasonable time."""

OVERLAP: int = 22
"""Frames of the window before that a window sees: a whole clip of the VAE and 5 frames."""


@dataclass(frozen=True, slots=True)
class Window:
    """One run of H3 within a long video."""

    start: int
    """Its first frame, a multiple of 17: there the VAE starts a new clip."""
    frames: int
    """Its length, 17n + 5."""
    first_new_token: int
    """Its latent frames before this one are finished already."""

    @property
    def start_token(self) -> int:
        """Its first latent frame in the whole video."""
        return self.start // CLIP_FRAMES * CLIP_TOKENS

    @property
    def tokens(self) -> int:
        """Its length in latent frames."""
        return video_length(self.frames)


def window_frames(cells: int) -> int:
    """The longest window for a canvas of that many latent cells.

    Raises:
        ValueError: If even the shortest one is too much.
    """
    for frames in WINDOWS:
        if frames * cells * CELL**2 <= MAX_VOLUME:
            return frames
    raise ValueError(f"A picture of {cells * CELL**2 / 1e6:.1f} megapixels is too large for H3.")


def plan_windows(frames: int, window: int) -> list[Window]:
    """Cover ``frames`` (17n + 5) with windows.

    They overlap by :data:`OVERLAP` frames, the last two by more, because the last one ends with the video. Few windows are better: each one
    is another generation.
    """
    length: int = min(window, frames)
    starts: list[int] = sorted({*range(0, frames - length + 1, window - OVERLAP), frames - length})
    windows: list[Window] = []
    done: int = 0
    for start in starts:
        windows.append(Window(start, length, max(0, done - start // CLIP_FRAMES * CLIP_TOKENS)))
        done = windows[-1].start_token + windows[-1].tokens
    return windows
