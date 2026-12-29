"""One request as H3 sees it: a single row of text, condition, sound and video tokens, each with a place in time and space.

H3 has no special input for a reference video, a keyframe or a known region. All of them are extra rows in front of the
target, and only their positions say what they are. So one list of :class:`Condition` serves every tool: pixel frame ``p`` of
the target sits at ``origin + 5/3 * p``, and a condition for that moment and place gets the same coordinates.
"""

from dataclasses import dataclass

import torch
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    _fill_audio_positions,
    _frame_position_grid,
    _temporal_position_grid,
    patchify_video_latents,
)
from jaxtyping import Float, Float64, Int64
from torch import Tensor

CELL: int = 16
"""Pixels per latent cell, on both sides."""
PATCH: int = 2
"""Cells per transformer token, on both sides: a token is 32x32 pixels."""
CLIP_FRAMES: int = 17
"""The VAE encodes videos in clips of 17 frames, each alone; windows start at multiples of it."""
CLIP_TOKENS: int = 5
"""Latent frames of one clip; they cover 1, 4, 4, 4 and 4 frames."""
FRAMES_OF_TOKEN: tuple[int, ...] = (1, 4, 4, 4, 4)
FPS: int = 24
"""H3's only frame rate."""
CLOCK_PER_FRAME: float = 5 / 3
"""Units of the rotary clock per video frame; one sound latent is one unit."""
VIDEO_TAG: int = 0
TEXT_TAG: int = 1
AUDIO_TAG: int = 2


def whole_frames(frames: int) -> int:
    """The smallest frame count that H3 can draw (17n + 5, from 22 on) and that holds ``frames``."""
    return max(1, -(-(frames - 5) // CLIP_FRAMES)) * CLIP_FRAMES + 5


def video_length(frames: int) -> int:
    """Latent frames of ``17n + 5`` video frames."""
    if frames < CLIP_FRAMES + 5 or (frames - 5) % CLIP_FRAMES:
        raise ValueError(f"H3 draws 17n + 5 frames, 22 or more, not {frames}.")
    return (frames - 5) // CLIP_FRAMES * CLIP_TOKENS + 2


def audio_length(frames: int) -> int:
    """Sound latents per channel for a video of ``frames`` frames."""
    return round(frames / FPS * 40)


@dataclass(frozen=True, slots=True)
class Condition:
    """Clean latents that H3 sees but does not draw.

    Video must start where a clip of the VAE starts (or be one picture): its latent frames are timed as 1, 4, 4, 4, 4 frames.
    """

    latents: Float[Tensor, "24 t h w"] | Float[Tensor, "32 2 t"]
    """Video of a rectangle of the canvas, or stereo sound; normalised."""
    frame: float = 0.0
    """Video frame of the target at which it starts; negative: before the target."""
    top: int = 0
    """Row of the canvas, in latent cells, of its upper edge; even. Video only."""
    left: int = 0
    """Column of the canvas, in latent cells, of its left edge; even. Video only."""
    own_grid: bool = False
    """A picture or video that is no part of the canvas but a reference of its own size, as :func:`references` makes them."""

    @property
    def is_video(self) -> bool:
        """Video, not sound."""
        return self.latents.ndim == 4


@dataclass(frozen=True, slots=True)
class Layout:
    """The arguments of the transformer that do not change from step to step, on the CPU."""

    positions: Float64[Tensor, "rows 3"]
    """Time, height and width of every row."""
    tags: Int64[Tensor, "rows"]
    """Its kind: video, text or sound. The rows of pictures inside the text are video."""
    video_rows: Int64[Tensor, "v"]
    """Where the video tokens go, the conditions first."""
    audio_rows: Int64[Tensor, "a"]
    """Where the sound tokens go, the conditions first."""
    text_rows: Int64[Tensor, "n"]
    """Where the text tokens go."""
    condition_video_rows: int
    """How many of ``video_rows`` are conditions."""
    condition_audio_rows: int
    """How many of ``audio_rows`` are conditions."""


def pack(text_tags: Int64[Tensor, "n"], conditions: list[Condition], frames: int, height: int, width: int) -> Layout:
    """Place ``[text | conditions | sound | video]``.

    Args:
        text_tags: The kind of every text row, from the prompt encoder.
        conditions: In the order in which their rows go in.
        frames: Video frames of the target, 17n + 5.
        height: Of the canvas, in latent cells; even.
        width: Of the canvas, in latent cells; even.

    Raises:
        ValueError: If a video condition does not sit on whole patches inside the canvas.
    """
    grid, columns = _frame_position_grid(height, width, PATCH, PATCH)
    places: Float64[Tensor, "ph pw 2"] = grid.reshape(height // PATCH, width // PATCH, 2)
    # Conditions before the target push it back: the first of them follows the text at once.
    origin: float = len(text_tags) - CLOCK_PER_FRAME * min([0.0, *(condition.frame for condition in conditions)])
    text: Float64[Tensor, "n 3"] = torch.zeros(len(text_tags), 3, dtype=torch.float64)
    text[:, 0] = torch.arange(len(text_tags))
    blocks: list[tuple[Float64[Tensor, "m 3"], int]] = []

    def add_video(tokens: int, start: float, place: Float64[Tensor, "h w 2"]) -> None:
        block: Float64[Tensor, "t h w 3"] = torch.empty(tokens, *place.shape[:2], 3, dtype=torch.float64)
        block[..., 0] = _temporal_position_grid(tokens, start)[:, None, None]
        block[..., 1:] = place
        blocks.append((block.reshape(-1, 3), VIDEO_TAG))

    def add_sound(tokens: int, start: float) -> None:
        block: Float64[Tensor, "m 3"] = torch.zeros(2 * tokens, 3, dtype=torch.float64)
        _fill_audio_positions(block, slice(0, 2 * tokens), tokens, start, columns, 2)
        blocks.append((block, AUDIO_TAG))

    for condition in conditions:
        start: float = origin + CLOCK_PER_FRAME * condition.frame
        if not condition.is_video:
            add_sound(condition.latents.shape[-1], start)
            continue
        cells: tuple[int, ...] = (condition.top, condition.left, *condition.latents.shape[2:])
        if any(cell % PATCH for cell in cells):
            raise ValueError(f"A condition must cover whole 2x2 patches of the canvas, not (top, left, height, width) = {cells}.")
        top, left, rows, cols = (cell // PATCH for cell in cells)
        if condition.own_grid:
            own, _ = _frame_position_grid(condition.latents.shape[2], condition.latents.shape[3], PATCH, PATCH)
            add_video(condition.latents.shape[1], start, own.reshape(rows, cols, 2))
            continue
        if top + rows > places.shape[0] or left + cols > places.shape[1]:
            raise ValueError(f"A condition at (top, left, height, width) = {cells} is outside the canvas of {height}x{width} cells.")
        add_video(condition.latents.shape[1], start, places[top : top + rows, left : left + cols])
    add_sound(audio_length(frames), origin)
    add_video(video_length(frames), origin, places)

    tags: Int64[Tensor, "rows"] = torch.cat([text_tags, *(torch.full((len(block),), tag) for block, tag in blocks)])
    kinds: Int64[Tensor, "media"] = torch.cat([torch.full((len(block),), tag) for block, tag in blocks])
    media: Int64[Tensor, "media"] = torch.arange(len(text_tags), len(tags))
    video_rows, audio_rows = media[kinds == VIDEO_TAG], media[kinds == AUDIO_TAG]
    return Layout(
        positions=torch.cat([text, *(block for block, _ in blocks)]),
        tags=tags,
        video_rows=video_rows,
        audio_rows=audio_rows,
        text_rows=torch.arange(len(text_tags)),
        condition_video_rows=len(video_rows) - len(blocks[-1][0]),
        condition_audio_rows=len(audio_rows) - len(blocks[-2][0]),
    )


def references(latents: list[Float[Tensor, "24 1 h w"] | Float[Tensor, "32 2 t"]]) -> list[Condition]:
    """Pictures of any size and sounds, one after the other before the target: what Ref2VA calls ``<Picture 1>`` and ``<Audio 1>``.

    A picture takes one unit of the clock, a sound as many as it has latents.
    """
    spans: list[int] = [1 if part.ndim == 4 else part.shape[-1] for part in latents]
    return [Condition(part, frame=-sum(spans[index:]) / CLOCK_PER_FRAME, own_grid=part.ndim == 4) for index, part in enumerate(latents)]


def video_tokens(latents: Float[Tensor, "24 t h w"]) -> Float[Tensor, "rows 96"]:
    """Video latents as transformer rows."""
    return patchify_video_latents(latents[None], (1, PATCH, PATCH))


def video_latents(tokens: Float[Tensor, "rows 96"], height: int, width: int) -> Float[Tensor, "24 t h w"]:
    """The inverse of :func:`video_tokens`."""
    grid: Float[Tensor, "t ph pw c y x"] = tokens.reshape(-1, height // PATCH, width // PATCH, tokens.shape[1] // PATCH**2, PATCH, PATCH)
    return grid.permute(3, 0, 1, 4, 2, 5).reshape(grid.shape[3], grid.shape[0], height, width)


def audio_tokens(latents: Float[Tensor, "32 2 t"]) -> Float[Tensor, "rows 32"]:
    """Sound latents as transformer rows: the left channel, then the right one."""
    return latents.permute(1, 2, 0).reshape(-1, latents.shape[0])


def audio_latents(tokens: Float[Tensor, "rows 32"]) -> Float[Tensor, "32 2 t"]:
    """The inverse of :func:`audio_tokens`."""
    return tokens.reshape(2, -1, tokens.shape[1]).permute(2, 0, 1)
