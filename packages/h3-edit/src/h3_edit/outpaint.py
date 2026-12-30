"""Outpainting: H3 draws a border around a video of any length, window by window.

The method is TwoAbove's ComfyUI-H3VideoOutpaint, for any margins. H3 (the FL2VA transformer) draws the whole canvas, but the
cells of the source keep their clean latents in every step, and so does the end of the window before. The source's own pixels
go over the result at the end.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import TypeAlias

import torch
from jaxtyping import Bool, Float, UInt8
from minimax_h3.denoise import Known, Noise, denoise
from minimax_h3.layout import CELL, CLIP_FRAMES, CLIP_TOKENS, FRAMES_OF_TOKEN, Condition, audio_length, video_length, whole_frames
from minimax_h3.model import H3
from minimax_h3.sampler import Schedule, Step, res_multistep
from torch import Tensor

from h3_edit.canvas import MAX_PIXELS, SMALL_PIXELS, Canvas, Margins, fit_canvas
from h3_edit.composite import composite
from h3_edit.windows import Window, plan_windows, window_frames

OnStage: TypeAlias = Callable[[str], None]
"""Called with one line at the start of every stage and step; what it raises ends the run."""
FADE: int = 16
"""Drawn pixels of the source's edge that fade into the band."""


@dataclass(frozen=True, slots=True)
class Settings:
    """How H3 draws."""

    steps: list[Step] = field(default_factory=lambda: res_multistep(Schedule.linear(20, 12.0)))
    """The sampler; the reference tool's by default."""
    window: int | None = None
    """Frames per window, 17n + 5; None: the longest that fits."""
    stride: int | None = None
    """Frames that each window adds, a multiple of 17; None: the window less 22, for as few windows as possible."""
    repeat_known: bool = False
    """Give H3 the known cells a second time, as conditions, as the reference tool does. Slower."""
    max_pixels: int = MAX_PIXELS
    """Largest picture that H3 draws."""
    small_pixels: int = SMALL_PIXELS
    """A smaller result is drawn at about this size."""


@dataclass(frozen=True, slots=True)
class Part:
    """Finished frames."""

    start: int
    """The first one's number."""
    frames: UInt8[Tensor, "n 3 h w"]
    """In the size of the result, in RAM."""


def observed_tokens(frames: int, tokens: int) -> int:
    """How many latent frames show only frames that exist; the video was filled up to 17n + 5 frames with its last one."""
    end: int = 0
    for token in range(tokens):
        end += FRAMES_OF_TOKEN[token % CLIP_TOKENS]
        if end > frames:
            return token
    return tokens


def resized(frames: UInt8[Tensor, "n 3 h w"], height: int, width: int, device: torch.device) -> UInt8[Tensor, "n 3 h2 w2"]:
    """Frames in another size, in RAM."""
    if frames.shape[2:] == (height, width):
        return frames
    parts: list[Tensor] = [
        torch.nn.functional.interpolate(part.to(device).float(), (height, width), mode="bicubic", antialias=True).clamp(0, 255).round().byte().cpu()
        for part in frames.split(CLIP_FRAMES)
    ]
    return torch.cat(parts)


def at_result_size(drawn: Float[Tensor, "n 3 ch cw"], canvas: Canvas, size: tuple[int, int], margins: Margins) -> Float[Tensor, "n 3 th tw"]:
    """H3's canvas, cut to the margins and in the source's scale."""
    height, width = size[1] + margins.top + margins.bottom, size[0] + margins.left + margins.right
    if canvas.scale_x == canvas.scale_y == 1.0:
        top, left = canvas.top * CELL - margins.top, canvas.left * CELL - margins.left
        return drawn[:, :, top : top + height, left : left + width]
    # Where the centre of every pixel of the result lies on the canvas, in grid_sample's units (-1 to 1 from edge to edge).
    xs: Tensor = canvas.left * CELL + (torch.arange(width, device=drawn.device) + 0.5 - margins.left) * canvas.scale_x
    ys: Tensor = canvas.top * CELL + (torch.arange(height, device=drawn.device) + 0.5 - margins.top) * canvas.scale_y
    grid_y, grid_x = torch.meshgrid(2 * ys / drawn.shape[2] - 1, 2 * xs / drawn.shape[3] - 1, indexing="ij")
    grid: Tensor = torch.stack([grid_x, grid_y], dim=-1)[None].expand(len(drawn), -1, -1, -1)
    return torch.nn.functional.grid_sample(drawn, grid, mode="bicubic", padding_mode="border", align_corners=False).clamp(0, 1)


def finish(
    drawn: Float[Tensor, "n 3 ch cw"], source: UInt8[Tensor, "n 3 h w"], canvas: Canvas, margins: Margins
) -> UInt8[Tensor, "n 3 th tw"]:
    """The result's frames from H3's: cut, scaled, matched to the source's colours, with the source's own pixels, in RAM."""
    size: tuple[int, int] = (source.shape[3], source.shape[2])
    parts: list[Tensor] = []
    for picture, original in zip(drawn.split(4), source.split(4), strict=True):  # a 4K result is large
        whole: Float[Tensor, "n 3 th tw"] = at_result_size(picture, canvas, size, margins)
        fades: tuple[int, int] = (max(2, round(FADE / canvas.scale_x)), max(2, round(FADE / canvas.scale_y)))
        joined: Tensor = composite(whole, original.to(drawn.device).float() / 255, margins.left, margins.top, *fades)
        parts.append((joined * 255).round().byte().cpu())
    return torch.cat(parts)


def outpaint(
    h3: H3, source: UInt8[Tensor, "n 3 h w"], margins: Margins, prompt: str, seed: int, settings: Settings, on_stage: OnStage = lambda _line: None
) -> Iterator[Part]:
    """Add ``margins`` around a video.

    Args:
        h3: With the FL2VA transformer.
        source: The frames, taken as 24 per second whatever their real rate is.
        margins: In pixels of the source; at least one is not 0.
        prompt: What the scene shows, also beyond its edges; may be empty.
        seed: Of the noise.
        settings: How H3 draws.
        on_stage: Told about the progress.

    Yields:
        The finished frames in their order, after every window.
    """
    canvas: Canvas = fit_canvas((source.shape[3], source.shape[2]), margins, settings.max_pixels, settings.small_pixels)
    count: int = len(source)
    frames: int = whole_frames(count)
    tokens: int = video_length(frames)
    on_stage("Encoding the video")
    device: torch.device = h3.vae.device
    small: UInt8[Tensor, "n 3 sh sw"] = resized(source, canvas.source_height * CELL, canvas.source_width * CELL, device)
    filled: UInt8[Tensor, "f 3 sh sw"] = torch.cat([small, small[-1:].expand(frames - count, -1, -1, -1)])
    latents: Float[Tensor, "24 t ch cw"] = torch.zeros(24, tokens, canvas.height, canvas.width)
    inside: tuple[slice, slice] = (
        slice(canvas.top, canvas.top + canvas.source_height),
        slice(canvas.left, canvas.left + canvas.source_width),
    )
    with h3.vae.on_gpu():
        latents[:, :, *inside] = h3.vae.encode(filled)
    top, bottom, left, right = canvas.kept
    keep: Bool[Tensor, "t ch cw"] = torch.zeros(tokens, canvas.height, canvas.width, dtype=torch.bool)
    observed: int = observed_tokens(count, tokens)
    keep[:observed, top:bottom, left:right] = True
    noise: Noise = Noise.draw(torch.Generator().manual_seed(seed), frames, canvas.height, canvas.width)

    windows: list[Window] = plan_windows(frames, settings.window or window_frames(canvas.width * canvas.height), settings.stride)
    for index, window in enumerate(windows):
        name: str = f"Part {index + 1} of {len(windows)}"
        span: slice = slice(window.start_token, window.start_token + window.tokens)
        on_stage(f"{name}: reading the picture")
        text = h3.read(prompt, [small[min(window.start, count - 1)].permute(1, 2, 0).contiguous().numpy()])
        # Everything before this window's new part is finished, the bands too.
        known: Bool[Tensor, "t ch cw"] = keep[span].clone()
        known[: window.first_new_token] = True
        conditions: list[Condition] = []
        if settings.repeat_known:
            shown: int = min(span.stop, observed)
            conditions.append(Condition(latents[:, span.start : shown, top:bottom, left:right], top=top, left=left))
            if window.first_new_token:
                conditions.append(Condition(latents[:, span.start : span.start + window.first_new_token]))
        sound: int = min(round(window.start / 24 * 40), noise.audio.shape[2] - audio_length(window.frames))
        start: Noise = Noise(noise.video[:, span], noise.audio[:, :, sound : sound + audio_length(window.frames)])

        def on_step(step: int, of: int, name: str = name) -> None:
            on_stage(f"{name}: drawing, step {step} of {of}")

        drawn, _ = denoise(h3.transformer, text, conditions, window.frames, start, settings.steps, Known(latents[:, span], known), on_step=on_step)
        on_stage(f"{name}: decoding")
        with h3.vae.on_gpu():
            pictures, encoded = h3.vae.round_trip(drawn.cpu(), window.first_new_token)
        new: slice = slice(span.start + window.first_new_token, span.stop)
        latents[:, new] = torch.where(keep[new][None], latents[:, new], encoded)
        first: int = window.start + window.first_new_token // CLIP_TOKENS * CLIP_FRAMES
        if index < len(windows) - 1:
            pictures = pictures[:-5]  # they fade into the next window's
        pictures = pictures[: count - first]
        ready: UInt8[Tensor, "n 3 th tw"] | None = finish(pictures, source[first : first + len(pictures)], canvas, margins) if len(pictures) else None
        del pictures, encoded, drawn  # the caller may give the GPU to another program now
        if ready is not None:
            yield Part(first, ready)
