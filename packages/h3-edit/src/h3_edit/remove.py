"""Removing a person: H3 draws the background where a mask is, window by window.

The method is akatz-ai's person remover: the Ref2VA transformer with a LoRA that turns "the person in green" into "the scene
without the person". Its ComfyUI workflow draws every pixel again; here only the masked ones change, and the next window goes
on from the pasted frames, so nothing outside the mask can drift.
"""

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float, UInt8
from minimax_h3.denoise import Noise, denoise
from minimax_h3.layout import CLIP_FRAMES, Condition
from minimax_h3.model import H3
from minimax_h3.sampler import Schedule, Step, er_sde
from torch import Tensor

from h3_edit.canvas import MAX_PIXELS
from h3_edit.outpaint import Part, resized

PROMPT: str = "Remove the green-masked person and reconstruct the background. Preserve the rest of the video, including its camera motion and frame timing."
"""The only prompt that the LoRA was trained with."""
WINDOW: int = 22
"""Frames per window; the reference tool found longer ones worse."""
GROW: int = 5
"""Drawn pixels by which the mask grows on every side, as in the LoRA's training."""
TOKEN: int = 32
"""Pixels of one H3 token; the drawn picture has whole ones."""
MAX_TONE: float = 0.1
"""A larger difference between a drawn and a real pixel is another content (a shadow), not another tone."""


def steps_of(count: int = 12) -> list[Step]:
    """The sampler of the reference tool."""
    return er_sde(Schedule.comfy_simple(count, 12.0))


def removal_starts(frames: int, window: int = WINDOW) -> list[int]:
    """The first frame of every window; each one goes on from the last frame of the one before, the last one ends with the video."""
    starts: list[int] = [0]
    while starts[-1] + window < frames:
        starts.append(max(window - 1, min(starts[-1] + window - 1, frames - window)))
    return starts


@dataclass(frozen=True, slots=True)
class WorkSize:
    """The size at which H3 draws."""

    width: int
    """A multiple of 32."""
    height: int
    """A multiple of 32."""
    inner_width: int
    """Of the video in it, at the left; the rest mirrors its border."""
    inner_height: int
    """Of the video in it, at the top."""


def work_size(size: tuple[int, int], max_pixels: int = MAX_PIXELS) -> WorkSize:
    """The video's own size where it fits, else a smaller one; filled up to whole tokens.

    Raises:
        ValueError: If one side is less than a token.
    """
    scale: float = min(1.0, math.sqrt(max_pixels / (size[0] * size[1])))
    width, height = round(size[0] * scale), round(size[1] * scale)
    if min(width, height) < TOKEN:
        raise ValueError(f"The video is too narrow for H3: {size[0]}x{size[1]}; it would be drawn at {width}x{height}, and a side needs {TOKEN} pixels.")
    return WorkSize(-(-width // TOKEN) * TOKEN, -(-height // TOKEN) * TOKEN, width, height)


def grown(mask: Bool[Tensor, "n h w"], pixels: int) -> Bool[Tensor, "n h w"]:
    """A mask that is larger by a square."""
    size: int = 2 * pixels + 1
    parts: list[Tensor] = []
    for part in mask.split(CLIP_FRAMES):  # rows, then columns: the same square for much less work
        rows: Tensor = torch.nn.functional.max_pool2d(part[:, None].float(), (1, size), 1, (0, pixels))
        parts.append(torch.nn.functional.max_pool2d(rows, (size, 1), 1, (pixels, 0))[:, 0] > 0)
    return torch.cat(parts)


def green_frames(frames: UInt8[Tensor, "n 3 h w"], hole: Bool[Tensor, "n h w"]) -> UInt8[Tensor, "n 3 h w"]:
    """The frames with pure green in the hole."""
    green: UInt8[Tensor, "3 1 1"] = torch.tensor([0, 255, 0], dtype=torch.uint8)[:, None, None]
    return torch.where(hole[:, None], green, frames)


def fill_holes(values: Float[Tensor, "n c h w"], valid: Float[Tensor, "n 1 h w"]) -> Float[Tensor, "n c h w"]:
    """Continue smooth values into the places where ``valid`` is 0: averages of ever larger squares, refined on the way back."""
    if min(values.shape[2:]) == 1 or bool((valid > 0).all()):
        return values
    height, width = values.shape[2:]
    pad: tuple[int, int, int, int] = (0, width % 2, 0, height % 2)
    weight: Float[Tensor, "n 1 h2 w2"] = torch.nn.functional.avg_pool2d(torch.nn.functional.pad(valid, pad), 2)
    total: Float[Tensor, "n c h2 w2"] = torch.nn.functional.avg_pool2d(torch.nn.functional.pad(values * valid, pad), 2)
    coarse: Float[Tensor, "n c h2 w2"] = fill_holes(torch.where(weight > 0, total / weight.clamp_min(1e-6), 0.0), (weight > 0).float())
    wide: Tensor = torch.nn.functional.interpolate(coarse, scale_factor=2, mode="bilinear", align_corners=False)[:, :, :height, :width]
    return torch.where(valid > 0, values, wide)


def pasted(
    drawn: Float[Tensor, "n 3 h w"], source: UInt8[Tensor, "n 3 h w"], hole: Bool[Tensor, "n h w"]
) -> UInt8[Tensor, "n 3 h w"]:
    """The source with H3's picture in the hole, in the tone that the source has around it."""
    real: Float[Tensor, "n 3 h w"] = source.float() / 255
    error: Float[Tensor, "n 3 h w"] = real - drawn
    valid: Float[Tensor, "n 1 h w"] = (~hole[:, None] & (error.abs().amax(dim=1, keepdim=True) < MAX_TONE)).float()
    toned: Float[Tensor, "n 3 h w"] = (drawn + fill_holes(error, valid)).clamp(0, 1)
    return torch.where(hole[:, None], (toned * 255).round().byte(), source)


def remove_person(
    h3: H3,
    source: UInt8[Tensor, "n 3 h w"],
    mask: Bool[Tensor, "n h w"],
    seed: int,
    keep: Bool[Tensor, "n h w"] | None = None,
    first: UInt8[Tensor, "3 h w"] | None = None,
    steps: list[Step] | None = None,
    window: int = WINDOW,
    on_stage: Callable[[str], None] = lambda _line: None,
) -> Iterator[Part]:
    """Draw the scene without the masked person.

    Args:
        h3: With the Ref2VA transformer and the remover LoRA.
        source: The frames, taken as 24 per second.
        mask: Where the person is, in the source's size.
        seed: Of the noise; every window adds one.
        keep: Other people, whose pixels stay.
        first: The first frame without the person, if there is one; it helps H3 to know the background.
        steps: The sampler; the reference tool's by default.
        window: Frames per window, 17n + 5.
        on_stage: Told about the progress.

    Yields:
        The finished frames in their order, after every window.

    Raises:
        ValueError: If the mask does not fit the video.
    """
    count, _, height, width = source.shape
    if mask.shape != (count, height, width):
        raise ValueError(f"The mask has {tuple(mask.shape)} (frames, height, width), the video {(count, height, width)}.")
    size: WorkSize = work_size((width, height))
    scale: float = size.inner_width / width
    device: torch.device = h3.vae.device
    full_hole: Bool[Tensor, "n h w"] = grown(mask, math.ceil(GROW / scale))
    if keep is not None:
        full_hole &= ~keep
    pad: tuple[int, int, int, int] = (0, size.width - size.inner_width, 0, size.height - size.inner_height)

    def at_work(frames: Tensor) -> Tensor:
        return torch.nn.functional.pad(resized(frames, size.inner_height, size.inner_width, device).float(), pad, mode="reflect").byte()

    small: UInt8[Tensor, "n 3 wh ww"] = at_work(source)
    # The drawn hole covers every pixel of the real one.
    inner: Float[Tensor, "n 1 ih iw"] = torch.nn.functional.adaptive_max_pool2d(full_hole[:, None].float(), (size.inner_height, size.inner_width))
    hole: Bool[Tensor, "n wh ww"] = torch.nn.functional.pad(inner, pad, mode="reflect")[:, 0] > 0
    done: UInt8[Tensor, "n 3 wh ww"] = small.clone()  # finished frames; the source where nothing was to do
    ready: int = 0
    starts: list[int] = removal_starts(count, window)
    for index, start in enumerate(starts):
        name: str = f"Part {index + 1} of {len(starts)}"
        end: int = min(start + window, count)
        if not full_hole[ready:end].any():
            yield Part(ready, source[ready:end])
            ready = end
            continue
        chosen: Tensor = torch.arange(start, start + window).clamp_max(count - 1)
        green: UInt8[Tensor, "w 3 wh ww"] = green_frames(small[chosen], hole[chosen])
        picture: list[Tensor] = [done[start]] if start else [at_work(first[None])[0]] if first is not None else []
        on_stage(f"{name}: reading the picture")
        text = h3.read(PROMPT, [frame.permute(1, 2, 0).contiguous().numpy() for frame in picture], green.permute(0, 2, 3, 1).contiguous().numpy())
        with h3.vae.on_gpu():
            conditions: list[Condition] = [Condition(h3.vae.encode(green))]
            if start:
                history: Condition = Condition(h3.vae.encode(done[start - CLIP_FRAMES : start], drop_tail=False), frame=-float(CLIP_FRAMES))
                conditions = [history, Condition(h3.vae.encode(done[start : start + 1])), *conditions]
        noise: Noise = Noise.draw(torch.Generator().manual_seed(seed + index), window, size.height // 16, size.width // 16)

        def on_step(step: int, of: int, name: str = name) -> None:
            on_stage(f"{name}: drawing, step {step} of {of}")

        latents, _ = denoise(h3.transformer, text, conditions, window, noise, steps or steps_of(), seed=seed + index, on_step=on_step)
        on_stage(f"{name}: decoding")
        with h3.vae.on_gpu():
            drawn: Float[Tensor, "w 3 wh ww"] = torch.cat(list(h3.vae.decode(latents.cpu())))[ready - start : end - start].cpu()
        new: slice = slice(ready, end)
        done[new] = pasted(drawn, small[new], hole[new])
        inside: Tensor = done[new][:, :, : size.inner_height, : size.inner_width]
        whole: Tensor = resized(inside, height, width, device)
        yield Part(ready, torch.where(full_hole[new][:, None], whole, source[new]))
        ready = end
