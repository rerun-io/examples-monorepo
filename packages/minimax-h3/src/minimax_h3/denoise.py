"""The denoising loop: one for every tool, whatever it shows H3 and whichever sampler it uses."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TypeAlias

import torch
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from jaxtyping import Bool, Float, Int64
from torch import Tensor

from minimax_h3.layout import PATCH, Condition, Layout, audio_latents, audio_length, audio_tokens, pack, video_latents, video_length, video_tokens
from minimax_h3.sampler import Step, advance

VISUAL_TIME: float = 0.999
"""The time at which H3 holds everything visual that it is given: almost clean, as it was trained."""
SOUND_TIME: float = 1.0
"""The same for sound: clean."""

OnStep: TypeAlias = Callable[[int, int], None]
"""Called with the step (from 1) and their number before every step; what it raises ends the run."""


@dataclass(frozen=True, slots=True)
class Prompt:
    """What the prompt encoder made of the text and its pictures."""

    embeds: Float[Tensor, "1 n width"]
    """Hidden states."""
    tags: Int64[Tensor, "n"]
    """The kind of every row: text, or video for a picture's rows."""


@dataclass(frozen=True, slots=True)
class Known:
    """Cells of the target that are not drawn."""

    latents: Float[Tensor, "24 t h w"]
    """Clean values; only those under ``keep`` are read."""
    keep: Bool[Tensor, "t h w"]
    """Which cells keep their value."""


@dataclass(frozen=True, slots=True)
class Noise:
    """The noise that a run starts from."""

    video: Float[Tensor, "24 t h w"]
    """For the video."""
    audio: Float[Tensor, "32 2 a"]
    """For the sound."""
    conditions: list[Tensor] = field(default_factory=list)
    """For the video conditions, in their order; empty: drawn in the run. At 0.1 % its values hardly matter; only a comparison
    with other code, bit for bit, needs to set them."""

    @classmethod
    def draw(cls, generator: torch.Generator, frames: int, height: int, width: int) -> "Noise":
        """Standard normal noise for a target of ``frames`` frames and ``height`` x ``width`` cells, on the CPU."""
        video: Float[Tensor, "24 t h w"] = torch.randn(24, video_length(frames), height, width, generator=generator)
        return cls(video, torch.randn(32, 2, audio_length(frames), generator=generator))


@dataclass(frozen=True, slots=True)
class Held:
    """:class:`Known`, ready for the loop."""

    clean: Float[Tensor, "24 t h w"]
    """The known values."""
    keep: Bool[Tensor, "1 t h w"]
    """Which cells keep them."""
    shown: Float[Tensor, "24 t h w"]
    """What H3 sees of them."""
    whole: Bool[Tensor, "1 t h w"]
    """The cells of patches that are known as a whole."""


def almost_clean(latents: Float[Tensor, "*shape"], noise: Float[Tensor, "*shape"]) -> Float[Tensor, "*shape"]:
    """Latents at :data:`VISUAL_TIME`."""
    return VISUAL_TIME * latents + (1 - VISUAL_TIME) * noise


@torch.no_grad()
def denoise(
    transformer: MiniMaxH3Transformer3DModel,
    prompt: Prompt,
    conditions: list[Condition],
    frames: int,
    noise: Noise,
    steps: list[Step],
    known: Known | None = None,
    seed: int = 0,
    on_step: OnStep = lambda _step, _of: None,
) -> tuple[Float[Tensor, "24 t h w"], Float[Tensor, "32 2 a"]]:
    """Draw one video of at most a few seconds.

    Args:
        transformer: FL2VA or Ref2VA.
        prompt: On any device; the loop runs on its device.
        conditions: What H3 sees next to the target.
        frames: Length of the video, 17n + 5.
        noise: The start; its shape is the size of the video.
        steps: The sampler.
        known: Cells of the target that stay as they are.
        seed: Of the fresh noise that some samplers add in every step.
        on_step: Called before every step.

    Returns:
        Clean latents of the video and of its sound, on the prompt's device.
    """
    device: torch.device = prompt.embeds.device
    height, width = noise.video.shape[2:]
    layout: Layout = pack(prompt.tags.cpu(), conditions, frames, height, width)
    generator: torch.Generator = torch.Generator().manual_seed(0)
    visual: list[Tensor] = [condition.latents for condition in conditions if condition.is_video]
    grain: list[Tensor] = noise.conditions or [torch.randn(latents.shape, generator=generator) for latents in visual]
    given: list[Tensor] = [video_tokens(almost_clean(latents, own).to(device)) for latents, own in zip(visual, grain, strict=True)]
    heard: list[Tensor] = [audio_tokens(condition.latents.to(device)) for condition in conditions if not condition.is_video]
    states: list[Tensor] = [noise.video.to(device), noise.audio.to(device)]

    # The rows of each time: 0 the video's, 1 the sound's, 2 visual conditions, 3 sound conditions.
    clock: Int64[Tensor, "rows"] = torch.zeros(len(layout.tags), dtype=torch.long)
    clock[layout.video_rows[: layout.condition_video_rows]] = 2
    clock[layout.audio_rows] = 1
    clock[layout.audio_rows[: layout.condition_audio_rows]] = 3
    held: Held | None = None
    if known is not None:
        # A patch is known if all its cells are. The others show H3 the sampler's own state, known cells too.
        whole: Bool[Tensor, "1 t ph pw"] = ~torch.nn.functional.max_pool2d((~known.keep).float()[None], PATCH).bool()
        clock[layout.video_rows[layout.condition_video_rows :][whole.flatten()]] = 2
        whole_cells: Bool[Tensor, "1 t h w"] = whole.repeat_interleave(PATCH, 2).repeat_interleave(PATCH, 3)
        clean: Float[Tensor, "24 t h w"] = known.latents.to(device)
        held = Held(clean, known.keep[None].to(device), almost_clean(clean, states[0]), whole_cells.to(device))
    fixed: dict[str, Tensor] = {
        "encoder_hidden_states": prompt.embeds,
        "token_tags": layout.tags.to(device),
        "position_ids": layout.positions.to(device),
        "video_indices": layout.video_rows.to(device),
        "audio_indices": layout.audio_rows.to(device),
        "text_indices": layout.text_rows.to(device),
    }
    fresh_noise: torch.Generator = torch.Generator(device).manual_seed(seed)
    history: tuple[list[Tensor], list[Tensor]] = ([], [])
    for index, step in enumerate(steps):
        on_step(index + 1, len(steps))
        video_time, audio_time = step.times
        times: Float[Tensor, "4"] = torch.tensor([video_time, audio_time, max(video_time, VISUAL_TIME), SOUND_TIME], dtype=torch.float32)
        distinct, of_clock = times.unique(return_inverse=True)
        seen: Float[Tensor, "24 t h w"] = states[0] if held is None else torch.where(held.whole, held.shown, states[0])
        output = transformer(
            hidden_states=torch.cat([*given, video_tokens(seen)])[None],
            audio_hidden_states=torch.cat([*heard, audio_tokens(states[1])])[None],
            timestep=distinct.to(device),
            timestep_indices=of_clock[clock].to(device),
            **fixed,
        )
        flows: tuple[Tensor, Tensor] = (
            video_latents(output.sample[0, layout.condition_video_rows :].float(), height, width),
            audio_latents(output.audio_sample[0, layout.condition_audio_rows :].float()),
        )
        for stream, flow in enumerate(flows):
            predicted: Tensor = (seen if stream == 0 else states[1]) + step.sigmas[stream] * flow
            if stream == 0 and held is not None:
                predicted = torch.where(held.keep, held.clean, predicted)
            history[stream].insert(0, predicted)
            del history[stream][len(step.predictions[stream]) + 1 :]
            fresh: Tensor | None = torch.randn(predicted.shape, generator=fresh_noise, device=device) if step.noise[stream] else None
            states[stream] = advance(step, stream, states[stream], history[stream], fresh)
    return states[0], states[1]
