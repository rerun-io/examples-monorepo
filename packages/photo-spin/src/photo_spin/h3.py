"""MiniMax H3 (:mod:`minimax_h3`) as photo-spin uses it: one reference picture, silence and a prompt in, a video out, in 4 steps."""

from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeAlias

import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import AutoencoderKLMiniMaxH3Audio
from jaxtyping import Float, Float32, UInt8
from minimax_h3 import model
from minimax_h3.denoise import Noise, Prompt, denoise
from minimax_h3.layout import CELL, FPS, audio_latents, audio_length, references, video_length
from minimax_h3.sampler import Schedule, euler
from minimax_h3.weights import H3Files, Lora
from numpy import ndarray
from torch import Tensor

STEPS: int = 4
VIDEO_SHIFT: float = 6.0
"""Noise shift of the video schedule: the value that the 768p LoRA was trained with (H3's own is 12)."""
NUM_FRAMES: int = 124

OnStage: TypeAlias = Callable[[str], None]
"""Called with one line at the start of every stage and denoising step; what it raises ends the run."""


@torch.no_grad()
def silence(h3: Path) -> Float32[Tensor, "32 2 t"]:
    """The latents of a silent sound as long as the video, normalised; they are not zero.

    Args:
        h3: Folder with H3's ``audio_vae``, which only this function needs.
    """
    vae: Any = AutoencoderKLMiniMaxH3Audio.from_pretrained(h3, subfolder="audio_vae")
    latents: Float32[Tensor, "2 32 t"] = vae.encode(torch.zeros(2, 1, NUM_FRAMES * vae.config.sampling_rate // FPS), return_dict=False)[0].mode()
    mean, std = (torch.tensor(values)[:, None, None] for values in (vae.config.latents_mean, vae.config.latents_std))
    return (latents.transpose(0, 1) - mean) / std


def draw_noise(seed: int, picture: Float[Tensor, "24 1 ph pw"], height: int, width: int) -> Noise:
    """The noise of a run in the order of diffusers' Ref2VA pipeline (picture, video, sound), so that a seed means the same there and here."""
    generator: torch.Generator = torch.Generator().manual_seed(seed)
    of_picture: Float32[Tensor, "24 1 ph pw"] = torch.randn(picture.shape, generator=generator)
    video: Float32[Tensor, "24 t h w"] = torch.randn(24, video_length(NUM_FRAMES), height, width, generator=generator)
    sound: Float32[Tensor, "rows 32"] = torch.randn(2 * audio_length(NUM_FRAMES), 32, generator=generator)
    return Noise(video, audio_latents(sound), [of_picture])


class H3:
    """The loaded models: ``h3(picture, prompt, seed, size, on_stage)`` is a video."""

    def __init__(self, files: H3Files, lora: Path) -> None:
        self.core: model.H3 = model.H3(files, [Lora(lora)])
        self.silence: Float32[Tensor, "32 2 t"] = silence(files.h3)

    def __call__(self, picture: UInt8[ndarray, "ph pw 3"], prompt: str, seed: int, size: tuple[int, int], on_stage: OnStage) -> UInt8[Tensor, "n 3 h w"]:
        """Draw one video on the GPU; it comes back in RAM.

        Args:
            picture: The reference; both sides a multiple of 32.
            prompt: H3's prompt; it may name ``<Picture 1>`` and ``<Audio 1>`` (silence).
            seed: Of the noise.
            size: Width and height of the video, multiples of 32.
            on_stage: Told about the progress.
        """
        core: model.H3 = self.core
        on_stage("Reading the picture")
        read: Prompt = core.read(prompt, [picture], sounds=1)
        on_stage("Encoding the picture")
        with core.vae.on_gpu():
            seen: Float[Tensor, "24 1 ph pw"] = core.vae.encode(torch.from_numpy(picture.copy()).permute(2, 0, 1)[None])
        width, height = size
        latents: Float[Tensor, "24 t h w"] = denoise(
            core.transformer,
            read,
            references([seen, self.silence]),
            NUM_FRAMES,
            draw_noise(seed, seen, height // CELL, width // CELL),
            euler(Schedule.linear(STEPS, VIDEO_SHIFT)),
            on_step=lambda step, of: on_stage(f"Drawing, step {step} of {of}"),
        )[0]
        on_stage("Decoding the video")
        with core.vae.on_gpu():
            return torch.cat([(frames * 255.0).round().to(torch.uint8).cpu() for frames in core.vae.decode(latents)])
