"""H3's video VAE for videos of any length: it works in clips of 17 frames, so only one clip has to be on the GPU."""

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from typing import Any

import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
from jaxtyping import Float, UInt8
from torch import Tensor

from minimax_h3.layout import CLIP_FRAMES, CLIP_TOKENS

TOKENS_DROPPED: int = 3
"""Latents of the last clip that no frame needs: 17n + 5 frames are 5n + 2 latents."""
FADE_FRAMES: int = 5
"""Frames that two decoded clips share; they fade into each other."""
PAD_FRAMES: int = 3
"""Frames before the first one of a decoded clip that do not exist."""


class VideoVae:
    """Pixels to normalised latents and back. The pictures' tiles, 256 pixels wide, are diffusers' own."""

    def __init__(self, model: AutoencoderKLMiniMaxH3, device: torch.device) -> None:
        self.model: Any = model
        config: Any = model.config
        self.device: torch.device = device
        self.mean: Float[Tensor, "24 1 1 1"] = torch.tensor(config.latents_mean, device=device)[:, None, None, None]
        self.std: Float[Tensor, "24 1 1 1"] = torch.tensor(config.latents_std, device=device)[:, None, None, None]
        self.pixel_mean: Float[Tensor, "3 1 1"] = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
        self.pixel_std: Float[Tensor, "3 1 1"] = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]

    @contextmanager
    def on_gpu(self) -> Generator[None]:
        """Keep the VAE on its device for the length of a ``with`` block; outside it waits in RAM."""
        try:
            self.model.to(self.device)
            yield
        finally:
            self.model.cpu()
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _encode_clip(self, frames: Tensor) -> Float[Tensor, "24 t h w"]:
        """At most 17 frames, uint8 or 0..1; a shorter clip (but not a single picture) is filled with its last frame."""
        pixels: Float[Tensor, "n 3 h w"] = frames.to(self.device).float() / (255.0 if frames.dtype == torch.uint8 else 1.0)
        if 1 < len(pixels) < CLIP_FRAMES:
            pixels = torch.cat([pixels, pixels[-1:].expand(CLIP_FRAMES - len(pixels), -1, -1, -1)])
        normal: Float[Tensor, "1 3 n h w"] = ((pixels - self.pixel_mean) / self.pixel_std).transpose(0, 1)[None]
        moments: Float[Tensor, "48 t h w"] = self.model._encode_clip(normal)[0]
        return (moments[:24].float() - self.mean) / self.std

    def encode(self, frames: UInt8[Tensor, "n 3 h w"] | Float[Tensor, "n 3 h w"], drop_tail: bool = True) -> Float[Tensor, "24 t lh lw"]:
        """The mean latents of a video, in RAM.

        Args:
            frames: A picture, or ``17n + 5`` frames; sides are multiples of 16. Floats are 0..1.
            drop_tail: False for whole clips that go on in another video: all five latents of the last clip come back.
        """
        latents: Float[Tensor, "24 t h w"] = torch.cat(
            [self._encode_clip(frames[start : start + CLIP_FRAMES]).cpu() for start in range(0, len(frames), CLIP_FRAMES)], dim=1
        )
        return latents[:, :-TOKENS_DROPPED] if drop_tail and len(frames) > 1 else latents

    @torch.no_grad()
    def decode(self, latents: Float[Tensor, "24 t h w"]) -> Iterator[Float[Tensor, "n 3 hp wp"]]:
        """The frames of ``5n + 2`` latents, 0..1, on the VAE's device: n clips of 17, then the last 5."""
        tail: Float[Tensor, "5 3 h w"] | None = None
        fade: Float[Tensor, "5 1 1 1"] = (torch.arange(FADE_FRAMES, device=self.device) / FADE_FRAMES)[:, None, None, None]
        for start in range(0, latents.shape[1] - 2, CLIP_TOKENS):
            clip: Float[Tensor, "24 7 h w"] = latents[:, start : start + CLIP_TOKENS + 2].to(self.device) * self.std + self.mean
            decoded: Float[Tensor, "28 3 h w"] = self.model._decode_clip(clip[None].to(self.model.post_quant_conv.weight.dtype))[0].transpose(0, 1).float()
            body: Float[Tensor, "17 3 h w"] = decoded[PAD_FRAMES : PAD_FRAMES + CLIP_FRAMES]
            if tail is not None:
                body = torch.cat([tail * (1 - fade) + body[:FADE_FRAMES] * fade, body[FADE_FRAMES:]])
            tail = decoded[-FADE_FRAMES:]
            yield (body * self.pixel_std + self.pixel_mean).clamp(0, 1)
        if tail is not None:
            yield (tail * self.pixel_std + self.pixel_mean).clamp(0, 1)

    def round_trip(self, latents: Float[Tensor, "24 t h w"], first: int = 0) -> tuple[Float[Tensor, "n 3 hp wp"], Float[Tensor, "24 m h w"]]:
        """Decode the latents from ``first`` on, and encode their frames again.

        What H3 draws is not quite what the VAE would make of the same pictures. Given back to H3 as the start of the next
        window, that difference grows from window to window; this step removes it.

        Returns:
            The frames of the clip of ``first`` and all later ones, on the VAE's device, and the new latents from ``first`` on,
            in RAM.
        """
        clip: int = first // CLIP_TOKENS
        lead: int = min(clip, 1)  # the first frames of a clip fade in from the clip before it
        decoded: Iterator[Float[Tensor, "n 3 h w"]] = self.decode(latents[:, (clip - lead) * CLIP_TOKENS :])
        for _ in range(lead):
            next(decoded)
        frames: Float[Tensor, "n 3 hp wp"] = torch.cat(list(decoded))
        return frames, self.encode(frames)[:, first - clip * CLIP_TOKENS :]
