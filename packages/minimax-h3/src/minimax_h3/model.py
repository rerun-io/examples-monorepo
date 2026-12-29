"""H3 with everything it needs: the prompt encoder, one transformer with its LoRAs, and the video VAE.

All of it stays in RAM (about 45 GB) and visits the GPU part by part. H3's sound is drawn too, because the model draws both
together, but nothing here decodes it: the tools keep the sound of their source.
"""

from typing import Any

import numpy as np
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep, get_qwen3vl_prompt_embeds
from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3AudioReference, MiniMaxH3ImageReference, MiniMaxH3VideoReference
from jaxtyping import Int64, UInt8
from numpy import ndarray
from PIL import Image
from torch import Tensor
from transformers import AutoTokenizer, Qwen3VLProcessor

from minimax_h3.denoise import Prompt
from minimax_h3.layers import LoraLinear
from minimax_h3.layout import FPS
from minimax_h3.streaming import release_pinned
from minimax_h3.vae import VideoVae
from minimax_h3.weights import GPU, H3Files, Lora, load_prompt_encoder, load_transformer

PROMPT_FPS: float = 2.0
"""Rate at which the prompt encoder sees a video."""


def present(
    tokenizer: Any, processor: Any, prompt: str, pictures: list[UInt8[ndarray, "_ _ 3"]], video: UInt8[ndarray, "n h w 3"] | None, sounds: int = 0
) -> tuple[list[int], Int64[Tensor, "rows"], dict[str, Tensor]]:
    """What the prompt encoder reads: a label for every sound, picture and video, with the picture itself, then the prompt.

    The order is pictures, sounds, video. Of a sound the encoder reads only the label.

    Returns:
        The token ids, the kind of every token (:mod:`minimax_h3.layout`), and the pixels.
    """
    merged: int = processor.image_processor.merge_size**2
    pixels: dict[str, Tensor] = {}
    references: list[Any] = [MiniMaxH3ImageReference(Image.fromarray(picture)) for picture in pictures]
    picture_tokens: list[int] = []
    video_tokens: list[int] = []
    stamps: list[list[float]] = []
    if pictures:
        features: Any = processor.image_processor(images=[Image.fromarray(picture) for picture in pictures], return_tensors="pt")
        pixels |= {"pixel_values": features["pixel_values"], "image_grid_thw": features["image_grid_thw"]}
        picture_tokens = [int(grid.prod()) // merged for grid in features["image_grid_thw"]]
    references += [MiniMaxH3AudioReference(torch.zeros(2, 1)) for _ in range(sounds)]
    if video is not None:
        references.append(MiniMaxH3VideoReference(video, fps=float(FPS)))
        sampled, seconds = MiniMaxH3Ref2VATextEncoderStep._sample_video_condition_frames(
            video, float(FPS), PROMPT_FPS, processor.video_processor.temporal_patch_size
        )
        features = processor.video_processor(videos=[np.stack(sampled)], do_sample_frames=False, return_tensors="pt")
        pixels |= {"pixel_values_videos": features["pixel_values_videos"], "video_grid_thw": features["video_grid_thw"]}
        video_tokens = [int(grid[1] * grid[2]) // merged for grid in features["video_grid_thw"]]
        stamps = [seconds]
    ids, tags = MiniMaxH3Ref2VATextEncoderStep._build_presentation(tokenizer, prompt, references, picture_tokens, video_tokens, stamps)
    return ids, torch.tensor(tags, dtype=torch.long), pixels


class H3:
    """The loaded models. One run at a time."""

    def __init__(self, files: H3Files, loras: list[Lora]) -> None:
        self.transformer: Any = None
        self.loaded: tuple[H3Files, list[Lora]] | None = None
        self.use(files, loras)
        self.prompt_encoder: Any = load_prompt_encoder(files)
        self.tokenizer: Any = AutoTokenizer.from_pretrained(files.h3 / "tokenizer")
        self.processor: Any = Qwen3VLProcessor.from_pretrained(files.h3 / "processor")
        self.vae: VideoVae = VideoVae(AutoencoderKLMiniMaxH3.from_pretrained(files.h3, subfolder="vae", torch_dtype=torch.float16), GPU)

    def use(self, files: H3Files, loras: list[Lora]) -> None:
        """Have this transformer with these LoRAs loaded; another one leaves the RAM first (22 GB)."""
        if self.loaded == (files, loras):
            return
        self.loaded = None
        self.transformer = None
        release_pinned()
        self.transformer = load_transformer(files, loras)
        self.loaded = (files, loras)

    def use_loras(self, active: bool) -> None:
        """Switch all LoRAs on or off."""
        for module in self.transformer.modules():
            if isinstance(module, LoraLinear):
                module.active = active

    @torch.no_grad()
    def read(
        self, prompt: str, pictures: list[UInt8[ndarray, "_ _ 3"]], video: UInt8[ndarray, "n h w 3"] | None = None, sounds: int = 0
    ) -> Prompt:
        """Encode a prompt with what it may name.

        Args:
            prompt: The text.
            pictures: ``<Picture 1>`` and so on.
            video: ``<Video 1>``, at 24 fps.
            sounds: How many ``<Audio 1>`` and so on there are; their latents go to the loop as conditions.
        """
        ids, tags, pixels = present(self.tokenizer, self.processor, prompt, pictures, video, sounds)
        embeds: Tensor = get_qwen3vl_prompt_embeds(self.prompt_encoder, self.processor, ids, pixels, device=GPU, dtype=torch.bfloat16)
        return Prompt(embeds, tags)
