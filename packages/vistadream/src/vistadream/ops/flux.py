import gc
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import torch
from diffusers.models.autoencoders.autoencoder_tiny import AutoencoderTiny
from diffusers.pipelines.flux.pipeline_flux_fill import FluxFillPipeline
from jaxtyping import Bool, Float, UInt8
from PIL import Image
from torch import Tensor


@dataclass(frozen=True, slots=True)
class DenoisingStep:
    """The sampler's state after one step, as pictures."""

    step: int
    """Finished steps, from 1."""
    noise_level: float
    """Sigma: the share of noise left, from 1 to 0."""
    noisy: UInt8[np.ndarray, "h w 3"]
    """What the sampler holds."""
    prediction: UInt8[np.ndarray, "h w 3"] | None
    """The clean picture this step was heading for; None after the first step, whose start the pipeline does not give."""


OnStep: TypeAlias = Callable[[DenoisingStep], None]


def predicted_image_latents(
    before: Float[Tensor, "b n c"], after: Float[Tensor, "b n c"], sigma_before: float, sigma_after: float
) -> Float[Tensor, "b n c"]:
    """The clean latents that one Euler step of a flow-matching sampler aims at.

    The sampler walks along ``(1 - sigma) * clean + sigma * noise``; the step gives the direction, so follow it to sigma 0.
    """
    velocity: Float[Tensor, "b n c"] = (after - before) / (sigma_after - sigma_before)
    return after - sigma_after * velocity


@dataclass
class FluxInpaintingConfig:
    """How FLUX paints."""

    num_steps: int = 25
    """FLUX denoising steps."""
    guidance: float = 30.0
    """FLUX guidance scale."""
    offload: bool = False
    """Keep FLUX in CPU memory between its parts. Slower (a view takes 11 s instead of 4), and the peak stays about the same."""
    seed: int = 42
    """Seed of the noise that FLUX starts from."""


class FluxInpainting:
    """FLUX.1 Fill without a text prompt."""

    def __init__(self, config: FluxInpaintingConfig) -> None:
        self.config: FluxInpaintingConfig = config
        self.pipe: FluxFillPipeline = FluxFillPipeline.from_pretrained("black-forest-labs/FLUX.1-Fill-dev", torch_dtype=torch.bfloat16)
        # The prompt is always empty: encode it once and drop the text encoders, 10 GB that each call would move to the GPU.
        self.pipe.text_encoder.to("cuda")
        self.pipe.text_encoder_2.to("cuda")
        with torch.inference_mode():
            self.prompt_embeds, self.pooled_prompt_embeds, _ = self.pipe.encode_prompt(prompt="", prompt_2=None, device=torch.device("cuda"))
        self.pipe.register_modules(text_encoder=None, text_encoder_2=None)
        gc.collect()
        torch.cuda.empty_cache()
        if config.offload:
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to("cuda")
        # A 10 MB decoder for the previews: FLUX's own would take half a second for each step.
        self.preview_decoder: AutoencoderTiny = AutoencoderTiny.from_pretrained("madebyollin/taef1", torch_dtype=torch.bfloat16).to("cuda")

    @torch.inference_mode()
    def __call__(
        self,
        rgb_hw3: UInt8[np.ndarray, "h w 3"],
        mask: Bool[np.ndarray, "h w"],
        on_step: OnStep | None = None,
    ) -> UInt8[np.ndarray, "h w 3"]:
        """Paint a picture's holes.

        Args:
            rgb_hw3: The picture; both sides are multiples of 16.
            mask: True where FLUX paints.
            on_step: Gets every denoising step, which costs about 6 ms a step; an exception it raises ends the run.
        """
        height, width = mask.shape
        before: Tensor | None = None

        def pictures(latents: list[Tensor]) -> UInt8[np.ndarray, "b h w 3"]:
            unpacked: Tensor = FluxFillPipeline._unpack_latents(torch.cat(latents), height, width, self.pipe.vae_scale_factor)
            decoded: Tensor = self.preview_decoder.decode(unpacked, return_dict=False)[0]
            return ((decoded.permute(0, 2, 3, 1).float().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).cpu().numpy()

        def step_done(pipe: FluxFillPipeline, step: int, _timestep: Tensor, tensors: dict[str, Tensor]) -> dict[str, Tensor]:
            nonlocal before
            assert on_step is not None
            after: Tensor = tensors["latents"]
            sigma_before: float = float(pipe.scheduler.sigmas[step])
            sigma_after: float = float(pipe.scheduler.sigmas[step + 1])
            heading: list[Tensor] = []
            if before is not None and sigma_after > 0.0:  # without noise left, the state is the prediction
                heading = [predicted_image_latents(before, after, sigma_before, sigma_after)]
            shown: UInt8[np.ndarray, "b h w 3"] = pictures([after, *heading])
            on_step(DenoisingStep(step=step + 1, noise_level=sigma_after, noisy=shown[0], prediction=None if before is None else shown[-1]))
            before = after
            return tensors

        result = self.pipe(
            prompt_embeds=self.prompt_embeds,
            pooled_prompt_embeds=self.pooled_prompt_embeds,
            image=Image.fromarray(rgb_hw3),
            mask_image=Image.fromarray(mask.astype(np.uint8) * 255),
            height=height,
            width=width,
            num_inference_steps=self.config.num_steps,
            guidance_scale=self.config.guidance,
            generator=torch.Generator("cpu").manual_seed(self.config.seed),
            callback_on_step_end=None if on_step is None else step_done,
        )
        return np.array(result.images[0].convert("RGB"))
