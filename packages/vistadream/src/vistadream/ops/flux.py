from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import torch
from diffusers import AutoencoderTiny, FluxFillPipeline
from jaxtyping import Float, UInt8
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
    """Configuration for Flux Fill inpainting via HuggingFace diffusers."""

    offload: bool = True
    """Whether to use CPU offloading to reduce VRAM usage."""
    num_steps: int = 25
    """Number of denoising steps."""
    guidance: int | float = 30.0
    """Guidance scale for classifier-free guidance."""
    seed: int = 42
    """Random seed for reproducibility."""


class FluxInpainting:
    """Flux Fill inpainting wrapper around HuggingFace diffusers FluxFillPipeline."""

    def __init__(self, config: FluxInpaintingConfig) -> None:
        self.config: FluxInpaintingConfig = config
        self.pipe: FluxFillPipeline = FluxFillPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-Fill-dev",
            torch_dtype=torch.bfloat16,
        )
        if config.offload:
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe = self.pipe.to("cuda")
        # A 10 MB decoder for the previews: FLUX's own would have to be swapped onto the GPU after every step.
        self.preview_decoder: AutoencoderTiny = AutoencoderTiny.from_pretrained("madebyollin/taef1", torch_dtype=torch.bfloat16).to("cuda")

    @torch.inference_mode()
    def __call__(
        self,
        rgb_hw3: UInt8[np.ndarray, "h w 3"],
        mask: UInt8[np.ndarray, "h w"],
        on_step: OnStep | None = None,
    ) -> Image.Image:
        """Run Flux Fill inpainting.

        Args:
            rgb_hw3: Input RGB image. Masked regions should contain the border/background.
            mask: Inpainting mask where 255 = fill (inpaint), 0 = keep.
            on_step: Gets every denoising step, which costs about 6 ms a step; an exception it raises ends the run.

        Returns:
            Inpainted PIL Image.
        """
        image: Image.Image = Image.fromarray(rgb_hw3)
        mask_image: Image.Image = Image.fromarray(mask)

        height: int = rgb_hw3.shape[0]
        width: int = rgb_hw3.shape[1]
        before: Tensor | None = None

        def step_done(pipe: FluxFillPipeline, step: int, _timestep: Tensor, tensors: dict[str, Tensor]) -> dict[str, Tensor]:
            nonlocal before
            if on_step is None:
                return tensors

            def picture(latents: Tensor) -> UInt8[np.ndarray, "h w 3"]:
                decoded: Tensor = self.preview_decoder.decode(pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor)).sample
                return ((decoded[0].permute(1, 2, 0).float().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).cpu().numpy()

            after: Tensor = tensors["latents"]
            sigma_before: float = float(pipe.scheduler.sigmas[step])
            sigma_after: float = float(pipe.scheduler.sigmas[step + 1])
            prediction: UInt8[np.ndarray, "h w 3"] | None = None
            if before is not None:
                prediction = picture(predicted_image_latents(before, after, sigma_before, sigma_after))
            before = after.clone()
            on_step(DenoisingStep(step=step + 1, noise_level=sigma_after, noisy=picture(after), prediction=prediction))
            return tensors

        result = self.pipe(
            prompt="",
            image=image,
            mask_image=mask_image,
            height=height,
            width=width,
            num_inference_steps=self.config.num_steps,
            guidance_scale=self.config.guidance,
            generator=torch.Generator("cpu").manual_seed(self.config.seed),
            callback_on_step_end=step_done,
        )
        return result.images[0]
