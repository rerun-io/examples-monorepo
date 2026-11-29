"""Denoising previews: each step's x_0 estimate of every view, decoded cheaply by TAEW2.2.

The STEP_HOOKS seam of fdanyone.model.denoise hands over each group's clean-latent estimate; the full Wan 2.2
VAE would take seconds per view, the TAEW2.2 tiny decoder takes milliseconds for one latent frame.
"""

import rerun as rr
import torch
from jaxtyping import Float, UInt8
from simplecv.rerun_log_utils import jpeg_images
from taehv import TAEHV

from fdanyone_rerun.rerun_log import DIFFUSION_TIMELINE


def preview_latent_index(num_latent_frames: int) -> int:
    """The latent frame a preview shows: the middle of the clip (latent frame ``i`` decodes to pixel frame ``4 i``)."""
    return num_latent_frames // 2


def preview_latents(clean_estimate: Float[torch.Tensor, "views 48 t h w"]) -> Float[torch.Tensor, "views 48 1 h w"]:
    """The latent frame each preview shows, copied out of the step's estimate (on its device and stream; the estimate
    itself is the denoiser's and can go)."""
    index: int = preview_latent_index(clean_estimate.shape[2])
    return clean_estimate[:, :, index : index + 1].clone()


@torch.inference_mode()
def decode_previews(decoder: TAEHV, latents: Float[torch.Tensor, "views 48 1 h w"]) -> UInt8[torch.Tensor, "views 3 height width"]:
    """Decode each view's preview latent frame (``preview_latents``) to RGB, on the latents' device."""
    decoded: Float[torch.Tensor, "views frames 3 height width"] = decoder.decode_video(
        latents.transpose(1, 2).to(dtype=torch.float16), parallel=False, show_progress_bar=False
    )
    return (decoded[:, 0].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)


def log_previews(step_index: int, entities: list[str], latents: Float[torch.Tensor, "views 48 1 h w"], recording: rr.RecordingStream) -> None:
    """One denoising step's previews (on the logging thread): TAEW2.2 on the latents' GPU, JPEG there, then the log."""
    from fdanyone.assets import TAEW2_2
    from fdanyone.model.vae import load_tiny_decoder
    from fdanyone_rerun.assets import model_dir

    # Upstream's cached TAEW2.2, shared with its target decode (loaded after run_views set the allocator policy).
    decoder: TAEHV = load_tiny_decoder(model_dir() / TAEW2_2, str(latents.device))
    recording.set_time(DIFFUSION_TIMELINE, sequence=step_index)
    for entity, image in zip(entities, jpeg_images(decode_previews(decoder, latents)), strict=True):
        recording.log(entity, image)
    recording.reset_time()
