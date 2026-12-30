"""What photo-spin gives H3, against diffusers' own Ref2VA steps on the CPU."""

from types import SimpleNamespace
from typing import Any

import torch
from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareConditionLatentsStep, MiniMaxH3PrepareLatentsStep
from diffusers.modular_pipelines.modular_pipeline import PipelineState
from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
from minimax_h3.denoise import Noise, almost_clean
from minimax_h3.layout import audio_tokens, video_tokens
from torch import Tensor

from photo_spin.h3 import draw_noise


def test_a_seed_gives_the_noise_that_diffusers_pipeline_draws() -> None:
    picture: Tensor = torch.randn(24, 1, 8, 6, generator=torch.Generator().manual_seed(5))
    components: Any = SimpleNamespace(
        _execution_device=torch.device("cpu"), patch_size=(1, 2, 2), vae_latent_channels=24, audio_channels=2, audio_latent_channels=32,
        keyframe_noise_aug=0.999, scheduler=MiniMaxH3Scheduler(shift=6.0),
    )  # fmt: skip
    state: Any = PipelineState()
    request: dict[str, Any] = {
        "generator": torch.Generator().manual_seed(42), "condition_latents": [picture[None]], "num_condition_video_rows": 12,
        "num_latent_frames": 37, "latent_height": 4, "latent_width": 6, "num_audio_latents": 207,
    }  # fmt: skip
    for name, value in request.items():
        state.set(name, value)
    for step in (MiniMaxH3PrepareConditionLatentsStep(), MiniMaxH3PrepareLatentsStep()):
        _, state = step(components, state)

    noise: Noise = draw_noise(42, picture, height=4, width=6)
    assert torch.equal(video_tokens(noise.video), state.get("latents"))
    assert torch.equal(audio_tokens(noise.audio), state.get("audio_latents"))
    torch.testing.assert_close(video_tokens(almost_clean(picture, noise.conditions[0])), state.get("condition_rows"))
