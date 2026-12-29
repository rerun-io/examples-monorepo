"""The loop, with a tiny transformer on the CPU: the same numbers as diffusers' own blocks, and known latents that stay."""

import pytest
import torch
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import MiniMaxH3FL2VACoreDenoiseStep
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline
from diffusers.modular_pipelines.modular_pipeline import PipelineState
from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler

from minimax_h3.denoise import Known, Noise, Prompt, denoise
from minimax_h3.layout import Condition, audio_latents, audio_length, video_length
from minimax_h3.sampler import Schedule, er_sde, euler, res_multistep

FRAMES: int = 124
HEIGHT, WIDTH = 4, 6
STEPS: int = 4


@pytest.fixture(scope="module")
def transformer() -> MiniMaxH3Transformer3DModel:
    """H3's own class, 1000 times smaller."""
    torch.manual_seed(0)
    model: MiniMaxH3Transformer3DModel = MiniMaxH3Transformer3DModel(
        num_attention_heads=2, attention_head_dim=128, hidden_size=32, num_layers=2, num_refiner_layers=1, ffn_dim=64, text_dim=16, freq_dim=32, time_embed_hidden_dim=32, time_embed_dim=16
    )  # fmt: skip
    return model.eval().requires_grad_(False)


@pytest.fixture(scope="module")
def prompt() -> Prompt:
    return Prompt(torch.randn(1, 7, 16, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 0, 0, 0, 1, 1]))


def test_the_loop_equals_diffusers_blocks(transformer: MiniMaxH3Transformer3DModel, prompt: Prompt) -> None:
    keyframe: torch.Tensor = torch.randn(1, 24, 1, HEIGHT, WIDTH, generator=torch.Generator().manual_seed(2))
    pipe = MiniMaxH3ModularPipeline(blocks=MiniMaxH3FL2VACoreDenoiseStep())
    pipe.update_components(transformer=transformer, scheduler=MiniMaxH3Scheduler(shift=12.0), audio_scheduler=MiniMaxH3Scheduler(shift=3.0))
    state = pipe(
        prompt_embeds=prompt.embeds, text_token_tags=prompt.tags, condition_latents=[keyframe], keyframe_anchors=("first",),
        height=HEIGHT * 16, width=WIDTH * 16, num_frames=FRAMES, num_inference_steps=STEPS + 1, generator=torch.Generator().manual_seed(3),
    )  # fmt: skip
    assert isinstance(state, PipelineState)

    generator: torch.Generator = torch.Generator().manual_seed(3)  # diffusers' order: conditions, video, then the sound as rows
    condition_noise: torch.Tensor = torch.randn(keyframe.shape, generator=generator)[0]
    video_noise: torch.Tensor = torch.randn(1, 24, video_length(FRAMES), HEIGHT, WIDTH, generator=generator)[0]
    audio_noise: torch.Tensor = torch.randn(2 * audio_length(FRAMES), 32, generator=generator)
    noise: Noise = Noise(video_noise, audio_latents(audio_noise), [condition_noise])
    video, audio = denoise(transformer, prompt, [Condition(keyframe[0])], FRAMES, noise, euler(Schedule.linear(STEPS, 12.0)))
    assert torch.allclose(video, state.get("latents")[0], atol=2e-5)
    assert torch.allclose(audio, state.get("audio_latents").permute(1, 0, 2), atol=2e-5)


@pytest.mark.parametrize("steps", [res_multistep(Schedule.linear(6, 12.0)), er_sde(Schedule.comfy_simple(6, 12.0))], ids=["res", "er-sde"])
def test_known_cells_come_back_unchanged(transformer: MiniMaxH3Transformer3DModel, prompt: Prompt, steps: list) -> None:
    frames: int = 22
    latents: torch.Tensor = torch.randn(24, video_length(frames), HEIGHT, WIDTH, generator=torch.Generator().manual_seed(4))
    keep: torch.Tensor = torch.zeros(video_length(frames), HEIGHT, WIDTH, dtype=torch.bool)
    keep[:, 1:, :3] = True  # an odd cut: some patches are half known
    noise: Noise = Noise.draw(torch.Generator().manual_seed(5), frames, HEIGHT, WIDTH)
    video, _ = denoise(transformer, prompt, [], frames, noise, steps, Known(latents, keep))
    mask: torch.Tensor = keep.expand_as(latents)
    assert torch.equal(video[mask], latents[mask])
    assert not torch.isclose(video[~mask], latents[~mask]).any()


def test_a_known_patch_is_told_to_be_clean(transformer: MiniMaxH3Transformer3DModel, prompt: Prompt) -> None:
    """Whole known patches carry the time 0.999, half known ones the time of the step."""
    frames: int = 22
    keep: torch.Tensor = torch.zeros(7, HEIGHT, WIDTH, dtype=torch.bool)
    keep[0, :, :3] = True  # the first patch column whole, half of the second
    seen: list[torch.Tensor] = []

    def look(_module: torch.nn.Module, _args: object, kwargs: dict[str, torch.Tensor]) -> None:
        rows: torch.Tensor = kwargs["timestep"][kwargs["timestep_indices"]]
        seen.append(rows[kwargs["video_indices"]].reshape(7, 2, 3))

    hook = transformer.register_forward_pre_hook(look, with_kwargs=True)
    try:
        noise: Noise = Noise.draw(torch.Generator().manual_seed(5), frames, HEIGHT, WIDTH)
        denoise(transformer, prompt, [], frames, noise, euler(Schedule.linear(2, 12.0)), Known(torch.zeros(24, 7, HEIGHT, WIDTH), keep))
    finally:
        hook.remove()
    assert seen[0][0, 0].tolist() == pytest.approx([0.999, 0.0, 0.0], abs=1e-6)
    assert seen[1][0, 0].tolist() == pytest.approx([0.999, 1 / 13, 1 / 13], abs=1e-6)
    assert seen[1][1].flatten().tolist() == pytest.approx([1 / 13] * 6, abs=1e-6)


def test_the_same_seed_gives_the_same_video(transformer: MiniMaxH3Transformer3DModel, prompt: Prompt) -> None:
    """ER-SDE draws noise in every step; other work on the device must not change it."""
    noise: Noise = Noise.draw(torch.Generator().manual_seed(5), 22, HEIGHT, WIDTH)
    steps = er_sde(Schedule.comfy_simple(3, 12.0))
    videos: list[torch.Tensor] = []
    for seed in (1, 1, 2):
        torch.randn(3)
        videos.append(denoise(transformer, prompt, [], 22, noise, steps, seed=seed)[0])
    assert torch.equal(videos[0], videos[1]) and not torch.equal(videos[0], videos[2])
