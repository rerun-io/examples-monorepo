"""Bit-exact render-scoped H3 invariant cache tests."""

from typing import Any
from unittest.mock import patch

import torch
from diffsynth.models.minimax_h3_dit import MiniMaxH3DiT
from diffsynth.nvs import camera_branch
from diffsynth.pipelines import minimax_h3_nvs as nvs

from viewnext_rerun.kernels.step_cache import install_step_cache


def test_render_invariants() -> None:
    dit: Any = MiniMaxH3DiT(
        num_layers=2, token_refiner_num_layers=1, hidden_size=64, num_attention_heads=2,
        attention_head_dim=32, ffn_hidden_size=128, text_dim=32, time_embed_hidden_size=64,
        time_embed_dim=32, adaln_out_features=1152, final_adaln_out_features=128, rope_inv_freq_len=4,
    ).eval()
    camera_branch.enable_camera_branch(dit, heads=2, head_dim=16, rope_dim=8)
    for block in dit.blocks:
        torch.nn.init.normal_(block.camera_branch.out.weight, std=0.1)
    packed: dict = nvs.build_nvs_packed(2, 4, 4, 3, "cpu")
    prompt: torch.Tensor = torch.randn(3, 32)
    matrices: torch.Tensor = torch.eye(4).repeat(2, 2, 1, 1)
    latents: torch.Tensor = torch.randn(1, 24, 2, 4, 4)

    def predict(timestep: int = 500) -> torch.Tensor:
        out: Any = nvs.model_fn_minimax_h3_nvs(dit, latents, timestep, prompt, packed, None, prope_matrices=matrices)
        return out

    baseline: list[torch.Tensor] = [predict(t) for t in range(900, 0, -150)]
    with (
        patch.object(dit.condition_proj, "forward", wraps=dit.condition_proj.forward) as project,
        patch.object(dit.token_refiner, "forward", wraps=dit.token_refiner.forward) as refine,
        patch.object(dit.rope, "forward", wraps=dit.rope.forward) as rope,
        patch.object(camera_branch, "camera_branch_inputs", wraps=camera_branch.camera_branch_inputs) as camera,
        patch.object(torch, "cos", wraps=torch.cos) as cosine,
        patch.object(torch, "sin", wraps=torch.sin) as sine,
        install_step_cache(dit) as cache,
    ):
        for step in range(6):
            assert torch.equal(predict(900 - 150 * step), baseline[step])
        assert project.call_count == refine.call_count == rope.call_count == camera.call_count == 1
        for trig in (cosine, sine):
            assert sum(call.args[0].numel() == 8 * 8 for call in trig.call_args_list) == 1
        prompt = prompt + 1
        predict()
        assert refine.call_count == 2
        matrices = matrices.clone()
        predict()
        assert camera.call_count == 2
        packed = dict(packed)
        predict()
        assert camera.call_count == 3
        packed["img_position_ids"] = packed["img_position_ids"].clone()
        predict()
        assert rope.call_count == 2 and camera.call_count == 4
        cache.reset()
        predict()
        assert refine.call_count == 3 and rope.call_count == 3 and camera.call_count == 5
