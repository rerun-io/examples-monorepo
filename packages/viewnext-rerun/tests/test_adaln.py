"""The AdaLN reduction: every block's modulation W_b silu(t_emb(t)) + b_b through a shared rank-r basis of the curve."""

from typing import Any

import pytest
import torch
from diffsynth.models.minimax_h3_dit import MiniMaxH3DiT

from viewnext_rerun.runtime.adaln import LowRankLinear, choose_rank, reduce_adaln, sample_curve

HIDDEN: int = 64
EMBED: int = 32


def tiny_dit(layers: int = 3) -> MiniMaxH3DiT:
    """A small H3 DiT with the real classes (random weights, CPU, BF16 like the real one)."""
    torch.manual_seed(0)
    dit = MiniMaxH3DiT(num_layers=layers, token_refiner_num_layers=1, hidden_size=HIDDEN, num_attention_heads=2,
                       attention_head_dim=32, ffn_hidden_size=128, text_dim=32, time_embed_hidden_size=HIDDEN,
                       time_embed_dim=EMBED, adaln_out_features=6 * HIDDEN * 3, final_adaln_out_features=2 * HIDDEN)
    return dit.to(torch.bfloat16).eval()


def dense_modulation(dit: MiniMaxH3DiT, t: torch.Tensor) -> list[torch.Tensor]:
    """Each block's AdaLN output in float32 (the dense reference) for timesteps `t`."""
    reference: Any = dit
    x: torch.Tensor = torch.nn.functional.silu(sample_curve(reference.time_embedder, t))
    with torch.no_grad():
        return [x @ block.adaln_proj.linear.weight.float().T + block.adaln_proj.linear.bias.float() for block in reference.blocks]


def test_sample_curve_is_silu_of_the_float32_time_embedding() -> None:
    dit: MiniMaxH3DiT = tiny_dit()
    t: torch.Tensor = torch.tensor([0.0, 0.25, 1.0])
    curve: torch.Tensor = sample_curve(dit.time_embedder, t)
    expected: torch.Tensor = dit.time_embedder.float()(t, dtype=torch.float32)
    assert curve.dtype == torch.float32 and curve.shape == (3, EMBED)
    torch.testing.assert_close(curve, expected)


def test_choose_rank_takes_the_smallest_candidate_within_tolerance() -> None:
    dit: MiniMaxH3DiT = tiny_dit()
    choice = choose_rank(dit.time_embedder, candidates=(1, 2, EMBED), tolerance=1e-4)
    assert choice.rank == EMBED   # a random embedder's curve is not rank 1 or 2
    assert choice.error < 1e-4
    assert choice.basis.shape == (EMBED, EMBED) and choice.basis.dtype == torch.float32


def test_choose_rank_fails_loudly_when_no_candidate_fits() -> None:
    dit: MiniMaxH3DiT = tiny_dit()
    with pytest.raises(ValueError, match="rank"):
        choose_rank(dit.time_embedder, candidates=(1,), tolerance=1e-9)


def test_low_rank_linear_equals_the_projected_dense_linear() -> None:
    torch.manual_seed(1)
    linear: torch.nn.Linear = torch.nn.Linear(16, 40)
    basis: torch.Tensor = torch.linalg.qr(torch.randn(16, 4))[0]
    reduced: LowRankLinear = LowRankLinear.from_linear(linear, basis)
    x: torch.Tensor = torch.randn(5, 16)
    expected: torch.Tensor = linear(x @ basis @ basis.T)
    torch.testing.assert_close(reduced(x), expected, rtol=1e-5, atol=1e-5)
    assert reduced(x.to(torch.bfloat16)).dtype == torch.bfloat16


def test_reduce_adaln_keeps_the_modulation_and_the_class_and_drops_the_dense_weights() -> None:
    dit: Any = tiny_dit()
    t: torch.Tensor = torch.rand(200, generator=torch.Generator().manual_seed(2))
    reference: list[torch.Tensor] = dense_modulation(dit, t)
    before: int = sum(p.numel() for p in dit.parameters())
    report = reduce_adaln(dit, candidates=(EMBED,), tolerance=1e-4)
    assert type(dit).__name__ == "MiniMaxH3DiT"
    assert report.rank == EMBED and report.blocks == 3
    dense_params: int = 3 * (EMBED * 6 * HIDDEN * 3 + 6 * HIDDEN * 3)
    assert sum(p.numel() for p in dit.parameters()) == before - dense_params
    assert isinstance(dit.final_layer.adaln_proj.linear, torch.nn.Linear)   # the final layer stays dense
    x: torch.Tensor = torch.nn.functional.silu(sample_curve(dit.time_embedder, t))
    for block, dense in zip(dit.blocks, reference, strict=True):
        out: torch.Tensor = block.adaln_proj.linear(x)
        assert ((out - dense).norm(dim=1) / dense.norm(dim=1)).max() < 1e-5


def test_reduced_block_still_runs_its_adaln_forward() -> None:
    dit: Any = tiny_dit(1)
    reduce_adaln(dit, candidates=(EMBED,), tolerance=1e-4)
    t_emb: torch.Tensor = dit.time_embedder(torch.tensor([0.5, 1.0]), dtype=torch.bfloat16)
    parts: tuple[torch.Tensor, ...] = dit.blocks[0].adaln_proj(t_emb)
    assert len(parts) == 6 and parts[0].shape == (2 * 3, HIDDEN) and parts[0].dtype == torch.bfloat16
