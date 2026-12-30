"""Loading: names and row orders of MiniMax's own files, LoRAs beside 8-bit weights, one AdaLN for every time."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from trtkit.mxfp8 import Mxfp8Linear

from minimax_h3 import weights
from minimax_h3.layers import LoraLinear, LowRankLinear
from minimax_h3.weights import FORMAT, H3Files, Lora, diffusers_tensors, is_prepared, prepare_transformer, read_lora, time_basis


def test_minimax_attention_weights_are_split_per_head() -> None:
    """MiniMax stores q, k and v head after head, not one after the other. Both ways load; only one is right."""
    heads, size, width = 56, 128, 8
    order: torch.Tensor = torch.arange(heads * 3 * size, dtype=torch.float32)[:, None].expand(-1, width).contiguous()
    named: dict[str, torch.Tensor] = diffusers_tensors("blocks.3.attn.qkv_proj.weight", order)
    assert set(named) == {f"transformer_blocks.3.attn.to_{part}.weight" for part in "qkv"}
    assert named["transformer_blocks.3.attn.to_k.weight"][[0, 127, 128], 0].tolist() == [128.0, 255.0, 512.0]


def test_minimax_feed_forward_halves_swap() -> None:
    weight: torch.Tensor = torch.arange(6.0)[:, None]
    assert diffusers_tensors("token_refiner.blocks.1.mlp.fc1.weight", weight)["token_refiner.refiner_blocks.1.ff.net.0.proj.weight"][:, 0].tolist() == [
        3.0, 4.0, 5.0, 0.0, 1.0, 2.0,
    ]  # fmt: skip


def test_a_diffusers_name_stays() -> None:
    weight: torch.Tensor = torch.ones(2, 2)
    assert diffusers_tensors("transformer_blocks.0.attn.to_q.weight", weight)["transformer_blocks.0.attn.to_q.weight"] is weight


def test_the_position_table_is_not_a_weight() -> None:
    assert diffusers_tensors("rope.inv_freq", torch.ones(16)) == {}


def test_a_lora_beside_the_weight_adds_its_product() -> None:
    generator: torch.Generator = torch.Generator().manual_seed(0)
    base: Mxfp8Linear = Mxfp8Linear(torch.randn(64, 128, generator=generator), None)
    down, up = torch.randn(4, 128, generator=generator), torch.randn(64, 4, generator=generator)
    x: torch.Tensor = torch.randn(3, 128, generator=generator).to(torch.bfloat16)
    layer: LoraLinear = LoraLinear(base, [(down, up, 0.5)])
    assert torch.allclose(layer(x).float() - base(x).float(), 0.5 * x.float() @ down.T @ up.T, atol=0.5)
    layer.active = False
    assert torch.equal(layer(x), base(x))
    # two LoRAs: the sum of both
    both: LoraLinear = LoraLinear(base, [(down, up, 0.5), (down, up, -0.5)])
    assert torch.allclose(both(x).float(), base(x).float(), atol=0.3)


def test_the_low_rank_adaln_repeats_the_full_one_at_any_time() -> None:
    generator: torch.Generator = torch.Generator().manual_seed(0)

    def embed(times: torch.Tensor) -> torch.Tensor:  # smooth in time, as H3's is
        frequencies: torch.Tensor = torch.exp(-torch.arange(32) / 6.0)
        return torch.cat([torch.sin(3 * times[:, None] * frequencies), torch.cos(3 * times[:, None] * frequencies)], dim=1)

    basis: torch.Tensor = time_basis(embed, rank=16)
    linear: torch.nn.Linear = torch.nn.Linear(64, 100)
    small: LowRankLinear = LowRankLinear.of(linear.weight.detach(), linear.bias.detach(), basis)
    times: torch.Tensor = torch.rand(50, generator=generator)
    with torch.no_grad():
        full: torch.Tensor = linear(embed(times))
        assert (small(embed(times)).float() - full).norm() / full.norm() < 5e-3  # bf16 out


@pytest.mark.parametrize(("alpha", "scale"), [(None, 1.0), ("8", 2.0)])
def test_a_lora_file_gives_each_layer_its_pair(tmp_path: Path, alpha: str | None, scale: float) -> None:
    path: Path = tmp_path / "lora.safetensors"
    prefix: str = "transformer_blocks.0.attn.to_out.0"
    save_file(
        {f"{prefix}.lora_A.default.weight": torch.ones(4, 8), f"{prefix}.lora_B.default.weight": torch.ones(16, 4)},
        path,
        metadata=None if alpha is None else {"alpha": alpha},
    )
    pairs = read_lora(Lora(path))
    assert list(pairs) == [prefix]
    assert pairs[prefix][2] == scale


def test_a_lora_with_minimax_names_covers_split_layers(tmp_path: Path) -> None:
    """The person remover's names: q, k and v one after the other, and the feed-forward halves in MiniMax's order."""
    path: Path = tmp_path / "lora.safetensors"
    up: torch.Tensor = torch.arange(12.0)[:, None]
    names: dict[str, torch.Tensor] = {}
    for layer in ("attn.qkv_proj", "mlp.fc1"):
        names |= {f"diffusion_model.blocks.7.{layer}.lora_A.weight": torch.ones(1, 8), f"diffusion_model.blocks.7.{layer}.lora_B.weight": up.clone()}
    save_file(names, path)
    pairs = read_lora(Lora(path, strength=0.5))
    block: str = "transformer_blocks.7"
    assert set(pairs) == {f"{block}.attn.to_q", f"{block}.attn.to_k", f"{block}.attn.to_v", f"{block}.ff.net.0.proj"}
    assert pairs[f"{block}.attn.to_k"][1][:, 0].tolist() == [4.0, 5.0, 6.0, 7.0]
    assert pairs[f"{block}.ff.net.0.proj"][1][:, 0].tolist() == [6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert pairs[f"{block}.attn.to_q"][2] == 0.5


def test_a_lora_with_two_kinds_of_alpha_is_refused(tmp_path: Path) -> None:
    path: Path = tmp_path / "lora.safetensors"
    layer: str = "blocks.0.attn.qkv_proj"
    save_file({f"{layer}.lora_down.weight": torch.ones(4, 8), f"{layer}.lora_up.weight": torch.ones(21504, 4), f"{layer}.alpha": torch.tensor(2.0)}, path, metadata={"alpha": "2"})
    with pytest.raises(ValueError, match="alpha"):
        read_lora(Lora(path))


def test_the_other_transformer_is_not_taken_for_this_one(tmp_path: Path) -> None:
    prepared: Path = tmp_path / "prepared.safetensors"
    files: H3Files = H3Files("fl2va", tmp_path, tmp_path, tmp_path, tmp_path, prepared)
    assert not is_prepared(files)
    for task, expected in (("ref2va", False), ("fl2va", True)):
        save_file({"a": torch.ones(1)}, prepared, metadata={"made_by": f"{FORMAT} {task}"})
        assert is_prepared(files) is expected


def test_too_few_directions_are_an_error() -> None:
    with pytest.raises(ValueError, match="directions leave an error"):
        time_basis(lambda times: torch.sin(times[:, None] * torch.arange(1, 65) * 3), rank=4)


def test_a_file_that_cannot_be_read_leaves_no_other_file_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    still_open: set[str] = set()

    class Shard:
        def __init__(self, path: Path, **_options: str) -> None:
            self.name: str = path.name
            still_open.add(self.name)

        def __enter__(self) -> "Shard":
            return self

        def __exit__(self, *_error: object) -> None:
            still_open.discard(self.name)

        def get_tensor(self, _name: str) -> torch.Tensor:
            assert still_open == {"1.safetensors", "2.safetensors"}
            raise OSError("the share is gone")

    monkeypatch.setattr(weights, "safe_open", Shard)
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a.weight": "1.safetensors", "b.weight": "2.safetensors"}}))
    with pytest.raises(OSError, match="share"):
        prepare_transformer(H3Files("fl2va", tmp_path, tmp_path, tmp_path / "config.json", tmp_path, tmp_path / "prepared.safetensors"))
    assert not still_open
