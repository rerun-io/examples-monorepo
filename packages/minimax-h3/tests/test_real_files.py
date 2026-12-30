"""MiniMax's own FL2VA shards against the published Ref2VA in diffusers' names: the two models are near copies of each other."""

import json
import struct
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from minimax_h3.download import FL2V_TURBO, h3_files, lora_path
from minimax_h3.weights import Lora, diffusers_tensors, quantized, read_lora, read_weight_map

pytestmark = pytest.mark.integration
DTYPES: dict[str, torch.dtype] = {"F32": torch.float32, "BF16": torch.bfloat16}


def shells(folder: Path) -> dict[str, torch.Tensor]:
    """Every tensor of a transformer, without its values."""
    if not folder.is_dir():
        pytest.skip(f"needs {folder.name} below $H3_MODELS")
    tensors: dict[str, torch.Tensor] = {}
    for path in sorted(folder.glob("*.safetensors")):
        with path.open("rb") as file:
            header = json.loads(file.read(struct.unpack("<Q", file.read(8))[0]))
        header.pop("__metadata__", None)
        tensors |= {name: torch.empty(entry["shape"], dtype=DTYPES[entry["dtype"]], device="meta") for name, entry in header.items()}
    return tensors


def test_minimax_names_become_exactly_diffusers_names() -> None:
    ours: dict[str, torch.Tensor] = {}
    for name, tensor in shells(h3_files("fl2va").transformer).items():
        ours |= diffusers_tensors(name, tensor)
    theirs: dict[str, torch.Tensor] = shells(h3_files("ref2va").transformer)
    assert {name: (tensor.shape, tensor.dtype) for name, tensor in ours.items()} == {name: (tensor.shape, tensor.dtype) for name, tensor in theirs.items()}


@pytest.mark.parametrize("layer", ["attn.qkv_proj", "mlp.fc1"])
def test_the_rows_are_in_the_right_order(layer: str) -> None:
    """A wrong order has the same names and shapes; only the values show it."""
    folders: tuple[Path, Path] = (h3_files("fl2va").transformer, h3_files("ref2va").transformer)
    for folder in folders:
        shells(folder)  # skips without the files

    def read(folder: Path, name: str) -> torch.Tensor:
        with safe_open(folder / read_weight_map(folder)[name], framework="pt") as file:
            return file.get_tensor(name)

    name: str = f"blocks.25.{layer}.weight"
    for ours_name, ours in diffusers_tensors(name, read(folders[0], name)).items():
        theirs: torch.Tensor = read(folders[1], ours_name)
        rows: torch.Tensor = torch.arange(0, len(ours), 97)  # a few from every head
        assert torch.nn.functional.cosine_similarity(ours[rows].double(), theirs[rows].double()).min() > 0.98


def test_the_few_step_lora_changes_only_8_bit_layers() -> None:
    path: Path = lora_path(FL2V_TURBO)
    if not path.is_file():
        pytest.skip(f"needs {path.name} below $H3_MODELS")
    pairs = read_lora(Lora(path))
    assert len(pairs) == 312 and all(quantized(name) for name in pairs)
    assert {scale for _, _, scale in pairs.values()} == {8 / 128}
