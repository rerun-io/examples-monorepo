"""From the published files to models that run on a 32 GB card.

The transformer is prepared once per model (FL2VA, Ref2VA): attention and feed-forward in MXFP8, the AdaLN projections in
low rank. 66 GB become 20 GB, which serve every schedule and every LoRA.
"""

import json
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeAlias

import torch
from diffusers.loaders.lora_conversion_utils import _convert_non_diffusers_minimax_h3_lora_to_diffusers
from diffusers.loaders.single_file_utils import convert_minimax_h3_transformer_checkpoint_to_diffusers
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from jaxtyping import Float, Float32
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from serde import SerdeError, serde
from serde.json import from_json
from simplecv.catalog_layers import atomic_write
from torch import Tensor
from transformers import AutoConfig, Qwen3VLForConditionalGeneration
from trtkit.mxfp8 import Mxfp8Linear
from trtkit.streaming import stream_model

from minimax_h3.layers import Int8Embedding, LoraLinear, LowRankLinear, Nvfp4Linear

GPU: torch.device = torch.device("cuda")
Task: TypeAlias = Literal["fl2va", "ref2va"]
"""H3's two transformers: text and keyframes to video, and references to video. Everything else is shared."""
ADALN_RANK: int = 16
"""Directions that the embeddings of all times need; the error is 4e-6."""
MAX_ADALN_ERROR: float = 1e-4
"""The original's bf16 arithmetic is off by 2e-3."""
FORMAT: str = "minimax-h3 mxfp8 lowrank-adaln 1"
"""Written into every prepared file, with the task; a file with another line is made again."""
LoraPair: TypeAlias = tuple[Tensor, Tensor, float]
"""Down (rank, in), up (out, rank) and the scale of their product."""


@dataclass(frozen=True, slots=True)
class H3Files:
    """Where the weights are."""

    task: Task
    """Which transformer. Both have the same names and shapes, so a mix-up would only show as a bad video."""
    h3: Path
    """Snapshot of MiniMaxAI/MiniMax-H3 in diffusers' layout: ``vae``, processors, ``text_encoder`` (its config only)."""
    transformer: Path
    """Folder with the shards of one transformer, in diffusers' or in MiniMax's own names."""
    transformer_config: Path
    """``config.json`` of a transformer in diffusers' layout; it is the same for both."""
    prompt_encoder: Path
    """ComfyUI's NVFP4 file of H3's Qwen3-VL."""
    prepared: Path
    """The transformer that :func:`prepare_transformer` writes on the first run (20 GB; put it on a fast disk)."""


@dataclass(frozen=True, slots=True)
class Lora:
    """One LoRA file."""

    path: Path
    """In diffusers', MiniMax's or ComfyUI's names."""
    strength: float = 1.0
    """Factor on top of the file's own alpha / rank."""


def quantized(name: str) -> bool:
    """Whether the linear ``name`` of the transformer runs in 8 bits: attention and feed-forward of all blocks."""
    return (".attn." in name or ".ff." in name) and "norm" not in name


def diffusers_tensors(name: str, tensor: Tensor) -> dict[str, Tensor]:
    """One tensor of a transformer file under diffusers' names; MiniMax's fused ones become several.

    MiniMax's own shards hold q, k and v interleaved head by head. ComfyUI's single files hold them one after the other, under
    the same names and shapes, so a wrong choice loads without an error.
    """
    if name.startswith("transformer_blocks.") or "refiner_blocks." in name:
        return {name: tensor}
    return convert_minimax_h3_transformer_checkpoint_to_diffusers(
        {name: tensor}, {"num_attention_heads": 56, "attention_head_dim": 128}, qkv_layout="interleaved"
    )


def read_lora(lora: Lora) -> dict[str, LoraPair]:
    """The pairs of a LoRA by the diffusers name of their layer.

    Raises:
        ValueError: If the file has an alpha of its own and one per layer, or tensors that belong to no pair.
    """
    with safe_open(lora.path, framework="pt") as file:
        alpha: str | None = (file.metadata() or {}).get("alpha")
        tensors: dict[str, Tensor] = {name: file.get_tensor(name) for name in file.keys()}  # noqa: SIM118 (not a dict)
    if alpha is not None and any(name.endswith(".alpha") for name in tensors):
        raise ValueError(f"{lora.path} has an alpha for the file and one per layer; which one counts is not known")
    if not any("transformer_blocks." in name or "refiner_blocks." in name for name in tensors):
        tensors = _convert_non_diffusers_minimax_h3_lora_to_diffusers(tensors)
    tensors = {name.removeprefix("transformer.").replace(".default.", "."): tensor for name, tensor in tensors.items()}
    pairs: dict[str, LoraPair] = {}
    for name in [name for name in tensors if name.endswith(".lora_A.weight")]:
        layer: str = name.removesuffix(".lora_A.weight")
        down, up = tensors.pop(name), tensors.pop(f"{layer}.lora_B.weight")
        pairs[layer] = (down, up, lora.strength * (1.0 if alpha is None else float(alpha) / down.shape[0]))
    if tensors:
        raise ValueError(f"{lora.path} has {len(tensors)} tensors that are no LoRA pair, for example {next(iter(tensors))}")
    return pairs


def attach_loras(model: torch.nn.Module, loras: list[Lora]) -> None:
    """Put LoRAs beside the 8-bit layers of a loaded transformer.

    Raises:
        ValueError: If a LoRA changes a layer that is not 8-bit; without it the LoRA would be a different one.
    """
    pairs: dict[str, list[LoraPair]] = {}
    for lora in loras:
        for name, pair in read_lora(lora).items():
            if not isinstance(model.get_submodule(name), Mxfp8Linear):
                raise ValueError(f"{lora.path} changes {name}, which takes no LoRA here")
            pairs.setdefault(name, []).append(pair)
    for name, layer_pairs in pairs.items():
        layer: Any = model.get_submodule(name)
        model.set_submodule(name, LoraLinear(layer, layer_pairs))


def time_basis(embed: Callable[[Float32[Tensor, "k"]], Float[Tensor, "k d"]], rank: int = ADALN_RANK) -> Float32[Tensor, "d r"]:
    """The directions that hold the embeddings of all times from 0 to 1.

    Raises:
        ValueError: If ``rank`` directions do not hold them.
    """
    curve: Float32[Tensor, "k d"] = embed(torch.linspace(0.0, 1.0, 1025)).float()
    basis: Float32[Tensor, "d r"] = torch.linalg.svd(curve, full_matrices=False).Vh[:rank].T.contiguous()
    between: Float32[Tensor, "m d"] = embed(torch.linspace(0.0003, 0.9997, 777)).float()
    error: float = float(((between - between @ basis @ basis.T).norm(dim=1) / between.norm(dim=1)).max())
    if error > MAX_ADALN_ERROR:
        raise ValueError(f"{rank} directions leave an error of {error:.1e} in the embedding of time")
    return basis


@serde
@dataclass(frozen=True, slots=True)
class WeightIndex:
    """The part of a safetensors index that we read."""

    weight_map: dict[str, str]
    """File of each tensor."""


def read_weight_map(folder: Path) -> dict[str, str]:
    """Which file of a folder holds which tensor.

    Raises:
        ValueError: If the folder has no safetensors index, or a broken one.
    """
    indices: list[Path] = sorted(folder.glob("*.safetensors.index.json"))
    if len(indices) != 1:
        raise ValueError(f"{folder} has {len(indices)} safetensors indices, not one")
    try:
        return from_json(WeightIndex, indices[0].read_text()).weight_map
    except (SerdeError, json.JSONDecodeError) as error:
        raise ValueError(f"{indices[0]} is not a safetensors index: {error}") from error


@torch.no_grad()
def prepare_transformer(files: H3Files) -> None:
    """Quantize, reduce the AdaLN projections, and write the result to ``files.prepared``. Needs 3 GB of GPU memory."""
    config: dict[str, Any] = json.loads(files.transformer_config.read_text())
    shard_of: dict[str, str] = read_weight_map(files.transformer)
    prepared: dict[str, Tensor] = {}
    projections: dict[str, dict[str, Tensor]] = {}
    basis: Float32[Tensor, "d r"] | None = None

    def reduce(name: str) -> None:
        """Turn the AdaLN projection ``name`` into its small form, once all it needs has been read."""
        if basis is not None and len(projections[name]) == 2:
            parts: dict[str, Tensor] = projections.pop(name)
            small: LowRankLinear = LowRankLinear.of(parts["weight"], parts["bias"], basis)
            prepared.update({f"{name}.{part}": tensor.cpu() for part, tensor in small.state_dict().items()})

    # The time path first: the small AdaLN needs it.
    names: list[str] = sorted(shard_of, key=lambda name: not name.startswith("time_embedder."))
    embedder: dict[str, Tensor] = {}
    with ExitStack() as files_open:
        shards: dict[str, Any] = {
            name: files_open.enter_context(safe_open(files.transformer / name, framework="pt", device="cuda")) for name in set(shard_of.values())
        }
        for source in names:
            for name, tensor in diffusers_tensors(source, shards[shard_of[source]].get_tensor(source)).items():
                layer, _, part = name.rpartition(".")
                if layer.endswith("adaln_proj.linear"):
                    projections.setdefault(layer, {})[part] = tensor
                    reduce(layer)
                elif part == "weight" and quantized(layer):
                    eight_bit: Mxfp8Linear = Mxfp8Linear(tensor, None)
                    prepared |= {f"{layer}.{key}": value.cpu() for key, value in eight_bit.state_dict().items()}
                else:
                    prepared[name] = tensor.cpu()
                if layer.startswith("time_embedder."):
                    embedder[name.removeprefix("time_embedder.")] = tensor.float()
                    if len(embedder) == 4:
                        basis = time_basis(embedding_of_time(config, embedder)).to(GPU)
    if projections:
        raise ValueError(f"{files.transformer} is not complete: {len(projections)} AdaLN projections have no weight or no bias")
    files.prepared.parent.mkdir(parents=True, exist_ok=True)
    with atomic_write(files.prepared) as partial:  # its own name: an app and a CLI can both be here
        save_file({name: tensor.contiguous() for name, tensor in prepared.items()}, partial, metadata={"made_by": f"{FORMAT} {files.task}"})


def embedding_of_time(config: dict[str, Any], weights: dict[str, Tensor]) -> Callable[[Float32[Tensor, "k"]], Float[Tensor, "k d"]]:
    """What the AdaLN projections of a transformer see for a time."""
    with torch.device("meta"):
        path: Any = MiniMaxH3Transformer3DModel.from_config(config, num_layers=0, num_refiner_layers=0)
    path.time_embedder.load_state_dict({name: tensor.to(GPU) for name, tensor in weights.items()}, assign=True)
    return lambda times: torch.nn.functional.silu(path.time_embedder(path.time_proj(times.to(GPU)))).cpu()


def transformer_shell(config: dict[str, Any]) -> MiniMaxH3Transformer3DModel:
    """The prepared transformer without its weights (on the meta device)."""
    with torch.device("meta"):
        model: Any = MiniMaxH3Transformer3DModel.from_config(config)
        for name, module in list(model.named_modules()):
            if isinstance(module, torch.nn.Linear) and quantized(name):
                model.set_submodule(name, Mxfp8Linear(module.weight, None))
        for block in model.transformer_blocks:
            linear: torch.nn.Linear = block.adaln_proj.linear
            block.adaln_proj.linear = LowRankLinear(
                torch.empty(linear.in_features, ADALN_RANK), torch.empty(linear.out_features, ADALN_RANK), torch.empty(linear.out_features)
            )
    # The only values that no file holds.
    model.rope = type(model.rope)(config["rope_freq_dim"], config["rope_theta"])
    return model


def is_prepared(files: H3Files) -> bool:
    """Whether ``files.prepared`` is this transformer, in the form that this version of the code can load."""
    if not files.prepared.is_file():
        return False
    with safe_open(files.prepared, framework="pt") as file:
        return (file.metadata() or {}).get("made_by") == f"{FORMAT} {files.task}"


def load_transformer(files: H3Files, loras: list[Lora]) -> MiniMaxH3Transformer3DModel:
    """The transformer in RAM, with its LoRAs; its blocks go to the GPU one at a time. The first call prepares the file."""
    if not is_prepared(files):
        prepare_transformer(files)
        torch.cuda.empty_cache()
    model: MiniMaxH3Transformer3DModel = transformer_shell(json.loads(files.transformer_config.read_text()))
    model.load_state_dict(load_file(files.prepared), strict=True, assign=True)
    attach_loras(model, loras)
    stream_model(model, model.transformer_blocks)
    return model.eval().requires_grad_(False)


def load_prompt_encoder(files: H3Files) -> Qwen3VLForConditionalGeneration:
    """H3's Qwen3-VL in RAM; its layers go to the GPU one at a time.

    H3 reads the hidden state after layer 50, before the final norm, and the file ends there.
    """
    config: Any = AutoConfig.from_pretrained(files.h3 / "text_encoder")
    config.text_config.num_hidden_layers = 50
    with torch.device("meta"):
        model: Qwen3VLForConditionalGeneration = Qwen3VLForConditionalGeneration._from_config(config, dtype=torch.bfloat16)
        language: Any = model.model.language_model
        for name, module in list(language.layers.named_modules()):
            if isinstance(module, torch.nn.Linear):
                language.layers.set_submodule(name, Nvfp4Linear(module.in_features, module.out_features, name.endswith(("down_proj", "o_proj"))))
        language.embed_tokens = Int8Embedding(config.text_config.vocab_size, config.text_config.hidden_size)
        language.norm = torch.nn.Identity()
        model.lm_head = torch.nn.Identity()
    visual: Any = model.model.visual
    for owner in (language, visual):  # rotary frequencies, which no file holds
        for name, module in list(owner.named_children()):
            if "rotary" in name:
                setattr(owner, name, type(module)(module.config))
    weights: dict[str, Tensor] = {
        (f"model.language_model.{name.removeprefix('model.')}" if name.startswith("model.") else f"model.{name}"): tensor
        for name, tensor in load_file(files.prompt_encoder).items()
        if not name.endswith("comfy_quant")
    }
    model.load_state_dict(weights, strict=True, assign=True)
    del weights  # the lines below move the tensors to pinned memory
    config.text_config.num_hidden_layers = 51  # diffusers takes hidden state 50 only from a deeper model
    stream_model(language, language.layers)
    stream_model(visual, visual.blocks)
    return model.eval().requires_grad_(False)
