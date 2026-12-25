"""Marigold V2's transformer blocks as one TensorRT engine: export, quantization plan, build and runtime.

The engine takes the LoRA adapter as inputs and any photo size, so one engine serves all four outputs. The layers around
the blocks and the VAE stay in PyTorch. :func:`ensure_marigold_v2_engine` builds it once per machine, after a check that the
machine can.

Precision, all from the 4-bit NF4 weights the adapters were trained on: FP8 weights by output channel, FP8 inputs with
fixed scales from ``marigold_v2_ranges.rrd``, and FP8 attention except in the first blocks, where it costs accuracy.
Another precision is another :func:`precision_plan` over the same export.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, TypeAlias
from unittest.mock import patch

import onnx
import torch
from jaxtyping import Complex64, Float, Float32
from torch import Tensor
from trtkit.artifacts import build_once
from trtkit.calibration_rrd import CalibrationRecording, range_tables, read_calibration_rrd, write_calibration_rrd
from trtkit.onnx_export import DynamicDim, export_onnx
from trtkit.onnx_qdq import LINEAR_INPUT_HEADROOM, Fp8Attention, Fp8Linear, KeepPrecision, QdqPlan, quantize_qdq, save_with_external_data
from trtkit.trt_builder import InputShapeProfile, TrtBuildConfig, build_engine, cached_engine_path

from monopriors.models.marigold_v2 import BASE_REPO_ID, BASE_REVISION, AdaptedLinear, BlockRuntime, MarigoldV2, dense_weight

RANGES_PATH: Path = Path(__file__).with_name("marigold_v2_ranges.rrd")
"""The committed activation ranges (layout: ``trtkit.calibration_rrd``)."""
CALIBRATION_MODEL: str = "marigold-v2-0"
"""Model name and recording id of the ranges."""
UNQUANTIZED_ATTENTION_BLOCKS: int = 20
"""The first blocks keep attention in bfloat16. With FP8 there too, depth on ETH3D was 0.11 points worse (3.39 to 3.50 %)."""
TOKENS: tuple[int, int, int] = (16, 6912, 9216)
"""Fewest, usual and most image tokens, one per 16x16 pixels: 64x64, 1152x1536 and 1536x1536."""
PROMPT_TOKENS: tuple[int, int, int] = (16, 338, 512)
MAIN_INPUTS: tuple[str, ...] = ("image", "prompt", "image_cos", "image_sin", "prompt_cos", "prompt_sin")
BuildStep: TypeAlias = Literal["export", "quantize", "build"]
OUTPUTS: tuple[str, str] = ("image_out", "prompt_out")
EXPORT_VERSION: int = 1
"""Part of the engine's name: raise it when the exported graph or :func:`precision_plan` changes in code."""
BUILD_RAM_GIB: float = 70.0
"""Quantizing the export needs 64 GiB, more than the other steps."""
BUILD_DISK_GIB: float = 55.0
"""The export (28 GB), its quantized copy (14 GB) and the engine (14 GB); only the engine stays."""
BUILD_GPU_GIB: float = 24.0
OTHER_BACKEND: str = "Choose backend='torch' (PyTorch) instead: it needs no engine."


@dataclass(frozen=True, slots=True)
class ActivationRanges:
    """Largest magnitudes measured in the blocks over the calibration photos."""

    input_amax: dict[str, float]
    """By linear layer, e.g. ``0.attn.to_q``."""
    attention_amax: dict[str, float]
    """Query, key and value after normalization and RoPE, e.g. ``0.attn.q``."""


def write_ranges(ranges: ActivationRanges, photos: list[str], path: Path = RANGES_PATH) -> None:
    """Save measured ranges with the names of the photos they come from."""
    tables: dict[str, Any] = dict(range_tables(ranges.input_amax, ranges.attention_amax))
    tables["/split/calibration"] = {"source": photos, "index": list(range(len(photos)))}
    write_calibration_rrd(path, CalibrationRecording({"model": CALIBRATION_MODEL, "n_photos": len(photos)}, tables))


def load_ranges(path: Path = RANGES_PATH) -> ActivationRanges:
    """Read the ranges the engine's scales come from."""
    recording: CalibrationRecording = read_calibration_rrd(path, CALIBRATION_MODEL)
    return ActivationRanges(input_amax=recording.ranges("input_amax"), attention_amax=recording.ranges("attention_amax"))


def block_adapters(blocks: torch.nn.ModuleList) -> dict[str, Tensor]:
    """The adapter parameters of the blocks by engine input, in graph order."""
    layers: list[tuple[str, AdaptedLinear]] = [(name, module) for name, module in blocks.named_modules() if isinstance(module, AdaptedLinear)]
    return {f"{name}.{side}": linear.weight for name, layer in layers for side, linear in (("down", layer.down), ("up", layer.up))}


def _rotate(
    x: Float[Tensor, "b n heads c"], tables: tuple[Float32[Tensor, "1 n 1 c2"], Float32[Tensor, "1 n 1 c2"]], **_: Any
) -> Float[Tensor, "b n heads c"]:
    """diffusers' rotary embedding in real numbers: ONNX has no complex product."""
    pairs: Float32[Tensor, "b n heads c2 2"] = x.float().reshape(*x.shape[:-1], -1, 2)
    cos, sin = tables
    real: Float32[Tensor, "b n heads c2"] = pairs[..., 0] * cos - pairs[..., 1] * sin
    imaginary: Float32[Tensor, "b n heads c2"] = pairs[..., 0] * sin + pairs[..., 1] * cos
    return torch.stack((real, imaginary), dim=-1).flatten(3).to(x.dtype)


def _tables(rotation: Complex64[Tensor, "n c2"]) -> tuple[Float32[Tensor, "1 n 1 c2"], Float32[Tensor, "1 n 1 c2"]]:
    return rotation.real[None, :, None].contiguous(), rotation.imag[None, :, None].contiguous()


class _LayerWithAdapterInputs(torch.nn.Module):
    """A linear layer that reads its adapter from ``adapter``, which the exported forward fills from the graph's inputs."""

    def __init__(self, weight: Float[Tensor, "out in"], bias: Float[Tensor, "out"]) -> None:
        super().__init__()
        with torch.device("meta"):
            self.base: torch.nn.Linear = torch.nn.Linear(weight.shape[1], weight.shape[0])
        self.base.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.base.bias = torch.nn.Parameter(bias, requires_grad=False)
        self.adapter: tuple[Tensor, Tensor] | None = None

    def forward(self, x: Float[Tensor, "b n in"]) -> Float[Tensor, "b n out"]:
        assert self.adapter is not None
        down, up = self.adapter
        return self.base(x) + torch.matmul(torch.matmul(x, down.t()), up.t())


class BlocksForExport(torch.nn.Module):
    """The transformer blocks in bfloat16 on the CPU, with everything that changes between calls as an input."""

    def __init__(self, blocks: torch.nn.ModuleList) -> None:
        """Copy the weights out of a loaded model's blocks, which stay as they are."""
        super().__init__()

        def copied(module: torch.nn.Module) -> torch.nn.Module:
            if isinstance(module, AdaptedLinear):
                base: Any = module.base
                return _LayerWithAdapterInputs(dense_weight(base).cpu(), base.bias.to("cpu", torch.bfloat16, copy=True))
            clone: torch.nn.Module = copy.copy(module)
            clone._modules = {name: None if child is None else copied(child) for name, child in module._modules.items()}
            clone._parameters = {
                name: None if value is None else torch.nn.Parameter(value.to("cpu", torch.bfloat16, copy=True), requires_grad=False)
                for name, value in module._parameters.items()
            }
            clone._buffers = {name: None if value is None else value.to("cpu", torch.bfloat16, copy=True) for name, value in module._buffers.items()}
            return clone

        self.blocks: torch.nn.Module = copied(blocks)
        self.layers: dict[str, _LayerWithAdapterInputs] = {
            name: module for name, module in self.blocks.named_modules() if isinstance(module, _LayerWithAdapterInputs)
        }

    def forward(self, *inputs: Tensor) -> tuple[Float[Tensor, "1 n dim"], Float[Tensor, "1 l dim"]]:
        """``MAIN_INPUTS``, then the adapters in the order of :func:`block_adapters`."""
        image, prompt, image_cos, image_sin, prompt_cos, prompt_sin, *adapter = inputs
        for index, layer in enumerate(self.layers.values()):
            layer.adapter = (adapter[2 * index], adapter[2 * index + 1])
        with patch("diffusers.models.transformers.transformer_qwenimage.apply_rotary_emb_qwen", _rotate):
            for block in self.blocks.children():
                prompt, image = block(
                    hidden_states=image,
                    encoder_hidden_states=prompt,
                    encoder_hidden_states_mask=None,
                    temb=None,  # the modulation is constant
                    image_rotary_emb=((image_cos, image_sin), (prompt_cos, prompt_sin)),
                )
        return image, prompt


def export_blocks(blocks: torch.nn.ModuleList, path: Path) -> None:
    """Export the blocks of a loaded model to ONNX in bfloat16."""
    module: BlocksForExport = BlocksForExport(blocks)
    first: Any = next(iter(module.layers.values()))
    dim: int = first.base.in_features
    attention: Any = blocks[0].attn
    rotation: int = attention.inner_dim // attention.heads // 2
    n_image, n_prompt = 64, 32
    example: list[Tensor] = [torch.zeros(1, n, dim, dtype=torch.bfloat16) for n in (n_image, n_prompt)]
    example += [torch.zeros(1, n, 1, rotation) for n in (n_image, n_image, n_prompt, n_prompt)]
    adapters: dict[str, Tensor] = block_adapters(blocks)
    example += [torch.zeros(adapter.shape, dtype=torch.bfloat16) for adapter in adapters.values()]
    tokens: DynamicDim = DynamicDim("n_image", TOKENS[0], TOKENS[2])
    prompt_tokens: DynamicDim = DynamicDim("n_prompt", PROMPT_TOKENS[0], PROMPT_TOKENS[2])
    export_onnx(
        _with_named_arguments(module, len(example)),
        tuple(example),
        path,
        input_names=[*MAIN_INPUTS, *adapters],
        output_names=list(OUTPUTS),
        opset_version=23,
        dynamic_dims={name: {1: tokens if name.startswith("image") else prompt_tokens} for name in MAIN_INPUTS},
        keep_weights=True,
    )


def _with_named_arguments(module: torch.nn.Module, n: int) -> torch.nn.Module:
    """``torch.export`` matches dynamic shapes to a signature, which ``*inputs`` does not have."""
    names: str = ", ".join(f"input_{index}" for index in range(n))
    scope: dict[str, Any] = {}
    exec(f"def forward(self, {names}): return self.inner({names})", scope)
    wrapper: torch.nn.Module = type("NamedArguments", (torch.nn.Module,), {"forward": scope["forward"]})()
    wrapper.add_module("inner", module)
    return wrapper.eval()


def precision_plan(ranges: ActivationRanges, unquantized_attention_blocks: int = UNQUANTIZED_ATTENTION_BLOCKS) -> QdqPlan:
    """FP8 for every linear layer of the blocks, and for the attention of the later blocks."""
    def attention(block: int) -> Fp8Attention:
        query, key, value = (LINEAR_INPUT_HEADROOM * ranges.attention_amax[f"{block}.attn.{name}"] for name in ("q", "k", "v"))
        return Fp8Attention(f"blocks.{block}.attn", (query, key, value))

    return QdqPlan(
        # The exported module path: NamedArguments.inner, then BlocksForExport.blocks.
        modules={f"blocks.{name}.base": Fp8Linear(LINEAR_INPUT_HEADROOM * amax) for name, amax in ranges.input_amax.items()},
        attention=tuple(
            KeepPrecision() if block < unquantized_attention_blocks else attention(block) for block in range(len(ranges.attention_amax) // 3)
        ),
    )


def build_config() -> TrtBuildConfig:
    """How the engine is built; part of its cache key."""
    def profile(name: str) -> InputShapeProfile:
        bounds: tuple[int, int, int] = TOKENS if name.startswith("image") else PROMPT_TOKENS
        shapes: list[tuple[int, ...]] = [(1, n, 1, 64) if "_" in name else (1, n, 3072) for n in bounds]
        return InputShapeProfile(name, *shapes)

    return TrtBuildConfig(max_batch_size=1, opt_batch_size=1, fp8_attention=True, shape_profiles=tuple(profile(name) for name in MAIN_INPUTS))


def source_sha256() -> str:
    """Digest of what goes into the export. It stands for the export's bytes, so that those need not stay on disk."""
    source: list[Any] = [EXPORT_VERSION, BASE_REPO_ID, BASE_REVISION, LINEAR_INPUT_HEADROOM, UNQUANTIZED_ATTENTION_BLOCKS, asdict(load_ranges())]
    return hashlib.sha256(json.dumps(source).encode()).hexdigest()


def engine_path() -> Path:
    """Where this machine's engine belongs. The name changes with the weights, the ranges, TensorRT and the GPU."""
    return cached_engine_path(Path("marigold_v2_blocks.onnx"), build_config(), onnx_sha256=source_sha256())


def check_machine() -> None:
    """Check that the engine can run here.

    Raises:
        RuntimeError: If TensorRT or a fitting GPU is missing; the message names the other backend.
    """
    if importlib.util.find_spec("tensorrt") is None:
        raise RuntimeError(f"Marigold V2: TensorRT is not installed. {OTHER_BACKEND}")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        raise RuntimeError(f"Marigold V2: the TensorRT engine needs a GPU with FP8 (RTX 40 series or newer). {OTHER_BACKEND}")


def check_build_resources(directory: Path) -> None:
    """Check that the engine can be built now.

    Raises:
        RuntimeError: If host RAM, disk or GPU memory is short; the message lists all that is and names the other backend.
    """
    parent: Path = next(path for path in (directory, *directory.parents) if path.exists())
    free: dict[str, tuple[float, float]] = {
        "host RAM": (_available_ram_gib(), BUILD_RAM_GIB),
        f"disk in {directory}": (shutil.disk_usage(parent).free / 2**30, BUILD_DISK_GIB),
        "GPU memory": (torch.cuda.mem_get_info()[0] / 2**30, BUILD_GPU_GIB),
    }
    short: list[str] = [f"{name}: {has:.0f} GiB free, {needs:.0f} needed" for name, (has, needs) in free.items() if has < needs]
    if short:
        raise RuntimeError(f"Marigold V2: its TensorRT engine is not built yet, and this machine cannot build it now ({'; '.join(short)}). {OTHER_BACKEND}")


def _available_ram_gib() -> float:
    lines: list[str] = Path("/proc/meminfo").read_text().splitlines()
    return next(int(line.split()[1]) for line in lines if line.startswith("MemAvailable:")) / 2**20


def ensure_marigold_v2_engine() -> Path:
    """The engine of this machine; the first call builds it, which takes about 10 minutes.

    Raises:
        RuntimeError: If this machine cannot run or build it.
    """
    check_machine()
    engine: Path = engine_path()
    return build_once(engine, lambda: _build(engine))


def _build(engine: Path) -> None:
    """Export, quantize and build, each in a process of its own: the exporter never gives its 28 GB of weights back."""
    check_build_resources(engine.parent)
    print(
        "Marigold V2: building its TensorRT engine, once on this machine. This takes about 10 minutes, the GPU, up to "
        f"{BUILD_RAM_GIB:.0f} GiB of host RAM and {BUILD_DISK_GIB:.0f} GiB of disk, of which 13 stay in use: {engine}\n"
        "To use Marigold V2 without it, stop this and choose backend='torch'.",
        flush=True,
    )
    engine.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".marigold-v2-", dir=engine.parent) as directory:
        exported, quantized = Path(directory) / "exported.onnx", Path(directory) / "quantized.onnx"
        steps: tuple[tuple[str, BuildStep, Path, Path], ...] = (
            ("exporting the transformer blocks (about 4 minutes)", "export", exported, exported),
            ("quantizing them (about 1 minute)", "quantize", exported, quantized),
            ("building the engine (about 5 minutes)", "build", quantized, engine),
        )
        for number, (description, step, source, target) in enumerate(steps, start=1):
            print(f"Marigold V2, step {number} of {len(steps)}: {description}...", flush=True)
            command: list[str] = [sys.executable, "-m", "monopriors.models._marigold_v2_engine_worker", step, str(source), str(target)]
            # Exports cannot run under beartype, which pytest turns on in this process.
            subprocess.run(command, check=True, env={**os.environ, "PIXI_DEV_MODE": "0"})
            if step == "quantize":
                for path in exported.parent.glob("exported.onnx*"):
                    path.unlink()


def run_build_step(step: BuildStep, source: Path, target: Path) -> None:
    """One step of the build, called by the worker process."""
    if step == "export":
        model: MarigoldV2 = MarigoldV2.from_pretrained("torch", "nf4", compiled=False)
        export_blocks(model.transformer.transformer_blocks, target)
    elif step == "quantize":
        save_with_external_data(quantize_qdq(onnx.load(str(source)), precision_plan(load_ranges())), target)
    else:
        build_engine(source, target, build_config(), onnx_sha256=source_sha256())


def load_engine(path: Path) -> BlockRuntime:
    """The engine on the GPU. It reads its inputs where they are, so a change of adapter copies nothing."""
    from trtkit.tensorrt_runtime import TensorRtDynamicRuntime

    return TensorRtDynamicRuntime(path, direct_binding=True)


class EngineBlocks(torch.nn.Module):
    """Takes the place of all transformer blocks: one block, whose call runs the engine with the adapter that is active."""

    def __init__(self, adapters: dict[str, Tensor], runtime: BlockRuntime) -> None:
        """Take the engine and the parameters that the model points at the active adapter (:func:`block_adapters`)."""
        super().__init__()
        self.runtime: BlockRuntime = runtime
        self.adapters: dict[str, Tensor] = adapters

    def forward(
        self,
        hidden_states: Float[Tensor, "1 n dim"],
        encoder_hidden_states: Float[Tensor, "1 l dim"],
        image_rotary_emb: tuple[Complex64[Tensor, "n c2"], Complex64[Tensor, "l c2"]],
        **unused: Any,
    ) -> tuple[Float[Tensor, "1 l dim"], Float[Tensor, "1 n dim"]]:
        """diffusers' block call. The results are the engine's buffers: the next call overwrites them."""
        image_rotation, prompt_rotation = image_rotary_emb
        main: tuple[Tensor, ...] = (
            hidden_states.to(torch.bfloat16).contiguous(),
            encoder_hidden_states.to(torch.bfloat16).contiguous(),
            *_tables(image_rotation),
            *_tables(prompt_rotation),
        )
        outputs: dict[str, Tensor] = self.runtime(
            dict(zip(MAIN_INPUTS, main, strict=True)) | {name: parameter.data for name, parameter in self.adapters.items()}
        )
        return outputs[OUTPUTS[1]], outputs[OUTPUTS[0]]
