"""PromptDA FP8 recipe: calibrated FP8 ViT linears and FP8 attention, DPT head and embeddings kept in fp16.

The recipe the promptda-10x quant and combine lanes measured (``fp8+attn8``, amax = calibrated maximum): every ViT block's
``qkv``, ``proj``, ``fc1`` and ``fc2`` take FP8 weights (per-output-channel scales) and statically scaled FP8 inputs; each
attention's ``q``, ``k^T``, softmax output and ``v`` are FP8 so TensorRT fuses an FP8 MHA. The patch embedding, layer
norms, the prompt-depth fusion and the DPT head stay fp16 (FP8 head convs cost +11-15 % AbsRel on ViT-L).

Calibration measures ``|x|`` maxima with forward hooks on the torch network over calibration frames (Training-split
captures only, never an evaluation set) and is stored in trtkit's calibration recording (:mod:`trtkit.calibration_rrd`):
property ``calibration`` = model ``promptda``, the checkpoint identity, the network size and the frame count; tables
``/ranges/input_amax`` (every ``nn.Linear`` input) and ``/ranges/attention_amax`` (``pretrained.blocks.<i>.attn.q|k|v``).
A record is used only for the checkpoint and network size it was measured on.
"""

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import onnx
import torch
from jaxtyping import Float32
from torch import Tensor, nn
from trtkit.calibration_rrd import CalibrationRecording, range_tables, read_calibration_rrd, write_calibration_rrd
from trtkit.onnx_qdq import (
    Fp8Attention,
    Fp8Linear,
    KeepPrecision,
    QdqPlan,
    quantize_qdq,
    quantize_softmax_attention,
    save_with_external_data,
    softmax_attentions,
)

BLOCK_LINEARS: tuple[str, ...] = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")
"""Linears of each ViT block that run in FP8."""
_QKV: re.Pattern[str] = re.compile(r"pretrained\.blocks\.\d+\.attn\.qkv")
CALIBRATION_MODEL: str = "promptda"
"""Model name (recording id) of PromptDA calibration recordings."""
ATTENTION_OPERANDS: tuple[str, str, str] = ("q", "k", "v")
"""Attention range names per block, in ``attention_amax`` tuple order."""


@dataclass(frozen=True, slots=True)
class PromptDACalibration:
    """Calibrated activation maxima of one PromptDA network at one input size."""

    checkpoint: str
    """Identity of the calibrated weights (``prompt_da_export.resolve_checkpoint``: HF revision or content hash)."""
    image_hw: tuple[int, int]
    """Network input height and width the frames ran at."""
    frames: int
    """Calibration frames measured."""
    linear_input_amax: dict[str, float]
    """Max ``|input|`` of every ``nn.Linear``, keyed by its module name in the network (``pretrained.blocks.0.attn.qkv``)."""
    attention_amax: list[tuple[float, float, float]]
    """Max ``|q * scale|``, ``|k|``, ``|v|`` per ViT block, in block order (q as the scores MatMul reads it)."""

    def __post_init__(self) -> None:
        """Every maximum must be a positive finite number: a zero or NaN maximum gives an unusable FP8 scale."""
        values: list[float] = [*self.linear_input_amax.values(), *(value for block in self.attention_amax for value in block)]
        if not values or not all(value > 0.0 and value < float("inf") for value in values):
            raise ValueError("PromptDA calibration maxima must be positive and finite.")


def load_calibration(path: Path) -> PromptDACalibration:
    """Read a calibration recording written by :func:`save_calibration`.

    Raises:
        ValueError: Naming ``path`` when the file is not a valid PromptDA calibration recording.
    """
    try:
        recording: CalibrationRecording = read_calibration_rrd(path, CALIBRATION_MODEL)
        attention: dict[str, float] = recording.ranges("attention_amax")
        blocks: int = len(attention) // len(ATTENTION_OPERANDS)
        return PromptDACalibration(
            checkpoint=str(recording.properties["checkpoint"]),
            image_hw=(int(recording.properties["image_height"]), int(recording.properties["image_width"])),
            frames=int(recording.properties["frames"]),
            linear_input_amax=recording.ranges("input_amax"),
            attention_amax=[
                (attention[f"pretrained.blocks.{block}.attn.q"], attention[f"pretrained.blocks.{block}.attn.k"], attention[f"pretrained.blocks.{block}.attn.v"])
                for block in range(blocks)
            ],
        )
    except (KeyError, ValueError) as error:  # a missing property or range, or read_calibration_rrd's own ValueError
        raise ValueError(f"{path}: not a PromptDA calibration recording ({error})") from error


def save_calibration(calibration: PromptDACalibration, path: Path) -> None:
    """Write ``calibration`` as a trtkit calibration recording (float64 ranges: every maximum round-trips exactly)."""
    attention: dict[str, float] = {
        f"pretrained.blocks.{block}.attn.{operand}": amax
        for block, maxima in enumerate(calibration.attention_amax)
        for operand, amax in zip(ATTENTION_OPERANDS, maxima, strict=True)
    }
    properties: dict[str, str | int | float] = {
        "model": CALIBRATION_MODEL,
        "checkpoint": calibration.checkpoint,
        "image_height": calibration.image_hw[0],
        "image_width": calibration.image_hw[1],
        "frames": calibration.frames,
    }
    write_calibration_rrd(path, CalibrationRecording(properties=properties, tables=range_tables(calibration.linear_input_amax, attention)))


@torch.inference_mode()
def calibrate_promptda(
    network: nn.Module,
    frames: Iterable[tuple[Float32[Tensor, "b 3 h w"], Float32[Tensor, "b 1 192 256"]]],
    checkpoint: str,
) -> PromptDACalibration:
    """Measure the activation maxima the FP8 recipe needs by running ``network`` over ``frames``.

    The maxima stay on the network's device during the loop (no host sync per hook call); they are copied once at the end.

    Args:
        network: PromptDA network (``load_promptda_network``) on the device the frames are on.
        frames: Network-ready batches: image in [0, 1] at the network size and the metric prompt.
        checkpoint: Identity of the network's weights (``resolve_checkpoint``), recorded with the maxima.

    Returns:
        The maxima over every frame.
    """
    linear_amax: dict[str, Tensor] = {}
    qkv_names: list[str] = [name for name, module in network.named_modules() if isinstance(module, nn.Linear) and _QKV.fullmatch(name)]
    qkv_names.sort(key=lambda name: int(name.split(".")[2]))
    attention_amax: list[list[Tensor | None]] = [[None, None, None] for _ in qkv_names]
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def record_linear(name: str, value: Tensor) -> None:
        amax: Tensor = value.detach().abs().amax().float()
        previous: Tensor | None = linear_amax.get(name)
        linear_amax[name] = amax if previous is None else torch.maximum(previous, amax)

    def record_qkv(block_index: int, softmax_scale: float, qkv: Tensor) -> None:
        # The fused projection holds [q | k | v] along its last axis; the head split does not change a maximum.
        q, k, v = qkv.detach().chunk(3, dim=-1)
        for slot, value in enumerate((q * softmax_scale, k, v)):
            amax: Tensor = value.abs().amax().float()
            previous: Tensor | None = attention_amax[block_index][slot]
            attention_amax[block_index][slot] = amax if previous is None else torch.maximum(previous, amax)

    for name, module in network.named_modules():
        if isinstance(module, nn.Linear):
            hooks.append(module.register_forward_pre_hook(lambda _module, inputs, name=name: record_linear(name, inputs[0])))
    for block_index, name in enumerate(qkv_names):
        softmax_scale: float = cast(float, network.get_submodule(name.removesuffix(".qkv")).scale)
        hooks.append(
            network.get_submodule(name).register_forward_hook(
                lambda _module, _inputs, qkv, block_index=block_index, softmax_scale=softmax_scale: record_qkv(block_index, softmax_scale, qkv)
            )
        )
    count: int = 0
    image_hw: tuple[int, int] = (0, 0)
    try:
        for image_b3hw, prompt_b1hw in frames:
            network(image_b3hw, prompt_b1hw)
            count += int(image_b3hw.shape[0])
            image_hw = (int(image_b3hw.shape[-2]), int(image_b3hw.shape[-1]))
    finally:
        for hook in hooks:
            hook.remove()
    if count == 0:
        raise ValueError("calibration needs at least one frame")
    return PromptDACalibration(
        checkpoint=checkpoint,
        image_hw=image_hw,
        frames=count,
        linear_input_amax={name: float(amax) for name, amax in linear_amax.items()},
        attention_amax=[(float(cast(Tensor, q)), float(cast(Tensor, k)), float(cast(Tensor, v))) for q, k, v in attention_amax],
    )


def _drop_identities(graph: onnx.GraphProto) -> None:
    """Remove Identity nodes (exported dropout) so ``Softmax -> MatMul`` attentions are adjacent."""
    outputs: set[str] = {output.name for output in graph.output}
    renamed: dict[str, str] = {}
    kept: list[onnx.NodeProto] = []
    for node in graph.node:
        node.input[:] = [renamed.get(name, name) for name in node.input]
        if node.op_type == "Identity" and node.output[0] not in outputs:
            renamed[node.output[0]] = node.input[0]
            continue
        kept.append(node)
    graph.ClearField("node")
    graph.node.extend(kept)


def promptda_fp8_plan(graph: onnx.GraphProto, calibration: PromptDACalibration) -> tuple[QdqPlan, dict[str, Fp8Attention]]:
    """The ``fp8+attn8`` plan of an exported PromptDA graph (identities already dropped).

    Args:
        graph: Exported PromptDA graph; its linear weights are named ``<wrapper prefix><network module>.weight``.
        calibration: Maxima from :func:`calibrate_promptda` for the same network.

    Returns:
        The module plan (FP8 block linears, every other linear kept) and the FP8 attentions keyed by Softmax output.

    Raises:
        ValueError: When the graph's linears or attentions do not match the calibration.
    """
    anchor: str = next((tensor.name for tensor in graph.initializer if tensor.name.endswith("pretrained.blocks.0.attn.qkv.weight")), "")
    if not anchor:
        raise ValueError("graph has no pretrained.blocks.0.attn.qkv weight: not a PromptDA export")
    prefix: str = anchor.removeprefix("inner.").removesuffix("pretrained.blocks.0.attn.qkv.weight")
    modules: dict[str, Fp8Linear | KeepPrecision] = {}
    for name, amax in calibration.linear_input_amax.items():
        in_block: bool = name.startswith("pretrained.blocks.") and name.endswith(BLOCK_LINEARS)
        modules[f"{prefix}{name}"] = Fp8Linear(amax) if in_block else KeepPrecision()
    attentions = softmax_attentions(graph)
    if len(attentions) != len(calibration.attention_amax):
        raise ValueError(f"graph has {len(attentions)} softmax attentions, calibration has {len(calibration.attention_amax)} blocks")
    attention: dict[str, Fp8Attention] = {
        softmax.output[0]: Fp8Attention(f"{prefix}pretrained.blocks.{block}.attn", amax)
        for block, ((_scores, softmax, _context), amax) in enumerate(zip(attentions, calibration.attention_amax, strict=True))
    }
    return QdqPlan(modules, (), weight_device="cpu", scale_dtype="float16"), attention


def quantize_promptda_onnx(onnx_path: Path, calibration_path: Path, checkpoint: str, image_hw: tuple[int, int]) -> Path:
    """Write (once) the ``fp8+attn8`` graph of an fp16 PromptDA export beside it and return its path.

    The name carries the calibration's content hash, so a new calibration never reuses a graph or an engine.

    Args:
        onnx_path: fp16 export of the network.
        calibration_path: Calibration recording of the same weights and network size.
        checkpoint: Identity of the exported weights (``resolve_checkpoint``).
        image_hw: Network size of the export.

    Raises:
        ValueError: The calibration was measured on other weights or another network size (checked before any cache
            lookup: two students of one architecture have the same module names, so the plan alone cannot tell).
    """
    calibration: PromptDACalibration = load_calibration(calibration_path)
    if calibration.checkpoint != checkpoint or calibration.image_hw != image_hw:
        raise ValueError(
            f"{calibration_path}: calibrated for checkpoint {calibration.checkpoint} at {calibration.image_hw}, "
            f"not checkpoint {checkpoint} at {image_hw}"
        )
    calibration_id: str = hashlib.sha256(calibration_path.read_bytes()).hexdigest()[:12]
    output_path: Path = onnx_path.with_name(f"{onnx_path.stem}_fp8attn8_cal{calibration_id}.onnx")
    if output_path.exists():
        return output_path
    model: onnx.ModelProto = onnx.load(str(onnx_path))
    _drop_identities(model.graph)
    plan, attention = promptda_fp8_plan(model.graph, calibration)
    quantize_qdq(model, plan)
    quantize_softmax_attention(model.graph, attention, scale_dtype="float16")
    save_with_external_data(model, output_path)
    return output_path


__all__ = (
    "ATTENTION_OPERANDS",
    "BLOCK_LINEARS",
    "CALIBRATION_MODEL",
    "PromptDACalibration",
    "calibrate_promptda",
    "load_calibration",
    "promptda_fp8_plan",
    "quantize_promptda_onnx",
    "save_calibration",
)
