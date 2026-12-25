"""Q/DQ precision rewrites of BF16 ONNX exports for strongly typed TensorRT builds.

A :class:`QdqPlan` names the precision of each module: NVFP4 or FP8 linears, FP8 or INT8
convolutions, FP8 inputs of native Attention ops, or unchanged source precision.
Quantized entries carry the activation maximum that sets their input scale. :func:`quantize_qdq`
rewrites the graph from that plan, :func:`quantize_softmax_attention` adds FP8 operands to
attentions spelled MatMul -> Softmax -> MatMul, and :func:`save_with_external_data` publishes
the result. Tensor names and their order are part of the exported bytes, which
key the TensorRT engine caches.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, TypeAlias

import onnx
import torch
from jaxtyping import Float
from onnx import TensorProto, helper, numpy_helper
from torch import Tensor

from trtkit.nvfp4 import BLOCK, bf16_round_up, quant_nvfp4_mse

INT8_MAX: float = 127.0
"""Largest symmetric INT8 code magnitude (TensorRT's INT8 Q/DQ is symmetric: zero point 0)."""
FP8_MAX: float = 448.0
"""Largest finite float8_e4m3fn magnitude."""
FP4_MAX: float = 6.0
"""Largest E2M1 magnitude."""
NVFP4_GLOBAL_HEADROOM: float = 256.0
"""Per-tensor weight scale divisor that leaves E4M3 block scales room for the MSE scale search."""
LINEAR_INPUT_HEADROOM: float = 2.0
"""Factor on calibrated linear input maxima before they set static input scales."""
LINEAR_WEIGHT_CHAIN: list[str] = ["Transpose", "Cast"]
"""Producers between a torch-exported MatMul and its ``[out, in]`` weight initializer; a weight stored in the
compute dtype has the Transpose alone."""
SOFTMAX_AMAX: float = 1.0
"""Range of softmax probabilities: a fixed static FP8 scale, not a calibrated one."""


ScaleDtype: TypeAlias = Literal["bfloat16", "float16", "float32"]
"""Dtype of Q/DQ scales; it must match the activation dtype of the graph being quantized (``float32`` for INT8 on an FP32 graph)."""
_SCALE_TYPES: dict[str, tuple[torch.dtype, int]] = {
    "bfloat16": (torch.bfloat16, TensorProto.BFLOAT16), "float16": (torch.float16, TensorProto.FLOAT16), "float32": (torch.float32, TensorProto.FLOAT),
}


@dataclass(frozen=True, slots=True)
class KeepPrecision:
    """Explicitly retain a source operation and its weights without adding Q/DQ."""


@dataclass(frozen=True, slots=True)
class Nvfp4Linear:
    """NVFP4 weights with FP8 per-16 block scales; inputs quantized to NVFP4 at run time."""

    input_amax: float
    """Input magnitude the static global input scale covers."""


@dataclass(frozen=True, slots=True)
class Fp8Linear:
    """FP8 weights with per-output-channel scales; statically scaled FP8 inputs."""

    input_amax: float | Mapping[str, float]
    """Input magnitude the static FP8 input scale covers; one per input tensor when several MatMuls apply the weight to
    different activations (e.g. one per image), which then share one FP8 weight."""


@dataclass(frozen=True, slots=True)
class Fp8Conv:
    """FP8 convolution weights with per-output-channel scales; statically scaled FP8 inputs."""

    input_amax: float
    """Input magnitude the static FP8 input scale covers."""


@dataclass(frozen=True, slots=True)
class Int8Conv:
    """Symmetric INT8 convolution weights with per-output-channel scales; statically scaled symmetric INT8 inputs. Needs
    ``scale_dtype="float32"`` (TensorRT's INT8 scales are FP32)."""

    input_amax: float
    """Input magnitude the static INT8 input scale covers (a calibrated percentile of ``|input|``, see
    :func:`trtkit.onnx_calibration.conv_input_amax`)."""


ModulePrecision: TypeAlias = Nvfp4Linear | Fp8Linear | Fp8Conv | Int8Conv


@dataclass(frozen=True, slots=True)
class Fp8Attention:
    """Statically scaled FP8 query, key and value inputs of one attention: a native Attention op (:class:`QdqPlan`) or a
    MatMul -> Softmax -> MatMul (:func:`quantize_softmax_attention`)."""

    module: str
    """Name prefix of the new tensors, e.g. ``encoder.blocks.0.attn``."""
    amax: tuple[float, float, float]
    """Query, key and value magnitudes the static scales cover."""


def fp8_attention_plan(prefix: str, blocks: int, attention_amax: dict[str, float]) -> tuple[Fp8Attention, ...]:
    """FP8 query, key and value inputs of ``blocks`` transformer blocks named ``{prefix}.{block}.attn``.

    Args:
        prefix: Module path of the block list, e.g. ``encoder.blocks``.
        blocks: Native Attention ops in the graph, one per block, in block order.
        attention_amax: Calibrated maxima keyed ``{prefix}.{block}.attn.{q,k,v}``.
    """
    return tuple(
        Fp8Attention(
            f"{prefix}.{block}.attn",
            (attention_amax[f"{prefix}.{block}.attn.q"], attention_amax[f"{prefix}.{block}.attn.k"], attention_amax[f"{prefix}.{block}.attn.v"]),
        )
        for block in range(blocks)
    )


@dataclass(frozen=True, slots=True)
class QdqPlan:
    """Precision of every quantized module in one graph."""

    modules: Mapping[str, ModulePrecision | KeepPrecision]
    """Precision by module: the weight initializer name without ``inner.`` and ``.weight``.
    Every weight MatMul needs an entry, including KeepPrecision; an unlisted Conv keeps its precision."""
    attention: tuple[Fp8Attention | KeepPrecision, ...]
    """One explicit quantize-or-keep entry per native Attention op, in graph order."""
    weight_device: Literal["cpu", "cuda"] = "cpu"
    """Device that quantizes the weights; it fixes the reduction order of the NVFP4 scale search."""
    scale_dtype: ScaleDtype = "bfloat16"
    """FP8 scale dtype: ``float16`` for fp16-compute exports. NVFP4 entries require ``bfloat16``."""


def _bf16_scalar(name: str, value: float, dtype: ScaleDtype = "bfloat16") -> TensorProto:
    torch_dtype, proto_dtype = _SCALE_TYPES[dtype]
    bits: Tensor = torch.tensor([value], dtype=torch_dtype).view(torch.uint8)
    return helper.make_tensor(name, proto_dtype, [], vals=bits.numpy().tobytes(), raw=True)


def _dense_weight(stored: TensorProto) -> Float[Tensor, "out *rest"]:
    """A weight initializer in float32."""
    if stored.data_type == TensorProto.BFLOAT16:  # numpy has no such type
        bits: Tensor = torch.from_numpy(numpy_helper.to_array(stored).view("uint16").copy())
        return bits.view(torch.bfloat16).float()
    return torch.from_numpy(numpy_helper.to_array(stored).astype("float32"))


def _raw_tensor(name: str, data_type: int, dims: list[int], data: Tensor) -> TensorProto:
    return helper.make_tensor(name, data_type, dims, vals=data.contiguous().cpu().view(torch.uint8).numpy().tobytes(), raw=True)


def _fp8_input(
    tensor: str, prefix: str, amax: float, zero_point: str, scale_dtype: ScaleDtype = "bfloat16"
) -> tuple[list[TensorProto], list[onnx.NodeProto], str]:
    """Static FP8 quantize/dequantize of ``tensor``; returns new initializers, nodes and the dequantized name."""
    scale: str = f"{prefix}.a_s8"
    quantized: str = f"{prefix}.a_q8"
    dequantized: str = f"{prefix}.a_dq8"
    initializers: list[TensorProto] = [
        _bf16_scalar(scale, amax / FP8_MAX, scale_dtype),
        _raw_tensor(zero_point, TensorProto.FLOAT8E4M3FN, [], torch.zeros((), dtype=torch.float8_e4m3fn)),
    ]
    nodes: list[onnx.NodeProto] = [
        helper.make_node("QuantizeLinear", [tensor, scale, zero_point], [quantized], saturate=1),
        helper.make_node("DequantizeLinear", [quantized, scale], [dequantized]),
    ]
    return initializers, nodes, dequantized


def fp8_input_qdq(tensor: str, prefix: str, amax: float, scale_dtype: ScaleDtype = "bfloat16") -> tuple[list[TensorProto], list[onnx.NodeProto], str]:
    """Static FP8 Q/DQ of one activation for model-specific rewrites (e.g. attention operands of a non-native MHA).

    Returns:
        New initializers, the Q/DQ nodes to insert before the consumer, and the dequantized tensor name.
    """
    return _fp8_input(tensor, prefix, amax, f"{prefix}.a_zp", scale_dtype)


def _fp8_weight(module: str, weight: Float[Tensor, "out *rest"], scale_dtype: ScaleDtype = "bfloat16") -> tuple[list[TensorProto], onnx.NodeProto]:
    """FP8 weights with per-output-channel scales of ``scale_dtype``; the node writes ``{module}.w_dq``."""
    torch_dtype, proto_dtype = _SCALE_TYPES[scale_dtype]
    scales: Tensor = (weight.abs().flatten(1).amax(1) / FP8_MAX).clamp_min(1e-12).to(torch_dtype)
    codes: Tensor = (weight / scales.float().reshape(-1, *[1] * (weight.ndim - 1))).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    initializers: list[TensorProto] = [
        _raw_tensor(f"{module}.w_fp8", TensorProto.FLOAT8E4M3FN, list(weight.shape), codes),
        _raw_tensor(f"{module}.w_s8", proto_dtype, [int(weight.shape[0])], scales),
    ]
    return initializers, helper.make_node("DequantizeLinear", [f"{module}.w_fp8", f"{module}.w_s8"], [f"{module}.w_dq"], axis=0)


def _int8_weight(module: str, weight: Float[Tensor, "out *rest"]) -> tuple[list[TensorProto], onnx.NodeProto]:
    """Symmetric INT8 weights with FP32 per-output-channel scales; the node writes ``{module}.w_dq``."""
    scales: Tensor = (weight.abs().flatten(1).amax(1) / INT8_MAX).clamp_min(1e-12).float()
    codes: Tensor = (weight / scales.reshape(-1, *[1] * (weight.ndim - 1))).round().clamp(-INT8_MAX, INT8_MAX).to(torch.int8)
    initializers: list[TensorProto] = [
        _raw_tensor(f"{module}.w_i8", TensorProto.INT8, list(weight.shape), codes),
        _raw_tensor(f"{module}.w_s", TensorProto.FLOAT, [int(weight.shape[0])], scales),
    ]
    return initializers, helper.make_node("DequantizeLinear", [f"{module}.w_i8", f"{module}.w_s"], [f"{module}.w_dq"], axis=0)


def _int8_input(tensor: str, prefix: str, amax: float) -> tuple[list[TensorProto], list[onnx.NodeProto], str]:
    """Static symmetric INT8 quantize/dequantize of ``tensor``; returns new initializers, nodes and the dequantized name."""
    scale, zero_point, quantized, dequantized = f"{prefix}.a_s", f"{prefix}.a_zp", f"{prefix}.a_q", f"{prefix}.a_dq"
    initializers: list[TensorProto] = [
        _bf16_scalar(scale, amax / INT8_MAX, "float32"),
        _raw_tensor(zero_point, TensorProto.INT8, [], torch.zeros((), dtype=torch.int8)),
    ]
    nodes: list[onnx.NodeProto] = [
        helper.make_node("QuantizeLinear", [tensor, scale, zero_point], [quantized]),
        helper.make_node("DequantizeLinear", [quantized, scale, zero_point], [dequantized]),
    ]
    return initializers, nodes, dequantized


def _nvfp4_weight(module: str, weight: Float[Tensor, "out k"]) -> tuple[list[TensorProto], list[onnx.NodeProto]]:
    """NVFP4 weights, FP8 block scales and a BF16 global scale; the nodes write ``{module}.w_dq``."""
    weight_amax: float = weight.abs().amax().item()
    global_scale: float = bf16_round_up(weight_amax / (FP4_MAX * NVFP4_GLOBAL_HEADROOM))
    quantized: tuple[Tensor, Tensor, Tensor] = quant_nvfp4_mse(weight, tensor_div=1.0 / global_scale * weight_amax)
    codes: Tensor = quantized[0]
    block_scales: Tensor = quantized[1]
    outputs: int = int(weight.shape[0])
    inputs: int = int(weight.shape[1])
    initializers: list[TensorProto] = [
        _raw_tensor(f"{module}.w_fp4", TensorProto.FLOAT4E2M1, [outputs, inputs], codes),
        _raw_tensor(f"{module}.w_sc", TensorProto.FLOAT8E4M3FN, [outputs, inputs // BLOCK], block_scales),
        _bf16_scalar(f"{module}.w_s2", global_scale),
    ]
    nodes: list[onnx.NodeProto] = [
        helper.make_node("DequantizeLinear", [f"{module}.w_sc", f"{module}.w_s2"], [f"{module}.w_scdq"]),
        helper.make_node("DequantizeLinear", [f"{module}.w_fp4", f"{module}.w_scdq"], [f"{module}.w_dq"], axis=-1, block_size=BLOCK),
    ]
    return initializers, nodes


def _nvfp4_input(tensor: str, module: str, amax: float) -> tuple[list[TensorProto], list[onnx.NodeProto], str]:
    """TensorRT's dynamic NVFP4 input quantization; returns new initializers, nodes and the dequantized name."""
    scale: str = f"{module}.a_s"
    nodes: list[onnx.NodeProto] = [
        helper.make_node(
            "TRT_FP4DynamicQuantize", [tensor, scale], [f"{module}.a_q", f"{module}.a_sc"],
            domain="trt.plugins", axis=-1, block_size=BLOCK, scale_type=TensorProto.FLOAT8E4M3FN,
        ),
        helper.make_node("DequantizeLinear", [f"{module}.a_sc", scale], [f"{module}.a_scdq"]),
        helper.make_node("DequantizeLinear", [f"{module}.a_q", f"{module}.a_scdq"], [f"{module}.a_dq"], axis=-1, block_size=BLOCK),
    ]
    return [_bf16_scalar(scale, amax / (FP4_MAX * FP8_MAX))], nodes, f"{module}.a_dq"


@dataclass(slots=True)
class _Edits:
    """New initializers and node insertions of one rewrite, applied by :func:`_splice`."""

    initializers: list[TensorProto] = field(default_factory=list)
    """New initializers in creation order; their order is part of the exported bytes."""
    inserted: dict[int, list[onnx.NodeProto]] = field(default_factory=dict)
    """Nodes to insert before the node at each original index."""
    quantized_inputs: dict[tuple[str, str], str] = field(default_factory=dict)
    """Dequantized name of each (activation, precision) already quantized."""
    quantized_weights: dict[str, str] = field(default_factory=dict)
    """Transposed dequantized weight of each module already quantized: every MatMul that applies the weight reads it."""


def _rewrite_module(
    index: int, node: onnx.NodeProto, module: str, chain: list[str], weight: Tensor, precision: ModulePrecision, edits: _Edits,
    scale_dtype: ScaleDtype = "bfloat16",
) -> None:
    """Quantize one weight MatMul or Conv and its input; ``chain`` names the producers between the node and its weight."""
    if isinstance(precision, Nvfp4Linear) and scale_dtype != "bfloat16":
        raise ValueError(f"NVFP4 linear {module} requires bfloat16 scales, got {scale_dtype}.")
    if (node.op_type == "Conv") != isinstance(precision, Fp8Conv | Int8Conv):
        raise ValueError(f"{type(precision).__name__} does not apply to {node.op_type} {module}.")
    if isinstance(precision, Int8Conv):
        if scale_dtype != "float32":
            raise ValueError(f"INT8 conv {module} requires float32 scales, got {scale_dtype}.")
        weight_initializers, weight_node = _int8_weight(module, weight)
        input_initializers, input_nodes, dequantized_input = _int8_input(node.input[0], module, precision.input_amax)
        edits.initializers.extend([*weight_initializers, *input_initializers])
        edits.inserted[index] = [weight_node, *input_nodes]
        node.input[0], node.input[1] = dequantized_input, f"{module}.w_dq"
        return
    if isinstance(precision, Fp8Conv):
        weight_initializers, weight_node = _fp8_weight(module, weight, scale_dtype)
        input_initializers, input_nodes, dequantized_input = _fp8_input(node.input[0], module, precision.input_amax, f"{module}.a_zp", scale_dtype)
        edits.initializers.extend([*weight_initializers, *input_initializers])
        edits.inserted[index] = [weight_node, *input_nodes]
        node.input[0], node.input[1] = dequantized_input, f"{module}.w_dq"
        return
    if chain not in (LINEAR_WEIGHT_CHAIN, LINEAR_WEIGHT_CHAIN[:1]):
        raise ValueError(f"Linear {module} reads its weight through {chain}, not {LINEAR_WEIGHT_CHAIN} or {LINEAR_WEIGHT_CHAIN[:1]}.")
    activation: str = node.input[0]
    first_use: bool = module not in edits.quantized_weights
    # A further activation of a shared weight gets its own input names; a single-use module's names are unchanged.
    input_prefix: str = module if first_use else f"{module}@{activation}"
    nodes: list[onnx.NodeProto] = []
    if isinstance(precision, Fp8Linear):
        if first_use:
            weight_initializers, weight_node = _fp8_weight(module, weight, scale_dtype)
            edits.initializers.extend(weight_initializers)
            nodes.append(weight_node)
        key: tuple[str, str] = (activation, "fp8")
        if key not in edits.quantized_inputs:
            input_amax: float = precision.input_amax if isinstance(precision.input_amax, float) else precision.input_amax[activation]
            # The zero point name is part of the released EgoHand export bytes.
            input_initializers, input_nodes, edits.quantized_inputs[key] = _fp8_input(
                activation, input_prefix, input_amax, f"{input_prefix}.a_zp8", scale_dtype
            )
            edits.initializers.extend(input_initializers)
            nodes.extend(input_nodes)
    else:
        if first_use:
            weight_initializers, weight_nodes = _nvfp4_weight(module, weight)
            edits.initializers.extend(weight_initializers)
            nodes.extend(weight_nodes)
        key = (activation, "fp4")
        if key not in edits.quantized_inputs:
            input_initializers, input_nodes, edits.quantized_inputs[key] = _nvfp4_input(activation, input_prefix, precision.input_amax)
            edits.initializers.extend(input_initializers)
            nodes.extend(input_nodes)
    if first_use:
        nodes.append(helper.make_node("Transpose", [f"{module}.w_dq"], [f"{module}.w_t"], perm=[1, 0]))
        edits.quantized_weights[module] = f"{module}.w_t"
    node.input[0], node.input[1] = edits.quantized_inputs[key], edits.quantized_weights[module]
    edits.inserted[index] = nodes


def _rewrite_attention(
    graph: onnx.GraphProto, attention: tuple[Fp8Attention | KeepPrecision, ...], edits: _Edits, scale_dtype: ScaleDtype = "bfloat16"
) -> None:
    """Apply each native Attention op's quantize-or-keep choice in graph order."""
    attention_nodes: list[tuple[int, onnx.NodeProto]] = [(index, node) for index, node in enumerate(graph.node) if node.op_type == "Attention"]
    if len(attention_nodes) != len(attention):
        raise ValueError(f"Expected {len(attention)} native Attention ops, got {len(attention_nodes)}.")
    for (index, node), inputs in zip(attention_nodes, attention, strict=True):
        if isinstance(inputs, KeepPrecision):
            continue
        for slot, (tag, amax) in enumerate(zip("qkv", inputs.amax, strict=True)):
            prefix: str = f"{inputs.module}.{tag}"
            input_initializers, input_nodes, node.input[slot] = _fp8_input(node.input[slot], prefix, amax, f"{prefix}.a_zp", scale_dtype)
            edits.initializers.extend(input_initializers)
            edits.inserted.setdefault(index, []).extend(input_nodes)


def softmax_attentions(graph: onnx.GraphProto) -> list[tuple[onnx.NodeProto, onnx.NodeProto, onnx.NodeProto]]:
    """Every attention spelled ``MatMul(q, k^T) -> Softmax -> MatMul(p, v)``, in graph order.

    Returns:
        ``(scores, softmax, context)`` per attention: the Softmax reads the scores MatMul and only the context MatMul
        reads the Softmax.
    """
    producers: dict[str, onnx.NodeProto] = {output: node for node in graph.node for output in node.output}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    found: list[tuple[onnx.NodeProto, onnx.NodeProto, onnx.NodeProto]] = []
    for node in graph.node:
        if node.op_type != "Softmax":
            continue
        scores: onnx.NodeProto | None = producers.get(node.input[0])
        following: list[onnx.NodeProto] = consumers.get(node.output[0], [])
        if scores is not None and scores.op_type == "MatMul" and len(following) == 1 and following[0].op_type == "MatMul":
            found.append((scores, node, following[0]))
    return found


def quantize_softmax_attention(graph: onnx.GraphProto, attention: Mapping[str, Fp8Attention], scale_dtype: ScaleDtype = "bfloat16") -> None:
    """Static FP8 Q/DQ on ``q``, ``k^T``, the softmax output (range ``SOFTMAX_AMAX``) and ``v`` of chosen attentions, in place.

    TensorRT then fuses an FP8 MHA; with only q, k and v quantized the fusion breaks. New tensors are named
    ``{module}.{q,k,softmax,v}_fp8``; their nodes go before the MatMul that reads them.

    Args:
        graph: Edited in place.
        attention: The FP8 attentions by their Softmax output (:func:`softmax_attentions`); the others keep precision.
        scale_dtype: Dtype of the attention operands.

    Raises:
        ValueError: When a key is not the Softmax output of a MatMul -> Softmax -> MatMul attention.
    """
    index_of: dict[str, int] = {node.output[0]: index for index, node in enumerate(graph.node)}
    inserted: dict[int, list[onnx.NodeProto]] = {}
    found: set[str] = set()
    for scores, softmax, context in softmax_attentions(graph):
        entry: Fp8Attention | None = attention.get(softmax.output[0])
        if entry is None:
            continue
        found.add(softmax.output[0])
        q_amax, k_amax, v_amax = entry.amax
        operands = ((scores, 0, "q", q_amax), (scores, 1, "k", k_amax), (context, 0, "softmax", SOFTMAX_AMAX), (context, 1, "v", v_amax))
        for target, slot, tag, amax in operands:
            initializers, nodes, target.input[slot] = fp8_input_qdq(target.input[slot], f"{entry.module}.{tag}_fp8", amax, scale_dtype)
            graph.initializer.extend(initializers)
            inserted.setdefault(index_of[target.output[0]], []).extend(nodes)
    missing: set[str] = set(attention) - found
    if missing:
        raise ValueError(f"Not the Softmax output of a MatMul -> Softmax -> MatMul attention: {sorted(missing)}.")
    ordered: list[onnx.NodeProto] = [new for index, node in enumerate(graph.node) for new in [*inserted.get(index, []), node]]
    graph.ClearField("node")
    graph.node.extend(ordered)


def _splice(graph: onnx.GraphProto, edits: _Edits) -> None:
    """Insert the new nodes before their consumers and append the new initializers."""
    ordered: list[onnx.NodeProto] = [new for index, node in enumerate(graph.node) for new in [*edits.inserted.get(index, []), node]]
    graph.ClearField("node")
    graph.node.extend(ordered)
    graph.initializer.extend(edits.initializers)


def _prune_dead(graph: onnx.GraphProto) -> None:
    """Walk back from the outputs; the replaced weights and their Cast/Transpose chains fall away."""
    live: set[str] = {output.name for output in graph.output}
    kept: list[onnx.NodeProto] = []
    for node in reversed(list(graph.node)):
        if any(output in live for output in node.output):
            kept.append(node)
            live.update(name for name in node.input if name)
    kept.reverse()
    graph.ClearField("node")
    graph.node.extend(kept)
    kept_initializers: list[TensorProto] = [tensor for tensor in graph.initializer if tensor.name in live]
    graph.ClearField("initializer")
    graph.initializer.extend(kept_initializers)


def quantize_qdq(model: onnx.ModelProto, plan: QdqPlan) -> onnx.ModelProto:
    """Rewrite ``model`` in place from ``plan`` and drop the weights it replaces.

    Linears that read the same activation at the same precision share one input
    quantization (Q/K/V projections, gated MLP inputs); MatMuls that apply the same
    weight share one quantized weight.

    Raises:
        ValueError: If a weight MatMul has no plan entry, an entry does not fit its
            op or is absent from the graph, or the Attention count differs.
    """
    graph: onnx.GraphProto = model.graph
    producers: dict[str, onnx.NodeProto] = {output: node for node in graph.node for output in node.output}
    initializers: dict[str, TensorProto] = {tensor.name: tensor for tensor in graph.initializer}
    edits: _Edits = _Edits()
    applied: set[str] = set()
    for index, node in enumerate(list(graph.node)):
        if node.op_type not in ("MatMul", "Conv"):
            continue
        weight_name: str = node.input[1]
        chain: list[str] = []
        while weight_name not in initializers and weight_name in producers:
            chain.append(producers[weight_name].op_type)
            weight_name = producers[weight_name].input[0]
        if weight_name not in initializers or not weight_name.endswith(".weight"):
            continue
        module: str = weight_name.removeprefix("inner.").removesuffix(".weight")
        precision: ModulePrecision | KeepPrecision | None = plan.modules.get(module)
        if precision is None:
            if node.op_type == "MatMul":
                raise ValueError(f"The plan has no precision for linear {module}.")
            continue
        if isinstance(precision, KeepPrecision):
            applied.add(module)
            continue
        weight: Tensor = _dense_weight(initializers[weight_name]).to(plan.weight_device)
        _rewrite_module(index, node, module, chain, weight, precision, edits, plan.scale_dtype)
        applied.add(module)
    missing: set[str] = set(plan.modules) - applied
    if missing:
        raise ValueError(f"Planned modules are not weight MatMul/Conv nodes of the graph: {sorted(missing)}.")
    _rewrite_attention(graph, plan.attention, edits, plan.scale_dtype)
    _splice(graph, edits)
    _prune_dead(graph)
    if not any(opset.domain == "trt.plugins" for opset in model.opset_import):
        model.opset_import.append(helper.make_opsetid("trt.plugins", 1))
    return model


def int8_conv_plan(model: onnx.ModelProto, input_amax: Mapping[str, float]) -> QdqPlan:
    """An INT8 plan for every Conv of ``model`` named in ``input_amax`` (keyed by Conv node name, as
    :func:`trtkit.onnx_calibration.conv_input_amax` reports them).

    An exporter that folds batch normalization writes each Conv weight as an unnamed initializer (``onnx::Conv_123``), which a
    plan cannot address; each planned Conv gets its own copy named ``{node}.weight`` first (``model`` is modified in place).

    Raises:
        ValueError: If a range names no Conv node of the graph, or a range is not a positive finite number.
    """
    weights: dict[str, TensorProto] = {tensor.name: tensor for tensor in model.graph.initializer}
    modules: dict[str, ModulePrecision | KeepPrecision] = {}
    for node in model.graph.node:
        if node.op_type != "Conv" or node.name not in input_amax:
            continue
        amax: float = float(input_amax[node.name])
        if not math.isfinite(amax) or amax <= 0.0:
            raise ValueError(f"Conv {node.name}: invalid input range {amax}.")
        module: str = node.name
        named: TensorProto = TensorProto()
        named.CopyFrom(weights[node.input[1]])
        named.name = f"{module}.weight"
        model.graph.initializer.append(named)
        node.input[1] = named.name
        modules[module] = Int8Conv(amax)
    missing: set[str] = set(input_amax) - set(modules)
    if missing:
        raise ValueError(f"Ranges name no Conv node of the graph: {sorted(missing)[:4]}.")
    return QdqPlan(modules, (), scale_dtype="float32")


def save_with_external_data(model: onnx.ModelProto, output_path: Path) -> None:
    """Write ``output_path`` and ``<name>.data`` beside it; the model is published last, so its presence means both are complete."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data_name: str = output_path.name + ".data"
    with TemporaryDirectory(prefix=".qdq-", dir=output_path.parent) as directory:
        staged: Path = Path(directory) / output_path.name
        onnx.save(model, str(staged), save_as_external_data=True, all_tensors_to_one_file=True, location=data_name, size_threshold=1024)
        # onnx writes no data file when every tensor is under the size threshold.
        if (staged.parent / data_name).is_file():
            (staged.parent / data_name).replace(output_path.parent / data_name)
        else:
            (output_path.parent / data_name).unlink(missing_ok=True)
        staged.replace(output_path)
