"""CUDA reference for the RKNN 2.3.2 MMSE KeyNet graph.

Use the optimized IR and simulator quantization table from the same RKNN build.
Inputs are the ONNX crop (u8 / 255) and the 63 float priors. Convolutions use
signed INT8 operands and INT32 sums. The simulator marks fused pre-activation
outputs as float32; requantize those only after their following operator.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import torch
from jaxtyping import Float32
from onnx import NodeProto, helper, numpy_helper
from serde import serde
from serde.json import from_json
from torch import Tensor
from torch.nn import functional as F

from handtrack.models.keynet import KeyNetOutput


@serde
@dataclass(frozen=True)
class Quantization:
    dtype: str
    scale: list[float]
    zero_point: list[int]
    qmode_dtype: str | None = None

    def encode(self, values: Tensor) -> Tensor:
        return (torch.round(values / self.scale[0]) + self.zero_point[0]).clamp(-128, 127).to(torch.int8)

    def decode(self, codes: Tensor) -> Tensor:
        return (codes.float() - self.zero_point[0]) * self.scale[0]


def _multiple_of_32(size: int) -> int:
    """Pad the contraction to the dimensions supported by CUDA INT8 GEMM."""
    return ((size + 31) // 32) * 32


def _convolution(node: NodeProto, table: dict[str, Quantization], constants: dict[str, np.ndarray], device: torch.device) -> Callable[[Tensor], Tensor]:
    source, weight, bias = node.input
    attr = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    transpose: bool = node.op_type == "ConvTranspose"
    weight_scale = torch.tensor(table[weight].scale, device=device)
    weight_zero = torch.tensor(table[weight].zero_point, dtype=torch.int32, device=device)
    input_zero: int = table[source].zero_point[0]
    kernel = torch.tensor(constants[weight], device=device)
    if transpose:
        kernel = kernel.transpose(0, 1)
    kernel = (torch.round(kernel / weight_scale[:, None, None, None]) + weight_zero[:, None, None, None]).clamp(-128, 127).to(torch.int8)
    bias_scale = torch.tensor(table[bias].scale, device=device)
    offset = torch.round(torch.tensor(constants[bias], device=device) / bias_scale) * bias_scale
    if transpose:
        # KeyNet's 2x2 stride-two transpose convolution has four disjoint output phases.
        if kernel.shape[2:] != (2, 2) or tuple(attr["strides"]) != (2, 2):
            raise ValueError(f"unsupported transposed convolution {node.name}")
        kernel = kernel.permute(0, 2, 3, 1).reshape(-1, kernel.shape[1], 1, 1)
        weight_zero = weight_zero.repeat_interleave(4)
        weight_scale = weight_scale.repeat_interleave(4)
        offset = offset.repeat_interleave(4)
    outputs, channels, height, width = kernel.shape
    scale = table[source].scale[0] * weight_scale
    stride: int = 1 if transpose else attr.get("strides", [1])[0]
    padding: int = attr.get("pads", [0])[0]
    groups: int = attr.get("group", 1)
    if groups > 1:
        if channels != 1 or groups != outputs:
            raise ValueError(f"unsupported grouped convolution {node.name}")
        centered = (kernel[:, 0].int() - weight_zero[:, None, None]).reshape(1, outputs, 1, 1, height, width)

        def accumulate(patches: Tensor) -> Tensor:
            return ((patches.int() - input_zero) * centered).sum((-2, -1), dtype=torch.int32).permute(0, 2, 3, 1)
    else:
        matrix = kernel.permute(2, 3, 1, 0).reshape(-1, outputs)
        contraction: int = matrix.shape[0]
        pad_k: int = _multiple_of_32(contraction) - contraction
        # (A-Za)(B-Zb) = AB - sum(A) Zb + Za (K Zb - sum(B)).
        correction = input_zero * (contraction * weight_zero - matrix.int().sum(0, dtype=torch.int32))
        packed = F.pad(matrix, (0, _multiple_of_32(outputs) - outputs, 0, pad_k)).T.contiguous().T

        def accumulate(patches: Tensor) -> Tensor:
            batch, _, h, w = patches.shape[:4]
            count = batch * h * w
            rows = patches.permute(0, 2, 3, 4, 5, 1).reshape(count, contraction)
            padded = F.pad(rows, (0, pad_k, 0, _multiple_of_32(count) - count))
            products = torch._int_mm(padded, packed)[:count, :outputs]
            return (products + correction - rows.sum(1, keepdim=True, dtype=torch.int32) * weight_zero).reshape(batch, h, w, outputs)

    def apply(image: Tensor) -> Tensor:
        if padding:
            # Zero-fill in offset codes. Inductor can miscompile a nonzero INT8 pad (e.g. -128 becomes -1).
            image = F.pad(image ^ input_zero, (padding,) * 4) ^ input_zero
        patches = image.unfold(2, height, stride).unfold(3, width, stride)
        result = (accumulate(patches).float() * scale + offset).permute(0, 3, 1, 2)
        return F.pixel_shuffle(result, 2) if transpose else result

    return apply


class RknnKeyNet:
    """Replay the static IR written by RKNN on CUDA, with each model's own scales."""

    def __init__(self, ir: Path, device: torch.device, compile_batch: int | None = None) -> None:
        model = onnx.load(ir)
        metadata = {prop.key: prop.value for prop in model.metadata_props}
        self.quantization: dict[str, Quantization] = from_json(dict[str, Quantization], metadata["rknn.mmse"])
        constants = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
        self.nodes = list(model.graph.node)
        self.convolutions = {n.name: _convolution(n, self.quantization, constants, device) for n in self.nodes if n.op_type in ("Conv", "ConvTranspose")}
        self.shapes = {n.name: tuple(constants[n.input[1]].tolist()) for n in self.nodes if n.op_type == "Reshape"}
        self.bounds = {n.name: (float(constants[n.input[1]].item()), float(constants[n.input[2]].item())) for n in self.nodes if n.op_type == "Clip"}
        self.compile_batch = compile_batch
        self.compiled: Callable[[Tensor, Tensor], tuple[Tensor, Tensor, Tensor, Tensor]] | None = None
        if compile_batch is not None:
            from torch.fx.experimental.proxy_tensor import make_fx

            # Trace the tensor operations once so the compiler sees the integer math without the protobuf interpreter.
            graph = make_fx(lambda crop, prior: self._heads(crop, prior))(
                torch.zeros(compile_batch, 1, 96, 96, device=device), torch.zeros(compile_batch, 63, device=device)
            )
            self.compiled = torch.compile(graph, fullgraph=True, dynamic=False,
                                          options={"emulate_precision_casts": True, "eager_numerics.division_rounding": True})

    def __call__(self, crop: Float32[Tensor, "b 1 96 96"], keypoints: Float32[Tensor, "b 63"]) -> KeyNetOutput:
        run = self.compiled if self.compiled is not None and crop.shape[0] == self.compile_batch else self._heads
        heatmaps, distance, presence, pinch = run(crop, keypoints)
        return KeyNetOutput(heatmaps, distance, presence, pinch_logit=pinch)

    def _heads(self, crop: Tensor, keypoints: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        values = {"crop": crop, "keypoints": keypoints}

        def decoded(name: str) -> Tensor:
            value = values[name]
            return self.quantization[name].decode(value) if value.dtype == torch.int8 else value

        for node in self.nodes:
            first = node.input[0]
            output = node.output[0]
            quant = self.quantization[output]
            match node.op_type:
                case "exDataConvert":
                    values[output] = quant.encode(values[first]) if quant.dtype == "int8" else decoded(first)
                    continue
                case "Reshape":
                    values[output] = values[first].reshape(crop.shape[0], *self.shapes[node.name][1:])
                    continue
                case "Transpose":
                    values[output] = values[first].permute(tuple(node.attribute[0].ints))
                    continue
                case "Conv" | "ConvTranspose":
                    result = self.convolutions[node.name](values[first])
                case "Relu":
                    result = decoded(first).relu()
                case "Clip":
                    result = decoded(first).clamp(*self.bounds[node.name])
                case "Concat":
                    result = torch.cat([decoded(name) for name in node.input], dim=1)
                case "Add":
                    result = decoded(first) + decoded(node.input[1])
                case other:
                    raise ValueError(f"unsupported RKNN KeyNet operator {other}")
            values[output] = result if quant.qmode_dtype == "float32" else quant.encode(result)
        return values["heatmaps"], values["distance"], values["presence_logit"].flatten(), values["pinch_logit"].flatten()
