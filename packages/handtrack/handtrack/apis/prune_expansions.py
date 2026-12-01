"""Thin the inverted residual expansions in handtrack's static RKNN ONNX exports."""

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from jaxtyping import Float32
from numpy import ndarray
from onnx import ModelProto, NodeProto, TensorProto, helper, numpy_helper


@dataclass(frozen=True)
class Config:
    model: Path
    """DetNet pooled or KeyNet batch-one ONNX from the handtrack exporter."""
    calibration: Path
    """RKNN dataset.txt (u8 images and, for KeyNet, float priors)."""
    output: Path
    keep: float
    """Fraction of each expansion to keep, rounded up to 16 channels."""


def features(model: ModelProto, output: str, rows: list[dict[str, ndarray]]) -> Float32[ndarray, "samples channels"]:
    """Collect the same spatial samples for teacher and student, using CPU calibration only."""
    graph: ModelProto = copy.deepcopy(model)
    del graph.graph.output[:]
    graph.graph.output.append(helper.make_tensor_value_info(output, TensorProto.FLOAT, [1, None, None, None]))
    options: ort.SessionOptions = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(graph.SerializeToString(), options, providers=["CPUExecutionProvider"])
    parts: list[ndarray] = []
    for row in rows:
        activation = np.asarray(session.run([output], row)[0])[0]
        spatial = activation.reshape(len(activation), -1).T
        parts.append(spatial[:: max(1, len(spatial) // 160)])
    return np.concatenate(parts)


def main(config: Config) -> None:
    if not 0 < config.keep <= 1 or config.model.resolve() == config.output.resolve():
        raise ValueError("provide a keep fraction in (0, 1] and a separate output path")
    teacher: ModelProto = onnx.load(config.model)
    student: ModelProto = copy.deepcopy(teacher)
    tensors = {tensor.name: tensor for tensor in student.graph.initializer}
    nodes: dict[str, NodeProto] = {node.name: node for node in student.graph.node}
    paths: list[str] = config.calibration.read_text().splitlines()
    rows: list[dict[str, ndarray]] = []
    for index in np.linspace(0, len(paths) - 1, min(128, len(paths)), dtype=int):
        row: dict[str, ndarray] = {}
        for i, (value, name) in enumerate(zip(student.graph.input, paths[index].split(), strict=True)):
            path: Path = Path(name)
            data = np.load(path if path.is_file() else config.calibration.parent / path.name, allow_pickle=False).astype(np.float32)
            row[value.name] = data / 255 if i == 0 else data
        rows.append(row)

    blocks: int = 0
    for projection in student.graph.node:
        if not projection.name.endswith("/layers/layers.6/Conv"):
            continue
        prefix: str = projection.name.removesuffix("6/Conv")
        expansion: NodeProto = nodes[prefix + "0/Conv"]
        depthwise: NodeProto = nodes[prefix + "3/Conv"]
        group = next(attr for attr in depthwise.attribute if attr.name == "group")
        width: int = group.i
        count: int = min(width, int(np.ceil(config.keep * width / 16)) * 16)
        blocks += 1
        if count == width:
            continue

        # Select by the RMS contribution to the folded linear projection. Refit
        # its weights against the full teacher to compensate for upstream pruning.
        x = features(student, projection.input[0], rows)
        y = features(teacher, projection.output[0], rows)
        weights = numpy_helper.to_array(tensors[projection.input[1]])[:, :, 0, 0]
        importance = x.std(axis=0) * np.linalg.norm(weights, axis=0)
        keep = np.sort(np.argsort(importance, kind="stable")[-count:])
        design = x[:, keep].astype(np.float64)
        mean = design.mean(axis=0)
        design -= mean
        gram = design.T @ design
        gram.flat[:: count + 1] += max(gram.trace() / count, 1e-8) * 1e-4
        fit = np.linalg.solve(gram, design.T @ (y - y.mean(axis=0)))
        for node in (expansion, depthwise):
            for name in node.input[1:]:
                tensors[name].CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensors[name])[keep], name))
        group.i = count
        for name, array in zip(projection.input[1:], (fit.T[:, :, None, None], y.mean(axis=0) - mean @ fit), strict=True):
            tensors[name].CopyFrom(numpy_helper.from_array(array.astype(np.float32), name))
    if not blocks:
        raise ValueError("no handtrack expansion blocks in this export")
    onnx.checker.check_model(student, full_check=True)
    onnx.save(student, config.output)
