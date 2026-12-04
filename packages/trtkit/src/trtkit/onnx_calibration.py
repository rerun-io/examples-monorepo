"""Static activation ranges of an ONNX graph's Conv inputs, measured with ONNX Runtime on the CPU.

:func:`conv_input_amax` runs calibration batches through the graph with every Conv input exposed as an output and returns, per
Conv node, a high percentile of ``|input|``: the ``input_amax`` an :class:`~trtkit.onnx_qdq.Int8Conv` turns into its static scale
(:func:`~trtkit.onnx_qdq.int8_conv_plan`). Model-free: the caller owns the frames and their preprocessing, and stores the
result in a :mod:`trtkit.calibration_rrd` record.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from numpy import ndarray

HISTOGRAM_BINS: int = 2048
"""Bins of the ``|input|`` histogram a percentile is read from (ONNX Runtime's percentile calibrator uses the same count)."""


def _dense_outputs(session: ort.InferenceSession, names: list[str], feeds: dict[str, ndarray]) -> list[ndarray]:
    """The named outputs as dense arrays; a sparse or sequence output would not be an activation to calibrate."""
    outputs: list[ndarray] = []
    for name, value in zip(names, session.run(names, feeds), strict=True):
        if not isinstance(value, ndarray):
            raise TypeError(f"Conv input {name} came back as {type(value).__name__}, not a dense array")
        outputs.append(value)
    return outputs


def conv_input_amax(onnx_path: Path, batches: Sequence[dict[str, ndarray]], percentile: float = 99.99, threads: int = 4) -> dict[str, float]:
    """The ``percentile`` of ``|input|`` of every Conv node over ``batches``, keyed by Conv node name, in graph order.

    Two passes over the batches: the largest ``|input|`` per Conv, then a histogram over ``[0, max]`` whose ``percentile`` edge is
    the range (the top of the bin the percentile falls in). Inputs shared by several Convs are measured once.

    Raises:
        ValueError: If there are no batches, the graph has no named Conv, or an input is all zeros.
    """
    if not batches:
        raise ValueError("conv_input_amax needs at least one calibration batch")
    model: onnx.ModelProto = onnx.load(str(onnx_path))
    convs: list[tuple[str, str]] = [(node.name, node.input[0]) for node in model.graph.node if node.op_type == "Conv"]
    if not convs or not all(name for name, _ in convs):
        raise ValueError(f"{onnx_path}: no Conv nodes, or a Conv without a name")
    tensors: list[str] = list(dict.fromkeys(tensor for _, tensor in convs))
    outputs: set[str] = {output.name for output in model.graph.output}
    model.graph.output.extend(onnx.ValueInfoProto(name=tensor) for tensor in tensors if tensor not in outputs)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    peak: dict[str, float] = dict.fromkeys(tensors, 0.0)
    for batch in batches:
        for tensor, value in zip(tensors, _dense_outputs(session, tensors, batch), strict=True):
            peak[tensor] = max(peak[tensor], float(np.abs(value).max()))
    zero: list[str] = [tensor for tensor, value in peak.items() if value <= 0.0]
    if zero:
        raise ValueError(f"{onnx_path}: Conv inputs are zero on every calibration batch: {zero[:4]}")
    counts: dict[str, ndarray] = {tensor: np.zeros(HISTOGRAM_BINS, dtype=np.int64) for tensor in tensors}
    for batch in batches:
        for tensor, value in zip(tensors, _dense_outputs(session, tensors, batch), strict=True):
            counts[tensor] += np.histogram(np.abs(value), bins=HISTOGRAM_BINS, range=(0.0, peak[tensor]))[0]
    ranges: dict[str, float] = {}
    for tensor in tensors:
        cumulative: ndarray = np.cumsum(counts[tensor])
        bin_index: int = int(np.searchsorted(cumulative, cumulative[-1] * percentile / 100.0))
        ranges[tensor] = peak[tensor] * (bin_index + 1) / HISTOGRAM_BINS
    return {name: ranges[tensor] for name, tensor in convs}
