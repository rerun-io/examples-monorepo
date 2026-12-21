"""INT8 convolutions: calibrated Conv input ranges and the Q/DQ rewrite, run on ONNX Runtime's CPU provider."""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from trtkit.onnx_calibration import conv_input_amax
from trtkit.onnx_qdq import int8_conv_plan, quantize_qdq


def folded_graph(rng: np.random.Generator) -> onnx.ModelProto:
    """Two named Convs with exporter-style unnamed weights (batch norm folded), a ReLU between them."""
    weights = [numpy_helper.from_array(rng.normal(0.0, 0.5, shape).astype(np.float32), name)
               for shape, name in (((8, 1, 3, 3), "onnx::Conv_7"), ((4, 8, 3, 3), "onnx::Conv_9"))]
    nodes = [
        helper.make_node("Conv", ["image", "onnx::Conv_7"], ["c1"], name="/backbone/conv1/Conv", pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"], name="/backbone/relu/Relu"),
        helper.make_node("Conv", ["r1", "onnx::Conv_9"], ["out"], name="/head/conv/Conv", pads=[1, 1, 1, 1]),
    ]
    graph = helper.make_graph(nodes, "folded", [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["b", 1, 16, 16])],
                              [helper.make_tensor_value_info("out", TensorProto.FLOAT, ["b", 4, 16, 16])], weights)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)  # what torch.onnx writes; ORT reads up to 13


def run(model: onnx.ModelProto, image: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    out = session.run(["out"], {"image": image})[0]
    assert isinstance(out, np.ndarray)
    return out


def test_the_calibrated_range_ignores_rare_outliers_and_reaches_the_bulk(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    onnx.save(folded_graph(rng), tmp_path / "model.onnx")
    batches = [{"image": rng.uniform(0.0, 1.0, (8, 1, 16, 16)).astype(np.float32)} for _ in range(4)]
    batches[2]["image"][0, 0, 0, 0] = 100.0  # one value in 8192
    ranges = conv_input_amax(tmp_path / "model.onnx", batches, percentile=99.9)
    assert list(ranges) == ["/backbone/conv1/Conv", "/head/conv/Conv"]
    assert 0.95 <= ranges["/backbone/conv1/Conv"] <= 1.05 + 100.0 / 2048  # the bulk's top, not the outlier
    assert conv_input_amax(tmp_path / "model.onnx", batches, percentile=100.0)["/backbone/conv1/Conv"] == pytest.approx(100.0)


def test_int8_convs_stay_close_to_the_float_graph_and_carry_int8_weights(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    source = folded_graph(rng)
    onnx.save(source, tmp_path / "model.onnx")
    images = [rng.uniform(0.0, 1.0, (8, 1, 16, 16)).astype(np.float32) for _ in range(4)]
    ranges = conv_input_amax(tmp_path / "model.onnx", [{"image": image} for image in images], percentile=100.0)
    model = onnx.load(str(tmp_path / "model.onnx"))
    quantized = quantize_qdq(model, int8_conv_plan(model, ranges))
    onnx.checker.check_model(quantized)
    types = {tensor.name: tensor.data_type for tensor in quantized.graph.initializer}
    assert types["/backbone/conv1/Conv.w_i8"] == types["/head/conv/Conv.w_i8"] == TensorProto.INT8
    assert "onnx::Conv_7" not in types and "onnx::Conv_9" not in types
    assert [node.op_type for node in quantized.graph.node].count("QuantizeLinear") == 2
    expected, got = run(source, images[0]), run(quantized, images[0])
    # Two 8-bit layers: within a few percent of the output scale, and a wrong scale or axis would be far off.
    assert np.abs(got - expected).max() <= 0.03 * np.abs(expected).max()
    assert np.abs(got - expected).max() > 0.0


def test_ranges_must_name_convs_and_be_positive() -> None:
    rng = np.random.default_rng(2)
    with pytest.raises(ValueError, match="name no Conv"):
        int8_conv_plan(folded_graph(rng), {"/backbone/relu/Relu": 1.0})
    with pytest.raises(ValueError, match="invalid input range"):
        int8_conv_plan(folded_graph(rng), {"/head/conv/Conv": 0.0})
