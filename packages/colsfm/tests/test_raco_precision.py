from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from colsfm.features_raco import fp16_raco_graph


def test_fp16_convolution_keeps_coordinate_add_in_fp32(tmp_path: Path) -> None:
    source: Path = tmp_path / "extractor.onnx"
    image = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, 4, 4])
    output = helper.make_tensor_value_info("xy", TensorProto.FLOAT, [1, 1, 4, 4])
    weight = numpy_helper.from_array(np.ones((1, 1, 1, 1), dtype=np.float32), "weight")
    nodes = [
        helper.make_node("Conv", ["image", "weight"], ["offset"]),
        helper.make_node("Cast", ["image"], ["grid"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["offset", "grid"], ["xy"]),
    ]
    onnx.save(helper.make_model(helper.make_graph(nodes, "test", [image], [output], [weight])), source)
    model = onnx.load(fp16_raco_graph(source, tmp_path))
    inferred = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
    conv = next(node for node in inferred.graph.node if node.op_type == "Conv")
    types = {v.name: v.type.tensor_type.elem_type for v in inferred.graph.value_info}
    assert all(types[name] == TensorProto.FLOAT16 for name in conv.input)
    assert inferred.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert onnx.load(source).graph.initializer[0].data_type == TensorProto.FLOAT


def test_keypoint_engine_omits_descriptor_branch(tmp_path: Path) -> None:
    from colsfm.features_raco import keypoint_graph

    source = tmp_path / "raco.onnx"
    image = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, 4, 4])
    names = ["keypoints", "scores", "descriptors"]
    outputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 1, 4, 4]) for name in names]
    nodes = [helper.make_node("Identity", ["image"], [name]) for name in names]
    onnx.save(helper.make_model(helper.make_graph(nodes, "test", [image], outputs)), source)
    graph = onnx.load(keypoint_graph(source, tmp_path)).graph
    assert [output.name for output in graph.output] == ["keypoints", "scores"]
    assert len(graph.node) == 2


def test_residual_block_stays_half_until_fp32_consumer(tmp_path: Path) -> None:
    source = tmp_path / "block.onnx"
    image = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, 4, 4])
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 1, 4, 4])
    weight = numpy_helper.from_array(np.ones((1, 1, 1, 1), dtype=np.float32), "weight")
    nodes = [
        helper.make_node("Conv", ["image", "weight"], ["conv"]),
        helper.make_node("Selu", ["conv"], ["act"]),
        helper.make_node("Add", ["conv", "act"], ["sum"]),
        helper.make_node("Mul", ["image", "sum"], ["out"]),
    ]
    onnx.save(helper.make_model(helper.make_graph(nodes, "test", [image], [output], [weight])), source)
    inferred = onnx.shape_inference.infer_shapes(onnx.load(fp16_raco_graph(source, tmp_path)), check_type=True, strict_mode=True)
    add = next(node for node in inferred.graph.node if node.op_type == "Add")
    types = {v.name: v.type.tensor_type.elem_type for v in inferred.graph.value_info}
    assert [types[name] for name in add.input] == [TensorProto.FLOAT16, TensorProto.FLOAT16]
