"""DetNet-F as a posekit hand detector: the pooled input as handtrack builds it, and the boxes mapped back into the source frame."""

import torch

from posekit.models.detnet import detnet_boxes, detnet_input, fit_for


def net_circle(cx: float, cy: float, r: float) -> tuple[torch.Tensor, torch.Tensor]:
    """One frame whose left slot holds a net-pixel circle and whose right slot is empty."""
    center = torch.tensor([[[cx / 640, cy / 480], [0.0, 0.0]]])
    radius = torch.tensor([[r / 640, 0.0]])
    return center, radius


def test_a_robocap_frame_fills_the_width_with_bars_above_and_below() -> None:
    frames = torch.full((1, 1080, 1920, 3), 200, dtype=torch.uint8)
    fit = fit_for(1920, 1080, quarter_turns=0)
    assert (fit.scale, fit.pad_x, fit.pad_y) == (1.0 / 3.0, 0, 60)
    net = detnet_input(frames, fit)
    assert net.shape == (1, 1, 120, 160)
    assert torch.equal(net[0, 0, 15:105], torch.full((90, 160), 200 / 255.0)) and float(net[0, 0, :15].max()) == 0.0


def test_the_input_is_the_bt709_grey_turned_before_the_letterbox() -> None:
    # Pure red is 54 in BT.709 grey; a quarter turn makes a 1080 x 1920 portrait frame fill the height with bars at the sides.
    frames = torch.zeros((1, 1920, 1080, 3), dtype=torch.uint8)
    frames[..., 0] = 255
    fit = fit_for(1080, 1920, quarter_turns=1)
    assert (fit.scale, fit.pad_x, fit.pad_y) == (1.0 / 3.0, 0, 60)
    assert torch.equal(detnet_input(frames, fit)[0, 0, 15:105], torch.full((90, 160), 54 / 255.0))


def test_a_box_maps_back_to_source_pixels() -> None:
    # Net centre (320, 240), r 30: source ((320.5) * 3 - 0.5, (180.5) * 3 - 0.5) = (961, 541), half side 90.
    center, radius = net_circle(320, 240, 30)
    found = detnet_boxes(center, radius, torch.tensor([[3.0, -3.0]]), fit_for(1920, 1080, 0), threshold=0.5)
    assert found.sides == ("left",)
    torch.testing.assert_close(found.boxes.xyxy, torch.tensor([[871.0, 451.0, 1051.0, 631.0]]))
    assert found.boxes.frame_indices.tolist() == [0]


def test_present_slots_come_out_frame_then_slot_with_their_own_boxes() -> None:
    # Three frames: right only, none, both. Rows must follow (frame, slot) order, each with its own circle and probability.
    center = torch.tensor([[[0.1, 0.5], [0.9, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.2, 0.5], [0.8, 0.5]]])
    radius = torch.full((3, 2), 10 / 640)
    logits = torch.tensor([[-3.0, 2.0], [-3.0, -3.0], [1.0, 4.0]])
    found = detnet_boxes(center, radius, logits, fit_for(640, 480, 0), threshold=0.5)
    assert found.sides == ("right", "left", "right")
    assert found.boxes.frame_indices.tolist() == [0, 2, 2]
    torch.testing.assert_close(found.boxes.xyxy[:, 0] + 10, torch.tensor([0.9 * 640, 0.2 * 640, 0.8 * 640]))
    torch.testing.assert_close(found.boxes.scores, torch.sigmoid(torch.tensor([2.0, 1.0, 4.0])))


def test_a_turned_camera_turns_its_boxes_back() -> None:
    # Turned 180 degrees: the same net box sits at (1919 - 961, 1079 - 541) = (958, 538) in the stored frame.
    center, radius = net_circle(320, 240, 30)
    found = detnet_boxes(center, radius, torch.tensor([[3.0, -3.0]]), fit_for(1920, 1080, 2), threshold=0.5)
    torch.testing.assert_close(found.boxes.xyxy, torch.tensor([[868.0, 448.0, 1048.0, 628.0]]))


def test_no_present_slot_gives_an_empty_result() -> None:
    center, radius = net_circle(320, 240, 30)
    assert detnet_boxes(center, radius, torch.tensor([[-3.0, -3.0]]), fit_for(1920, 1080, 0), threshold=0.5).num_detections == 0


def test_the_int8_graph_is_built_from_its_own_record_and_refuses_another_graphs(tmp_path) -> None:
    import numpy as np
    import onnx
    import pytest
    from onnx import TensorProto, helper, numpy_helper
    from trtkit.calibration_rrd import CalibrationColumn, CalibrationRecording, CalibrationScalar, write_calibration_rrd
    from trtkit.trt_builder import onnx_content_hash

    from posekit.models.detnet import int8_detnet_path

    def graph(scale: float) -> onnx.ModelProto:
        weight = numpy_helper.from_array(np.full((4, 1, 3, 3), scale, dtype=np.float32), "onnx::Conv_3")
        node = helper.make_node("Conv", ["image", "onnx::Conv_3"], ["center"], name="/model/backbone/Conv", pads=[1, 1, 1, 1])
        body = helper.make_graph([node], "g", [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["b", 1, 8, 8])],
                                 [helper.make_tensor_value_info("center", TensorProto.FLOAT, ["b", 4, 8, 8])], [weight])
        return helper.make_model(body, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)

    onnx.save(graph(0.5), tmp_path / "detnet_pooled.onnx")
    onnx.save(graph(0.25), tmp_path / "other.onnx")
    record = tmp_path / "detnet_calibration.rrd"
    ranges: dict[str, CalibrationColumn] = {"module": ["/model/backbone/Conv"], "amax": [1.0]}
    properties: dict[str, CalibrationScalar] = {"model": "detnet-f", "source_sha256": onnx_content_hash(tmp_path / "detnet_pooled.onnx")}
    write_calibration_rrd(record, CalibrationRecording(properties, {"/ranges/input_amax": ranges}))
    built = int8_detnet_path(tmp_path / "detnet_pooled.onnx", record, tmp_path / "cache")
    types = {tensor.name: tensor.data_type for tensor in onnx.load(str(built)).graph.initializer}
    assert types["/model/backbone/Conv.w_i8"] == TensorProto.INT8 and "onnx::Conv_3" not in types
    assert int8_detnet_path(tmp_path / "detnet_pooled.onnx", record, tmp_path / "cache") == built  # built once
    with pytest.raises(ValueError, match="another graph"):
        int8_detnet_path(tmp_path / "other.onnx", record, tmp_path / "cache")
