"""DetNet-F on real RoboCap frames, on the GPU: the pooled input against the two-step letterbox it replaces, the boxes on both inputs,
and the host traffic of one detector call.

Assets: ``POSEKIT_DETNET_SEGMENT``, a GSI RoboCap-10k episode ``.rrd`` (six 1920 x 1080 HEVC cameras under
``/world/rig_00/cam_0<k>/pinhole/video``), and ``POSEKIT_DETNET_ONNX``, handtrack's exported ``detnet_pooled.onnx``. The INT8 test
also needs ``POSEKIT_DETNET_INT8_CALIBRATION`` (that export's ``detnet_calibration.rrd``) and ``POSEKIT_DETNET_ORT_INT8_ONNX``, the
same graph quantized by ONNX Runtime's static quantizer (percentile 99.99, symmetric, per-channel weights): the INT8 engine the
campaign measured before trtkit could build one.
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from jaxtyping import Float32, UInt8
from torch import Tensor

pytestmark = pytest.mark.integration

FRAMES: int = 30
"""Rig frames decoded per camera."""


def _asset(name: str) -> Path:
    value: str = os.environ.get(name, "")
    if not value or not Path(value).is_file():
        pytest.skip(f"needs {name} (see the module docstring)")
    return Path(value)


@pytest.fixture(scope="module")
def frames() -> UInt8[Tensor, "n 1080 1920 3"]:
    """The first ``FRAMES`` frames of each camera, NVDEC-decoded and converted to RGB as the catalog readers convert them."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    from rerun.chunk import RrdReader
    from simplecv.nvdec_color import rgb_from_frame
    from simplecv.packet_decode import decode_window, open_stream, probe_run

    samples: dict[int, list[tuple[int, np.ndarray]]] = {}
    for chunk in RrdReader(_asset("POSEKIT_DETNET_SEGMENT")).stream().to_chunks():
        if not chunk.entity_path.endswith("/pinhole/video"):
            continue
        batch = chunk.to_record_batch()
        if "VideoStream:sample" not in batch.schema.names:
            continue
        camera: int = int(chunk.entity_path.split("/")[-3][-2:])
        rows = zip(batch.column("frame_index").to_pylist(), batch.column("VideoStream:sample").to_pylist(), strict=True)
        samples.setdefault(camera, []).extend((index, np.asarray(sample[0], np.uint8)) for index, sample in rows)
    images: list[Tensor] = []
    for camera in sorted(samples):
        packets: list[np.ndarray] = [sample for _, sample in sorted(samples[camera], key=lambda item: item[0])][: FRAMES + 3]
        stream = probe_run("hevc", [packets[0]]).stream
        decoded = decode_window(open_stream("hevc", torch.device("cuda"), stream), packets, set(range(FRAMES)))
        images += [rgb_from_frame(decoded[index], stream).permute(1, 2, 0) for index in range(FRAMES)]
    return torch.stack(images).contiguous()


def _exact_grey(frames: UInt8[Tensor, "n h w 3"]) -> UInt8[Tensor, "n h w"]:
    """The exact BT.709 grey (one einsum, rounded), 12 frames at a time and kept in uint8 to stay small on a 12 GB card."""
    from simplecv.ops.gpu_image import BT709

    weights: Tensor = torch.tensor(BT709, device=frames.device)
    rgb: Tensor = frames.permute(0, 3, 1, 2)
    return torch.cat([torch.einsum("nchw,c->nhw", rgb[s : s + 12].float(), weights).round().clamp(0.0, 255.0).to(torch.uint8)
                      for s in range(0, len(rgb), 12)])


def _two_step_input(frames: UInt8[Tensor, "n 1080 1920 3"]) -> Float32[Tensor, "n 1 120 160"]:
    """The input DetNet was trained and measured on before: the exact BT.709 grey, antialiased bilinear to 640 x 360 rounded to uint8, the bars,
    then the rounded 4 x 4 mean."""
    grey: Tensor = _exact_grey(frames)[:, None].float()
    resized: Tensor = F.interpolate(grey, size=(360, 640), mode="bilinear", antialias=True, align_corners=False).round()
    return (F.avg_pool2d(F.pad(resized, (0, 0, 60, 60)), 4).round() / 255.0).contiguous()


def test_the_pooled_input_is_within_the_measured_levels_of_the_two_step_input(frames: Tensor) -> None:
    # Measured on this episode's six cameras (2026-12-03 profile): max 7, 99th percentile 2, mean 0.18 grey levels.
    from simplecv.ops.gpu_image import grey_from_rgb

    from posekit.models.detnet import detnet_input, fit_for

    # The grey is BT.709 within one level of the exact einsum (16 of 373 M pixels on this episode).
    grey_difference: Tensor = (grey_from_rgb(frames.permute(0, 3, 1, 2)).int() - _exact_grey(frames).int()).abs()
    assert float(grey_difference.max()) <= 1.0 and int((grey_difference > 0).sum()) <= 1e-6 * grey_difference.numel()
    difference: Tensor = (detnet_input(frames, fit_for(1920, 1080, 0)) - _two_step_input(frames)).abs() * 255.0
    assert float(difference.max()) <= 7.0 + 1e-3
    assert float(torch.quantile(difference.flatten()[::7], 0.99)) <= 2.0 + 1e-3
    assert float(difference.mean()) <= 0.25
    torch.cuda.empty_cache()  # the TensorRT tests allocate outside torch's cache on a 12 GB card


def _iou_agreement(ours, theirs) -> tuple[int, int, Tensor]:
    """Hand decisions (frame, side) both make, all decisions either makes, and the box IoU of each shared decision."""
    rows = {k: i for i, k in enumerate(zip(ours.boxes.frame_indices.tolist(), ours.sides, strict=True))}
    others = {k: i for i, k in enumerate(zip(theirs.boxes.frame_indices.tolist(), theirs.sides, strict=True))}
    same = sorted(set(rows) & set(others))
    a, b = ours.boxes.xyxy[[rows[k] for k in same]], theirs.boxes.xyxy[[others[k] for k in same]]
    lo, hi = torch.maximum(a[:, :2], b[:, :2]), torch.minimum(a[:, 2:], b[:, 2:])
    inter = (hi - lo).clamp_min(0).prod(-1)
    return len(same), len(set(rows) | set(others)), inter / ((a[:, 2:] - a[:, :2]).prod(-1) + (b[:, 2:] - b[:, :2]).prod(-1) - inter)


def test_the_trtkit_int8_engine_stays_as_close_to_float_as_the_onnx_runtime_quantized_one(frames: Tensor) -> None:
    # Measured on the demo episode (mix-2 300k): trtkit INT8 237 of 245 decisions agree with FP32, IoU median 0.897; the ONNX Runtime
    # INT8 engine 235 of 250, IoU median 0.854.
    from trtkit import TensorRtBackendConfig

    from posekit.models.detnet import DetNetHandDetectorConfig

    backend = TensorRtBackendConfig(use_cuda_graph=True)
    graph: Path = _asset("POSEKIT_DETNET_ONNX")
    reference = DetNetHandDetectorConfig(weights=graph, backend=backend).setup()(frames)
    trtkit_int8 = DetNetHandDetectorConfig(weights=graph, backend=backend, int8_calibration=_asset("POSEKIT_DETNET_INT8_CALIBRATION")).setup()(frames)
    ort_int8 = DetNetHandDetectorConfig(weights=_asset("POSEKIT_DETNET_ORT_INT8_ONNX"), backend=backend).setup()(frames)
    ours, theirs = _iou_agreement(trtkit_int8, reference), _iou_agreement(ort_int8, reference)
    print(f"vs FP32: trtkit INT8 {ours[0]}/{ours[1]}, IoU median {float(ours[2].median()):.4f}; "
          f"ONNX Runtime INT8 {theirs[0]}/{theirs[1]}, IoU median {float(theirs[2].median()):.4f}")
    assert ours[0] / ours[1] >= 0.95 and ours[0] / ours[1] >= theirs[0] / theirs[1] - 0.01
    assert float(ours[2].median()) >= 0.85 and float(ours[2].median()) >= float(theirs[2].median()) - 0.01


def test_the_boxes_on_the_pooled_input_match_the_boxes_on_the_two_step_input(frames: Tensor) -> None:
    from trtkit import TensorRtBackendConfig

    from posekit.models.detnet import DetNetHandDetectorConfig, detnet_boxes, fit_for
    from posekit.runtimes import run_chunked

    detector = DetNetHandDetectorConfig(weights=_asset("POSEKIT_DETNET_ONNX"), backend=TensorRtBackendConfig(use_cuda_graph=True)).setup()
    fit = fit_for(1920, 1080, 0)
    ours = detector(frames)
    before = run_chunked(detector.runtime, {"image": _two_step_input(frames)})
    theirs = detnet_boxes(before["center"], before["radius"], before["presence_logit"], fit, detector.config.threshold)
    key = lambda found: {(int(f), side) for f, side in zip(found.boxes.frame_indices.tolist(), found.sides, strict=True)}  # noqa: E731
    same, either = key(ours) & key(theirs), key(ours) | key(theirs)
    assert len(same) >= 0.97 * len(either), f"{len(either) - len(same)} of {len(either)} hand decisions differ"
    rows = {k: i for i, k in enumerate(zip(ours.boxes.frame_indices.tolist(), ours.sides, strict=True))}
    others = {k: i for i, k in enumerate(zip(theirs.boxes.frame_indices.tolist(), theirs.sides, strict=True))}
    a = ours.boxes.xyxy[[rows[k] for k in sorted(same)]]
    b = theirs.boxes.xyxy[[others[k] for k in sorted(same)]]
    lo, hi = torch.maximum(a[:, :2], b[:, :2]), torch.minimum(a[:, 2:], b[:, 2:])
    inter = (hi - lo).clamp_min(0).prod(-1)
    iou = inter / ((a[:, 2:] - a[:, :2]).prod(-1) + (b[:, 2:] - b[:, :2]).prod(-1) - inter)
    print(f"decisions: {len(same)} of {len(either)} agree; IoU median {float(iou.median()):.4f}, min {float(iou.min()):.4f}")
    assert float(iou.median()) >= 0.95 and float(iou.min()) >= 0.7


def test_one_rig_frame_uploads_nothing_and_copies_one_result_to_the_host(frames: Tensor) -> None:
    # Six cameras per call, after warm-up (engine, CUDA graph, cached weights). The single device-to-host copy per call is the kept-slot
    # flags that size the result, and its stream synchronisation is the call's only one.
    from torch.profiler import ProfilerActivity, profile
    from trtkit import TensorRtBackendConfig

    from posekit.models.detnet import DetNetHandDetectorConfig

    detector = DetNetHandDetectorConfig(weights=_asset("POSEKIT_DETNET_ONNX"), backend=TensorRtBackendConfig(use_cuda_graph=True)).setup()
    rig: Tensor = frames[: 6 * 3].reshape(3, 6, *frames.shape[1:])
    for step in range(3):
        detector(rig[step])
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        for step in range(3):
            detector(rig[step])
        torch.cuda.synchronize()
    events = trace.events()
    assert events is not None
    gpu: list[str] = [event.name for event in events if event.device_type == torch.autograd.DeviceType.CUDA]
    cpu: list[str] = [event.name for event in events if event.device_type == torch.autograd.DeviceType.CPU]
    assert sum("HtoD" in name for name in gpu) == 0
    assert sum("DtoH" in name for name in gpu) == 3
    assert cpu.count("cudaStreamSynchronize") == 3 and cpu.count("cudaEventSynchronize") == 0
    assert cpu.count("cudaDeviceSynchronize") <= 2  # the test's own synchronize and the profiler's
