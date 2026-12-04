"""handtrack's DetNet-F (MEgATrack's two-slot hand detector) as a posekit ``HandDetector``, all on the GPU.

The graph is handtrack's ``detnet_pooled.onnx`` (``handtrack.apis.export_detnet``): the 160 x 120 pooled grey frame valued in [0, 1]
in, one circle (centre / 640 and / 480, radius / 640) and one presence logit per slot out, left slot first. The input is built the way
handtrack's training stream builds it, with the same simplecv ops: BT.709 grey (``grey_from_rgb``), ``quarter_turns`` clockwise turns
for a camera mounted on its side, then the letterbox into 640 x 480 (largest fit, centred bars) and the 4 x 4 mean in one
``letterbox_pool_uint8`` call (a 1920 x 1080 camera is one 12 x 12 area mean). Each present slot's circle maps back to a square box in
the source frame on the GPU; one small copy to the host then gives the box count and sides. One box per side, so no identity tracking
is needed. Train-time parity: the fit equals handtrack's ``detnet_letterbox`` for 1920 x 1080 (RoboCap, GSI) and 640 x 480 frames.
"""

from dataclasses import dataclass, field
from pathlib import Path

import torch
from jaxtyping import Bool, Float32, UInt8
from simplecv.ops.gpu_image import grey_from_rgb, letterbox_pool_uint8
from torch import Tensor

from posekit.models.base import HandDetector
from posekit.predictions import BoxDetections, HandDetections, HandSide, validate_frames_rgb
from posekit.runtimes import AutoBackendConfig, OnnxOrTrtBackendConfig, TensorRuntime, create_runtime_from_onnx, run_chunked

NET_WIDTH: int = 640
NET_HEIGHT: int = 480
POOL: int = 4
"""DetNet sees the net frame averaged 4 x 4: 160 x 120."""
SLOT_SIDES: tuple[HandSide, HandSide] = ("left", "right")


@dataclass(frozen=True, slots=True)
class Fit:
    """How one frame size lands in the net frame: turned, scaled, then padded."""

    width: int
    """Source width before turning."""
    height: int
    quarter_turns: int
    scale: float
    pad_x: int
    pad_y: int


def fit_for(width: int, height: int, quarter_turns: int) -> Fit:
    """The largest fit of a ``width`` x ``height`` frame, turned ``quarter_turns`` times clockwise, into 640 x 480, centred."""
    if quarter_turns not in (0, 1, 2, 3):
        raise ValueError("quarter_turns must be 0, 1, 2 or 3")
    turned_width, turned_height = (height, width) if quarter_turns % 2 else (width, height)
    scale: float = min(NET_WIDTH / turned_width, NET_HEIGHT / turned_height)
    pad_x: int = (NET_WIDTH - round(turned_width * scale)) // 2
    pad_y: int = (NET_HEIGHT - round(turned_height * scale)) // 2
    return Fit(width, height, quarter_turns, scale, pad_x, pad_y)


def detnet_input(frames_rgb: UInt8[Tensor, "b h w 3"], fit: Fit) -> Float32[Tensor, "b 1 120 160"]:
    """DetNet's pooled input on the frames' device: grey, turned, letterboxed and pooled as handtrack's training stream builds it."""
    grey: UInt8[Tensor, "b h w"] = grey_from_rgb(frames_rgb.permute(0, 3, 1, 2))
    turned: UInt8[Tensor, "b H W"] = torch.rot90(grey, -fit.quarter_turns, (1, 2)) if fit.quarter_turns else grey
    pooled: UInt8[Tensor, "b 120 160"] = letterbox_pool_uint8(turned, fit.scale, (fit.pad_x, fit.pad_y), (NET_HEIGHT, NET_WIDTH), POOL)
    return (pooled[:, None].float() / 255.0).contiguous()


def to_source(points: Float32[Tensor, "*n 2"], fit: Fit) -> Float32[Tensor, "*n 2"]:
    """Net pixel centres back to source pixel centres (undo the pad and scale, then the turns), on the points' device."""
    uv: Float32[Tensor, "*n 2"] = torch.stack(((points[..., 0] - fit.pad_x + 0.5) / fit.scale - 0.5, (points[..., 1] - fit.pad_y + 0.5) / fit.scale - 0.5), dim=-1)
    width, height = (fit.height, fit.width) if fit.quarter_turns % 2 else (fit.width, fit.height)
    for _ in range(fit.quarter_turns):  # undo one clockwise turn: (u, v) of a W x H image came from (v, W - 1 - u)
        uv = torch.stack((uv[..., 1], width - 1 - uv[..., 0]), dim=-1)
        width, height = height, width
    return uv


def detnet_boxes(center: Float32[Tensor, "b 2 2"], radius: Float32[Tensor, "b 2"], presence_logit: Float32[Tensor, "b 2"], fit: Fit,
                 threshold: float) -> HandDetections:
    """Present slots as source-frame squares around their circles (scored by presence probability), left slot first.

    Every slot is decoded on the device and the present ones are moved to the front (a stable sort keeps frame, then slot, order); one
    copy of the kept flags to the host gives the count and sides, and the boxes stay on the device as a slice of the sorted rows.
    """
    probability: Float32[Tensor, "b 2"] = torch.sigmoid(presence_logit.float())
    net: Float32[Tensor, "b 2 2"] = torch.stack((center[..., 0].float() * NET_WIDTH, center[..., 1].float() * NET_HEIGHT), dim=-1)  # no constant upload
    source: Float32[Tensor, "b 2 2"] = to_source(net, fit)
    half: Float32[Tensor, "b 2 1"] = (radius.float() * NET_WIDTH / fit.scale)[..., None]
    xyxy: Float32[Tensor, "n 4"] = torch.cat((source - half, source + half), dim=-1).flatten(0, 1)
    keep: Bool[Tensor, "n"] = (probability > threshold).flatten()
    order = torch.sort((~keep).to(torch.uint8), stable=True).indices
    kept: list[bool] = keep.cpu().tolist()
    count: int = sum(kept)
    if count == 0:
        return HandDetections.empty(center.device)
    rows = order[:count]
    sides: tuple[HandSide, ...] = tuple(SLOT_SIDES[row % 2] for row, present in enumerate(kept) if present)
    return HandDetections(BoxDetections(xyxy[rows], probability.flatten()[rows], torch.div(rows, 2, rounding_mode="floor")), sides)


@dataclass
class DetNetHandDetectorConfig:
    """handtrack's DetNet-F hand detector (exported ``detnet_pooled.onnx``)."""

    weights: Path = Path("detnet_pooled.onnx")
    """``detnet_pooled.onnx`` from ``handtrack/tools/export_detnet.py``."""
    threshold: float = 0.5
    """Presence probability above which a slot is a hand."""
    quarter_turns: int = 0
    """Clockwise quarter turns before the net: 0 for a DetNet trained on cameras as stored (handtrack since 2026-12-03); 1 for a Quest 3
    portrait camera on a legacy-input DetNet."""
    backend: OnnxOrTrtBackendConfig = field(default_factory=AutoBackendConfig)
    """ONNX Runtime reference or a cached TensorRT engine, dynamic batch (``use_cuda_graph`` replays the engine launch)."""

    def setup(self) -> "DetNetHandDetector":
        return DetNetHandDetector(self)


class DetNetHandDetector(HandDetector):
    """At most one left and one right hand per frame."""

    def __init__(self, config: DetNetHandDetectorConfig) -> None:
        self.config: DetNetHandDetectorConfig = config
        self.runtime: TensorRuntime = create_runtime_from_onnx(config.weights, config.backend)

    def __call__(self, frames_rgb: UInt8[Tensor, "b h w 3"]) -> HandDetections:
        validate_frames_rgb(frames_rgb)
        fit: Fit = fit_for(int(frames_rgb.shape[2]), int(frames_rgb.shape[1]), self.config.quarter_turns)
        outputs: dict[str, Tensor] = run_chunked(self.runtime, {"image": detnet_input(frames_rgb, fit)})
        return detnet_boxes(outputs["center"], outputs["radius"], outputs["presence_logit"], fit, self.config.threshold)
