"""Calibrated static-window LoopMap inference."""

import hashlib
import math
import os
import re
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
import torch.nn.functional as F
from jaxtyping import Float32, Float64, UInt8
from numpy import ndarray
from torch import Tensor, nn

from monopriors.models.multiview.loopmap_live import LiveFrameResult, PoseDepth
from monopriors.models.multiview.multiview_model import preprocess_images
from monopriors.models.multiview.multiview_predictor import LOOPMAP_CHECKPOINT_REVISION, LOOPMAP_REPO_ID, ImagePreprocessingMode

if TYPE_CHECKING:
    from loopmap import LoopMapper
    from loopmap.models.loopmap import LoopMap
    from onnx import ModelProto
    from trtkit.onnx_qdq import QdqPlan
else:
    ModelProto = LoopMapper = LoopMap = QdqPlan = object

LoopMapPrecision = Literal["bf16", "fp8", "nvfp4"]
Component = Literal["image_encoder", "aggregator", "camera_head", "dense_head"]
Runtime = Callable[[dict[str, Tensor]], dict[str, Tensor]]
LINEAR_INPUT_HEADROOM = 2.0
DEFAULT_TRT_CACHE_DIR = Path(os.environ.get("TRTKIT_TRT_CACHE", "~/.cache/trtkit/trt")).expanduser()


@dataclass(frozen=True, slots=True)
class LoopMapTrtConfig:
    window_size: int = 8
    """Views in a full replay window."""
    window_offsets: tuple[int, ...] | None = None
    """Optional strictly increasing non-positive frame offsets ending in 0 (length == window_size) for strided temporal anchors."""
    align_recency_decay: float = 0.0
    """Exponential recency decay for Sim(3) overlap pose alignment (w_i = exp(-decay * |offset_i|); 0.0 = uniform)."""
    loops: int = 2
    """Number of refinement passes."""
    input_size: int = 256
    """Target image width in pixels."""
    patch_size: int = 16
    """Encoder patch width in pixels."""
    dpt_views: int = 4
    """Trailing depth views including the newest frame."""
    precision: LoopMapPrecision = "nvfp4"
    """Aggregator (and default encoder) linear precision."""
    encoder_precision: LoopMapPrecision | None = None
    """Optional override for image_encoder linear precision; None uses ``precision``."""
    head_precision: Literal["fp32", "bf16", "fp8"] = "fp32"
    """Camera head precision (default fp32 preserves full quaternion precision, hidden behind dense_head on a second stream)."""
    dense_precision: Literal["bf16", "fp8"] = "bf16"
    """Dense depth head convolution precision (fp8 quantizes hidden Conv2d layers via trtkit Fp8Conv)."""
    fp8_head_blocks: int = 0
    """Leading aggregator pairs promoted from NVFP4 to FP8."""
    fp8_tail_blocks: int = 0
    """Final aggregator pairs promoted from NVFP4 to FP8."""
    bf16_tail_blocks: int = 0
    """Final pairs kept in BF16 regardless of FP8 promotion."""
    nvfp4_mlp_only: bool = False
    """Restrict aggregator NVFP4 quantization to MLP linears (keep attn.qkv and attn.proj in FP8)."""
    fp8_attention: bool = True
    """Quantize aggregator (and default encoder) attention."""
    encoder_fp8_attention: bool | None = None
    """Optional override for image_encoder FP8 attention; None uses ``fp8_attention``."""
    use_cuda_graph: bool = True
    """Capture engine execution in CUDA graphs."""
    gpu_preprocess: bool = True
    """Resize frames on the inference device."""
    calibration_path: Path | None = None
    """Activation ranges recorded in Rerun."""
    cache_dir: Path = DEFAULT_TRT_CACHE_DIR / "loopmap"
    """ONNX and engine cache root."""
    weights_path: Path | None = None
    """Local safetensors checkpoint override."""
    aggregator_depth: int = 24
    """Number of frame/inter-frame block pairs in the LoopMap aggregator."""
    register_attention_block_indices: tuple[int, ...] = (2, 6, 9, 14, 20)
    """Aggregator block indices that use register-only inter-frame attention."""
    cached_layer_indices: tuple[int, ...] = (4, 11, 17, 23)
    """Four strictly increasing aggregator layer indices feeding DenseHead."""
    builder_optimization_level: int = 3
    """TensorRT tactic search level."""
    preprocessing_mode: ImagePreprocessingMode = "crop"
    """How to fit frames to the target."""
    device: Literal["cuda", "cpu"] = "cuda"
    """Inference device."""
    local_files_only: bool = True
    """Restrict checkpoint lookup to cached files."""

    def __post_init__(self) -> None:
        if self.window_size < 2 or self.dpt_views < 2 or self.loops < 1:
            raise ValueError("window_size and dpt_views must be >=2 and loops >=1")
        if self.patch_size <= 0 or self.input_size <= 0 or self.input_size % self.patch_size:
            raise ValueError("input_size must be a positive multiple of positive patch_size")
        if self.aggregator_depth < 4 or len(self.cached_layer_indices) != 4:
            raise ValueError("aggregator_depth must be >=4 and cached_layer_indices must have 4 entries")
        if self.window_offsets is not None and (
            len(self.window_offsets) != self.window_size
            or self.window_offsets[-1] != 0
            or any(a >= b for a, b in zip(self.window_offsets, self.window_offsets[1:], strict=False))
        ):
            raise ValueError("window_offsets must be strictly increasing integers of length window_size ending in 0")
        if not (
            0 <= self.fp8_head_blocks <= self.aggregator_depth
            and 0 <= self.fp8_tail_blocks <= self.aggregator_depth
            and 0 <= self.bf16_tail_blocks <= self.aggregator_depth
        ):
            raise ValueError("head/tail blocks must be in [0, aggregator_depth]")
        if self.align_recency_decay < 0.0 or not math.isfinite(self.align_recency_decay):
            raise ValueError("align_recency_decay must be finite and >= 0")
        if not 0 <= self.builder_optimization_level <= 5:
            raise ValueError("builder_optimization_level must be in [0,5]")


@dataclass(frozen=True, slots=True)
class LoopMapCalibration:
    revision: str
    input_amax: dict[str, float]
    attention_amax: dict[str, tuple[float, float, float]]

    def __post_init__(self) -> None:
        if not self.revision.strip() or not self.input_amax or not self.attention_amax:
            raise ValueError("Missing revision or calibration ranges")
        for name, values in self.attention_amax.items():
            if not name or len(values) != 3 or not all(math.isfinite(x) and x > 0 for x in values):
                raise ValueError(f"Invalid attention range for {name}")
        for name, x in self.input_amax.items():
            if not name or not math.isfinite(x) or x <= 0:
                raise ValueError(f"Invalid input range for {name}")


def write_loopmap_calibration(path: Path, calibration: LoopMapCalibration) -> None:
    from trtkit.calibration_rrd import CalibrationRecording, range_tables, write_calibration_rrd

    flat = {f"{name}.{key}": v for name, values in calibration.attention_amax.items() for key, v in zip("qkv", values, strict=True)}
    write_calibration_rrd(
        path, CalibrationRecording({"model": "loopmap", "revision": calibration.revision}, range_tables(calibration.input_amax, flat))
    )


def read_loopmap_calibration(path: Path) -> LoopMapCalibration:
    from trtkit.calibration_rrd import read_calibration_rrd

    record = read_calibration_rrd(path, model="loopmap")
    flat = record.ranges("attention_amax")
    names = dict.fromkeys(k.rsplit(".", 1)[0] for k in flat)
    return LoopMapCalibration(
        str(record.properties["revision"]), record.ranges("input_amax"), {n: (flat[n + ".q"], flat[n + ".k"], flat[n + ".v"]) for n in names}
    )


class LoopMapActivationObserver:
    def __init__(self, model: LoopMap) -> None:
        self.model = model
        self.stack = ExitStack()
        self.inputs: dict[str, Tensor] = {}
        self.attention: dict[str, Tensor] = {}

    def _linear(self, name: str, _module: nn.Module, args: tuple[Tensor, ...]) -> None:
        value = args[0].detach().abs().amax()
        self.inputs[name] = torch.maximum(value, self.inputs.get(name, value))

    def _observe(self, name: str, module: Any, original: Callable[..., Tensor], qkv: Tensor, attn_bias: Any = None, rope: Any = None) -> Tensor:
        q, k, v = qkv.detach().reshape(*qkv.shape[:2], 3, module.num_heads, -1).transpose(1, 3).unbind(2)
        with torch.no_grad():
            if module.use_qk_norm:
                q, k = module.q_norm(q), module.k_norm(k)
            if rope is not None:
                q, k = module.apply_rope(q, k, rope)
            value = torch.stack([x.abs().amax() for x in (q, k, v)])
            self.attention[name] = torch.maximum(value, self.attention.get(name, value))
        return original(qkv, attn_bias, rope)

    def __enter__(self) -> "LoopMapActivationObserver":
        from loopmap.models.layers.attention import SelfAttention

        for component in ("image_encoder", "aggregator", "camera_head", "dense_head"):
            for name, module in getattr(self.model, component).named_modules(prefix=component):
                if isinstance(module, nn.Linear) or (component == "dense_head" and isinstance(module, nn.Conv2d)):
                    self.stack.callback(module.register_forward_pre_hook(partial(self._linear, name)).remove)
                if isinstance(module, SelfAttention):
                    original = module.compute_attention
                    if "compute_attention" in vars(module):
                        self.stack.callback(setattr, module, "compute_attention", original)
                    else:
                        self.stack.callback(delattr, module, "compute_attention")
                    module.compute_attention = partial(self._observe, name, module, original)
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stack.close()

    def to_calibration(self, revision: str) -> LoopMapCalibration:
        return LoopMapCalibration(
            revision, {n: float(x) for n, x in self.inputs.items()}, {n: (float(x[0]), float(x[1]), float(x[2])) for n, x in self.attention.items()}
        )


def bake_masked_linears(root: nn.Module) -> nn.Module:
    from loopmap.models.layers.attention import LinearKMaskedBias

    result = deepcopy(root).eval()
    for name, m in list(result.named_modules()):
        if isinstance(m, LinearKMaskedBias):
            linear = nn.Linear(m.in_features, m.out_features, bias=False, device="meta").eval()
            linear.weight = m.weight
            if m.bias is not None:
                linear.bias = nn.Parameter(m.bias * m.bias_mask.to(m.bias.dtype), requires_grad=m.bias.requires_grad)
            if not name:
                return linear
            result.set_submodule(name, linear)
    return result


class ImageEncoderAdapter(nn.Module):
    def __init__(self, image_encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = image_encoder

    def forward(self, images: Tensor) -> Tensor:
        return self.encoder(images.unsqueeze(0))


class AggregatorPassAdapter(nn.Module):
    def __init__(self, aggregator: Any, patch_grid_hw: tuple[int, int], device: torch.device) -> None:
        super().__init__()
        self.agg: Any = aggregator
        sin, cos = aggregator.patch_rope(patch_grid_hw, device)
        self.register_buffer("rope_sin", sin)
        self.register_buffer("rope_cos", cos)

    def forward(self, tokens: Tensor) -> tuple[Tensor, ...]:
        b, w, t, c = tokens.shape
        cached: list[Tensor] = []
        for i in range(self.agg.depth):
            tokens, frame = self.agg._run_frame_block(tokens, b, w, t, c, i, (self.rope_sin, self.rope_cos))
            tokens = self.agg._run_inter_frame_attention_block(tokens, b, w, t, c, i)
            if i in self.agg.cached_layer_indices:
                cached.append(torch.cat([frame, tokens], dim=-1))
        return tuple(cached)


class CameraHeadAdapter(nn.Module):
    def __init__(self, camera_head: nn.Module) -> None:
        super().__init__()
        self.camera_head: Any = camera_head

    def forward(self, special_tokens: Tensor) -> Tensor:
        from loopmap.models.heads.camera_head import _apply_camera_activation

        ch = self.camera_head
        tokens = ch.token_norm(special_tokens)
        batch_size, num_frames, patch_token_start, _ = tokens.shape
        tokens = tokens.reshape(batch_size, num_frames * patch_token_start, -1)
        for block in ch.trunk:
            tokens = block(tokens, None)
        tokens = tokens.reshape(batch_size, num_frames, patch_token_start, -1)
        # Keep final pose regression & quaternion activation in FP32 to avoid 7-bit BF16 quaternion quantization (~0.45 deg/ULP).
        with torch.autocast(device_type=special_tokens.device.type, enabled=False):
            camera_tokens = ch.trunk_norm(tokens[:, :, 0].float())
            raw_output = ch.camera_branch(camera_tokens)
            return _apply_camera_activation(raw_output)


class DenseHeadAdapter(nn.Module):
    def __init__(self, dense_head: nn.Module, height: int, width: int, patch_token_start: int) -> None:
        super().__init__()
        from loopmap.models.heads.utils import create_uv_grid, position_grid_to_embed

        head: Any = cast(Any, dense_head)
        self.head: Any = head
        self.height, self.width, self.start = height, width, patch_token_start
        patch_size: int = int(head.patch_size)
        patch_h, patch_w = height // patch_size, width // patch_size
        device = next(dense_head.parameters()).device
        specs: list[tuple[int, int, int]] = [(int(proj.out_channels), patch_h, patch_w) for proj in head.projects]
        features: int = int(head.scratch.layer1_rn.out_channels)
        specs.append((features, patch_h * 4, patch_w * 4))
        self._pos_specs: list[tuple[int, int, int]] = list(dict.fromkeys(specs))
        with torch.no_grad():
            for idx, (channels, grid_h, grid_w) in enumerate(self._pos_specs):
                uv = create_uv_grid(grid_w, grid_h, aspect_ratio=width / height, dtype=torch.float32, device=device)
                embed = (position_grid_to_embed(uv, channels) * 0.1).permute(2, 0, 1)[None].contiguous()
                self.register_buffer(f"_pos_{idx}", embed)

    def forward(self, *cached: Tensor) -> Tensor:
        indices = self.head.intermediate_layer_idx
        outputs: list[Tensor | None] = [None] * (max(indices) + 1)
        for i, c in zip(sorted(indices), cached, strict=True):
            outputs[i] = c
        images = cached[0].new_empty(()).expand(1, cached[0].size(1), 3, self.height, self.width)
        pos_cache: dict[tuple[object, ...], Tensor] = {}
        for idx, (channels, grid_h, grid_w) in enumerate(self._pos_specs):
            buf: Tensor | None = self._buffers[f"_pos_{idx}"]
            assert buf is not None
            for dt in (torch.float32, torch.bfloat16, torch.float16):
                pos_cache[(channels, grid_h, grid_w, self.width, self.height, dt, buf.device, 0.1)] = buf.to(dtype=dt)
        return self.head._forward_impl(outputs, images, self.start, position_cache=pos_cache).squeeze(-1).float()


def build_qdq_plan(component: Component, onnx_model: ModelProto, calibration: LoopMapCalibration, config: LoopMapTrtConfig) -> QdqPlan:
    from trtkit.onnx_qdq import Fp8Attention, Fp8Conv, Fp8Linear, KeepPrecision, Nvfp4Linear, QdqPlan

    graph = onnx_model.graph
    producers = {out: n for n in graph.node for out in n.output}
    weights = {w.name for w in graph.initializer}
    count = sum(n.op_type == "Attention" for n in graph.node)
    depth = count // 2 if component == "aggregator" else count
    modules: dict[str, Fp8Linear | Nvfp4Linear | Fp8Conv | KeepPrecision] = {}
    for node in graph.node:
        if node.op_type not in ("MatMul", "Conv"):
            continue
        if (node.op_type == "Conv") != (component == "dense_head"):
            continue
        name = node.input[1]
        while name not in weights and name in producers and producers[name].input:
            name = producers[name].input[0]
        if name not in weights or not name.endswith(".weight"):
            continue
        key = name.removeprefix("inner.").removesuffix(".weight")
        if component == "dense_head":
            path = key.removeprefix("head.")
            cal_key = f"dense_head.{path}"
            if config.dense_precision == "fp8" and "output_conv" not in path and cal_key in calibration.input_amax:
                modules[key] = Fp8Conv(calibration.input_amax[cal_key] * LINEAR_INPUT_HEADROOM)
            else:
                modules[key] = KeepPrecision()
            continue
        path = key.removeprefix("agg.").removeprefix("encoder.").removeprefix(component + ".")
        enc_prec: LoopMapPrecision = config.precision if config.encoder_precision is None else config.encoder_precision
        precision = config.head_precision if component == "camera_head" else enc_prec if component == "image_encoder" else config.precision
        match = re.match(r"(?:inter_)?frame_blocks\.(\d+)\.", path)
        if component == "aggregator" and match:
            block_idx = int(match[1])
            remaining = depth - block_idx
            if remaining <= config.bf16_tail_blocks:
                precision = "bf16"
            elif precision == "nvfp4" and (
                block_idx < config.fp8_head_blocks
                or remaining <= config.fp8_tail_blocks
                or (config.nvfp4_mlp_only and ".mlp." not in path)
            ):
                precision = "fp8"
        if precision in ("bf16", "fp32"):
            modules[key] = KeepPrecision()
        else:
            limit = calibration.input_amax[f"{component}.{path}"] * LINEAR_INPUT_HEADROOM
            modules[key] = Nvfp4Linear(limit) if precision == "nvfp4" else Fp8Linear(limit)
    enc_prec_att: LoopMapPrecision = config.precision if config.encoder_precision is None else config.encoder_precision
    enc_fp8_att: bool = config.fp8_attention if config.encoder_fp8_attention is None else config.encoder_fp8_attention
    attention: list[Fp8Attention | KeepPrecision] = []
    for i in range(count):
        comp_prec = enc_prec_att if component == "image_encoder" else config.precision
        use_fp8_att = enc_fp8_att if component == "image_encoder" else config.fp8_attention
        if component == "camera_head" or not use_fp8_att or comp_prec == "bf16":
            attention.append(KeepPrecision())
            continue
        block = f"patch_embed.blocks.{i}" if component == "image_encoder" else f"{'inter_' if i % 2 else ''}frame_blocks.{i // 2}"
        name = f"{component}.{block}.attn"
        attention.append(Fp8Attention(name, calibration.attention_amax[name]))
    return QdqPlan(modules, tuple(attention), weight_device="cuda" if torch.cuda.is_available() else "cpu")


def preprocess_rgb_gpu(
    rgb: UInt8[ndarray, "H W 3"],
    *,
    mode: ImagePreprocessingMode,
    target_size: int,
    patch_size: int,
    device: torch.device,
    staging: list[Tensor] | None = None,
) -> Float32[Tensor, "1 1 3 H2 W2"]:
    h, w = rgb.shape[:2]
    if mode == "pad" and h > w:
        height, width = target_size, round(w * (target_size / h) / patch_size) * patch_size
    else:
        height, width = round(h * (target_size / w) / patch_size) * patch_size, target_size
    # In crop mode with portrait inputs, drop exact phase-aligned vertical margins before H2D + bicubic resize.
    if mode == "crop" and height > target_size:
        g = math.gcd(h, height)
        step_in, step_out = h // g, height // g
        k = max(0, ((height - target_size) // 2 - 2) // step_out)
        if k > 0:
            rgb = rgb[k * step_in : h - k * step_in]
            height -= 2 * k * step_out
    if staging is not None and device.type == "cuda":
        shape = rgb.shape
        if len(staging) != 2 or staging[0].shape != shape:
            staging[:] = [
                torch.empty(shape, dtype=torch.uint8, pin_memory=True),
                torch.empty(shape, dtype=torch.uint8, device=device),
            ]
        staging[0].copy_(torch.from_numpy(rgb))
        staging[1].copy_(staging[0], non_blocking=True)
        image = staging[1].permute(2, 0, 1)[None].float().mul_(1.0 / 255.0)
    else:
        image = torch.from_numpy(rgb).to(device, non_blocking=True).permute(2, 0, 1)[None].float().mul_(1.0 / 255.0)
    image = F.interpolate(image, (height, width), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
    if mode == "pad":
        dx, dy = target_size - width, target_size - height
        image = F.pad(image, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2), value=1.0)
    elif height > target_size:
        top = (height - target_size) // 2
        image = image[:, :, top : top + target_size]
    return image.unsqueeze(0).contiguous()


def _depth_scale_gpu(depths: Float32[Tensor, "D H W"], overlap: Sequence[PoseDepth]) -> Tensor:
    if not overlap:
        return depths.new_ones(())
    previous: list[PoseDepth] = list(overlap)[1 - len(depths) :]
    old: Tensor = torch.stack([d[::8, ::8] for _, d in previous]).float()
    new: Tensor = depths[:-1, ::8, ::8].float()
    ratios: Tensor = old / new
    valid: Tensor = (old > 0) & (new > 0) & torch.isfinite(ratios) & (ratios > 0)
    median: Tensor = ratios.masked_fill(~valid, torch.nan).nanmedian()
    return torch.where(torch.isfinite(median), median, depths.new_ones(()))


def _align_pose_cpu(
    poses_cpu: Float32[Tensor, "V 4 4"],
    overlap_poses_cpu: list[Tensor],
    scale_val: float,
    weights: Sequence[float] | Tensor | None = None,
) -> Float32[Tensor, "4 4"]:
    pose: Float32[Tensor, "4 4"] = torch.eye(4, dtype=torch.float32)
    if not overlap_poses_cpu:
        return pose
    source: Float64[Tensor, "V 4 4"] = poses_cpu.double()
    target: Float64[Tensor, "N 4 4"] = torch.stack(overlap_poses_cpu).double()
    n = target.shape[0]
    if weights is not None and len(weights) == n:
        w: Tensor = weights if isinstance(weights, Tensor) else torch.tensor(weights, dtype=torch.float64)
        w = w / w.sum()
        cross: Tensor = (w[:, None, None] * (target[:, :3, :3] @ source[:-1, :3, :3].mT)).sum(0)
        u, _, vh = torch.linalg.svd(cross)
        signs = torch.ones(3, dtype=u.dtype)
        signs[-1] = torch.where(torch.linalg.det(u @ vh) < 0, -1.0, 1.0)
        rotation: Tensor = (u * signs) @ vh
        centers: Tensor = scale_val * (source[:, :3, 3] @ rotation.T)
        translation: Tensor = (w[:, None] * (target[:, :3, 3] - centers[:-1])).sum(0)
    else:
        cross = (target[:, :3, :3] @ source[:-1, :3, :3].mT).sum(0)
        u, _, vh = torch.linalg.svd(cross)
        signs = torch.ones(3, dtype=u.dtype)
        signs[-1] = torch.where(torch.linalg.det(u @ vh) < 0, -1.0, 1.0)
        rotation = (u * signs) @ vh
        centers = scale_val * (source[:, :3, 3] @ rotation.T)
        translation = (target[:, :3, 3] - centers[:-1]).mean(0)
    pose[:3, :3] = (rotation @ source[-1, :3, :3]).float()
    pose[:3, 3] = (centers[-1] + translation).float()
    return pose


def _align_trt(
    poses: Float32[Tensor, "V 4 4"], depths: Float32[Tensor, "D H W"], overlap: deque[PoseDepth]
) -> tuple[Float32[Tensor, "4 4"], Float32[Tensor, "H W"], float]:
    if not overlap:
        return torch.eye(4, device=depths.device, dtype=torch.float32), depths[-1].clone(), 1.0
    scale_t: Tensor = _depth_scale_gpu(depths, overlap)
    scaled_depth: Tensor = depths[-1].float() * scale_t
    scale_val: float = float(scale_t.item())
    previous: list[PoseDepth] = list(overlap)[1 - len(poses) :]
    pose_cpu: Tensor = _align_pose_cpu(poses.detach().cpu(), [p.detach().cpu() for p, _ in previous], scale_val)
    return pose_cpu.to(depths.device, non_blocking=True), scaled_depth, scale_val


class _Fp32CameraHeadRuntime:
    """Exact FP32 PyTorch runtime for CameraHead (TensorRT 11 lacks FP32 IAttention kernels)."""

    def __init__(self, camera_head: nn.Module, shape: tuple[int, int, int, int], device: torch.device, *, use_cuda_graph: bool) -> None:
        self._adapter: nn.Module = CameraHeadAdapter(bake_masked_linears(camera_head)).to(device=device, dtype=torch.float32).eval().requires_grad_(False)
        self._device = device
        self._graph: torch.cuda.CUDAGraph | None = None
        self._inp: Tensor | None = None
        self._out: Tensor | None = None
        if use_cuda_graph and device.type == "cuda":
            self._inp = torch.zeros(shape, device=device, dtype=torch.float32)
            capture_stream = torch.cuda.Stream(device=device)
            capture_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(capture_stream), torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
                for _ in range(3):
                    _ = self._adapter(self._inp)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=capture_stream):
                    self._out = self._adapter(self._inp)
            torch.cuda.current_stream(device).wait_stream(capture_stream)
            self._graph = graph

    def __call__(self, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
        special = inputs["special_tokens"].float()
        if self._graph is not None and self._inp is not None and self._out is not None:
            self._inp.copy_(special)
            self._graph.replay()
            return {"pose_enc": self._out}
        with torch.autocast(device_type=self._device.type, enabled=False):
            return {"pose_enc": self._adapter(special)}

    def close(self) -> None:
        self._graph = None
        self._inp = None
        self._out = None
        self._adapter.cpu()


class LoopMapTrtStreamer:
    def __init__(
        self,
        config: LoopMapTrtConfig,
        *,
        mapper: LoopMapper | None = None,
        calibration: LoopMapCalibration | None = None,
        runtimes: dict[str, Runtime] | None = None,
    ) -> None:
        from loopmap import LoopMapper as Loader
        from loopmap.models.loopmap import LoopMap as Model

        self.config = config
        self.calibration = calibration
        if calibration is None and config.calibration_path is not None:
            self.calibration = read_loopmap_calibration(config.calibration_path)
        if mapper is None and config.weights_path is None:
            mapper = Loader.from_pretrained(
                LOOPMAP_REPO_ID,
                revision=LOOPMAP_CHECKPOINT_REVISION,
                local_files_only=config.local_files_only,
                device=config.device,
                accelerate="off",
                memory_efficient="off",
            )
        if mapper is not None:
            self.model = cast(Model, mapper.model)
        else:
            assert config.weights_path is not None
            model_cfg: dict[str, Any] = {
                "depth": config.aggregator_depth,
                "register_attention_block_indices": config.register_attention_block_indices,
                "cached_layer_indices": config.cached_layer_indices,
            }
            self.model = Model.from_checkpoint(config.weights_path, model_config=model_cfg, device=config.device)
        self.runtimes: dict[str, Runtime] = runtimes if runtimes is not None else {}
        self.injected = runtimes is not None
        history_len = -config.window_offsets[0] if config.window_offsets is not None else config.window_size - 1
        self.window: deque[tuple[Tensor, Tensor]] = deque(maxlen=history_len)
        self.overlap: deque[PoseDepth] = deque(maxlen=history_len)
        self._overlap_poses_cpu: deque[Tensor] = deque(maxlen=history_len)
        self._cam_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=torch.device(config.device))
            if config.device == "cuda" and torch.cuda.is_available() and not self.injected
            else None
        )
        self._rgb_staging: list[Tensor] = []
        self._tokens_buf: Tensor | None = None
        self._steady_align_w: Tensor | None = None
        if config.align_recency_decay > 0.0:
            offs = config.window_offsets[:-1] if config.window_offsets is not None else tuple(range(-(config.window_size - 1), 0))
            w_t = torch.tensor([math.exp(config.align_recency_decay * o) for o in offs], dtype=torch.float64)
            self._steady_align_w = w_t / w_t.sum()
        self.frame_index = 0
        self.resolution: tuple[int, int] | None = None

    def reset(self) -> None:
        self.window.clear()
        self.overlap.clear()
        self._overlap_poses_cpu.clear()
        self.frame_index = 0

    def _release(self) -> None:
        for runtime in self.runtimes.values():
            close = getattr(runtime, "close", None)
            if close is not None:
                close()
        self.runtimes = {}
        self._rgb_staging.clear()
        self._tokens_buf = None
        self.resolution = None

    def close(self) -> None:
        self.reset()
        self._release()
        self.model.cpu()

    @torch.inference_mode(False)
    def _build(self, h: int, w: int) -> None:
        from trtkit.artifacts import build_once
        from trtkit.tensorrt_runtime import TensorRtRuntime
        from trtkit.trt_builder import TrtBuildConfig, ensure_engine, files_content_hash

        cfg = self.config
        model = self.model
        cal = self.calibration
        enc_prec = cfg.precision if cfg.encoder_precision is None else cfg.encoder_precision
        if cal is None and (cfg.precision != "bf16" or enc_prec != "bf16" or cfg.head_precision == "fp8" or cfg.dense_precision == "fp8"):
            raise ValueError("Quantized engines require LoopMap calibration")
        tag = LOOPMAP_CHECKPOINT_REVISION if cfg.weights_path is None else files_content_hash([cfg.weights_path], cache_dir=cfg.cache_dir)
        digest = (
            hashlib.sha256(repr((cal.revision, sorted(cal.input_amax.items()), sorted(cal.attention_amax.items()))).encode()).hexdigest()[:12]
            if cal
            else "none"
        )
        views = cfg.window_size
        dv = min(views, cfg.dpt_views)
        grid = (h // cfg.patch_size, w // cfg.patch_size)
        s, c = model.patch_token_start, model.embed_dim
        t = s + grid[0] * grid[1]
        device = torch.device(cfg.device)
        names = [f"c{i}" for i in range(4)]
        enc_fp8_att = cfg.fp8_attention if cfg.encoder_fp8_attention is None else cfg.encoder_fp8_attention
        enc_suffix = f"{tag[:24]}-{h}x{w}-p{cfg.patch_size}-e{enc_prec}-attn{int(enc_fp8_att)}-{digest}"
        agg_suffix = (
            f"{tag[:24]}-d{cfg.aggregator_depth}-{views}-{h}x{w}-p{cfg.patch_size}"
            f"-{cfg.precision}-h{cfg.fp8_head_blocks}-fp8{cfg.fp8_tail_blocks}-bf16{cfg.bf16_tail_blocks}"
            f"-mlponly{int(cfg.nvfp4_mlp_only)}-attn{int(cfg.fp8_attention)}-{digest}"
        )
        cam_suffix = f"{tag[:24]}-{views}-{cfg.head_precision}-{digest}"
        dpt_suffix = f"{tag[:24]}-{h}x{w}-p{cfg.patch_size}-dv{dv}-{cfg.dense_precision}" + (f"-{digest}" if cfg.dense_precision == "fp8" else "")
        specs: list[tuple[str, str, nn.Module, dict[str, tuple[int, int, int, int]], list[str]]] = [
            ("encoder", enc_suffix, ImageEncoderAdapter(model.image_encoder), {"images": (1, 3, h, w)}, ["patches"]),
            ("aggregator", agg_suffix, AggregatorPassAdapter(model.aggregator, grid, device), {"tokens": (1, views, t, c)}, names),
            ("dense_head", dpt_suffix, DenseHeadAdapter(model.dense_head, h, w, s), {n: (1, dv, t, 2 * c) for n in names}, ["depth"]),
        ]
        if cfg.head_precision != "fp32":
            specs.insert(2, ("camera_head", cam_suffix, CameraHeadAdapter(model.camera_head), {"special_tokens": (1, views, s, 2 * c)}, ["pose_enc"]))
        with ExitStack() as cleanup:
            for key, comp_suffix, adapter, shapes, outputs in specs:
                path = cfg.cache_dir / f"{key}-{comp_suffix}.onnx"
                build_once(path, partial(self._export, key, adapter, shapes, outputs, path))
                options = TrtBuildConfig(
                    max_batch_size=1,
                    opt_batch_size=1,
                    builder_optimization_level=cfg.builder_optimization_level,
                    fp8_attention=((enc_fp8_att and enc_prec != "bf16") if key == "encoder" else (cfg.fp8_attention and cfg.precision != "bf16"))
                    and key in ("encoder", "aggregator"),
                )
                engine = ensure_engine(path, options, cache_dir=cfg.cache_dir)
                runtime = TensorRtRuntime(engine, use_cuda_graph=cfg.use_cuda_graph)
                self.runtimes[key] = runtime
                cleanup.callback(runtime.close)
            if cfg.head_precision == "fp32":
                cam_runtime = _Fp32CameraHeadRuntime(
                    model.camera_head, (1, views, s, 2 * c), device, use_cuda_graph=cfg.use_cuda_graph
                )
                self.runtimes["camera_head"] = cam_runtime
                cleanup.callback(cam_runtime.close)
            cleanup.pop_all()

    def _export(self, key: str, adapter: nn.Module, shapes: dict[str, tuple[int, int, int, int]], outputs: list[str], path: Path) -> None:
        from tempfile import TemporaryDirectory

        import onnx
        from trtkit.onnx_export import export_onnx
        from trtkit.onnx_qdq import quantize_qdq, save_with_external_data

        cfg = self.config
        enc_prec = cfg.precision if cfg.encoder_precision is None else cfg.encoder_precision
        quantize = (
            cfg.dense_precision == "fp8"
            if key == "dense_head"
            else cfg.head_precision == "fp8"
            if key == "camera_head"
            else (enc_prec != "bf16" if key == "encoder" else cfg.precision != "bf16")
        )
        export_compute: torch.dtype | None = None if (key == "camera_head" and cfg.head_precision == "fp32") else torch.bfloat16
        examples = tuple(torch.zeros(shape, device=cfg.device) for shape in shapes.values())
        with TemporaryDirectory(dir=path.parent) as directory:
            raw = Path(directory) / "raw.onnx"
            baked_adapter = bake_masked_linears(adapter)
            if export_compute is None:
                baked_adapter = baked_adapter.float()
            export_onnx(
                baked_adapter,
                examples,
                raw,
                input_names=list(shapes),
                output_names=outputs,
                compute_dtype=export_compute,
                opset_version=23,
            )
            graph = onnx.load(raw)
            if quantize:
                assert self.calibration is not None
                component = cast(Component, "image_encoder" if key == "encoder" else key)
                plan = build_qdq_plan(component, graph, self.calibration, cfg)
                quantize_qdq(graph, plan)
            # Re-saving via save_with_external_data keeps tiny constants (<1 KB, e.g. DenseHead pos_embed
            # scalars/vectors) inline so TensorRT never rejects external-data FP64/small initializers.
            save_with_external_data(graph, path)

    def _steady(self, original: Tensor) -> tuple[Tensor, Tensor]:
        model = self.model
        original = original.float()
        aggregate = self.runtimes["aggregator"]
        outputs = aggregate({"tokens": original})
        for _ in range(1, self.config.loops):
            # Runtime outputs alias persistent buffers overwritten by the next pass.
            latent = outputs["c3"][..., model.embed_dim :].clone()
            with torch.autocast(device_type=original.device.type, enabled=False):
                current = model._fuse_tokens(original, latent.float())
            outputs = aggregate({"tokens": current})
        last = outputs["c3"]
        dv = min(self.config.dpt_views, self.config.window_size)
        special = last[:, :, : model.patch_token_start].float().contiguous()
        cam_stream = self._cam_stream
        if cam_stream is not None and original.is_cuda:
            main_stream = torch.cuda.current_stream(original.device)
            cam_stream.wait_stream(main_stream)
            special.record_stream(cam_stream)
            with torch.cuda.stream(cam_stream):
                pose = self.runtimes["camera_head"]({"special_tokens": special})["pose_enc"]
            depth = self.runtimes["dense_head"]({f"c{i}": outputs[f"c{i}"][:, -dv:].float().contiguous() for i in range(4)})["depth"]
            main_stream.wait_stream(cam_stream)
        else:
            pose = self.runtimes["camera_head"]({"special_tokens": special})["pose_enc"]
            depth = self.runtimes["dense_head"]({f"c{i}": outputs[f"c{i}"][:, -dv:].float().contiguous() for i in range(4)})["depth"]
        return pose, depth

    @torch.inference_mode()
    def step(self, rgb: UInt8[ndarray, "H W 3"]) -> LiveFrameResult:
        from loopmap.models.loopmap import LatentReplayInputs
        from loopmap.utils.camera import closed_form_inverse_se3, encoding_to_camera

        cfg = self.config
        model = self.model
        if cfg.gpu_preprocess:
            image = preprocess_rgb_gpu(
                rgb,
                mode=cfg.preprocessing_mode,
                target_size=cfg.input_size,
                patch_size=cfg.patch_size,
                device=torch.device(cfg.device),
                staging=self._rgb_staging,
            )
        else:
            image = (
                preprocess_images([rgb], mode=cfg.preprocessing_mode, target_size=cfg.input_size, patch_size=cfg.patch_size)
                .images[None]
                .to(cfg.device)
            )
        h, w = image.shape[-2:]
        if self.resolution != (h, w):
            if self.window:
                raise ValueError("Model input resolution changed during the stream")
            if not self.injected:
                self._release()
                self._build(h, w)
            self.resolution = (h, w)
        n_hist = len(self.window)
        sel_indices = list(range(n_hist)) if cfg.window_offsets is None else [n_hist + o for o in cfg.window_offsets[:-1] if n_hist + o >= 0]
        views = len(sel_indices) + 1
        steady = views == cfg.window_size
        patches = self.runtimes["encoder"]({"images": image[0]})["patches"].clone() if steady else model.image_encoder(image)
        if steady:
            s_tok = model.patch_token_start
            t_total = s_tok + patches.shape[1]
            if self._tokens_buf is None or self._tokens_buf.shape != (1, views, t_total, patches.shape[-1]):
                buf = torch.empty((1, views, t_total, patches.shape[-1]), device=patches.device, dtype=torch.float32)
                buf[0, :, :s_tok].copy_(model.special_tokens(1, views).to(device=patches.device, dtype=torch.float32))
                self._tokens_buf = buf
            for out_i, win_i in enumerate(sel_indices):
                self._tokens_buf[0, out_i, s_tok:].copy_(self.window[win_i][0][0])
            self._tokens_buf[0, -1, s_tok:].copy_(patches[0])
            encoding, depths = self._steady(self._tokens_buf)
        else:
            tokens = torch.cat([*(self.window[i][0] for i in sel_indices), patches])
            original = torch.cat([model.special_tokens(1, views).to(tokens), tokens], dim=1).unsqueeze(0)
            images = torch.cat([*(self.window[i][1] for i in sel_indices), image], dim=1)
            replay = LatentReplayInputs(original_tokens=original)
            layers, start, latent = model.refine_latent_once(images, replay, None, retained_outputs="dense")
            for _ in range(1, cfg.loops):
                layers, start, latent = model.refine_latent_once(images, replay, latent, retained_outputs="dense")
            encoding, depths = model.decode_refinement(images, layers, start)
        depths_v: Tensor = depths[0].float()
        sel_overlap: list[PoseDepth] = [self.overlap[i] for i in sel_indices]
        scale_t: Tensor = _depth_scale_gpu(depths_v, sel_overlap)
        depth: Tensor = depths_v[-1] * scale_t if sel_overlap else depths_v[-1].clone()
        packet_cpu: Tensor = torch.cat([encoding.reshape(-1).float(), scale_t.reshape(1)]).cpu()
        scale: float = float(packet_cpu[-1].item())
        encoding_cpu: Tensor = packet_cpu[:-1].reshape(encoding.shape)
        extrinsics, intrinsics = encoding_to_camera(encoding_cpu, (h, w))
        assert intrinsics is not None
        poses_cpu = cast(Tensor, closed_form_inverse_se3(extrinsics.reshape(-1, 3, 4)))
        poses_cpu = cast(Tensor, closed_form_inverse_se3(poses_cpu[:1, :3, :])) @ poses_cpu
        matrix_cpu = intrinsics[0, -1].float().clone()
        matrix_cpu[:2, 2] += 0.5
        align_weights: Sequence[float] | Tensor | None = None
        if cfg.align_recency_decay > 0.0 and sel_indices:
            if steady and self._steady_align_w is not None:
                align_weights = self._steady_align_w
            else:
                align_weights = [math.exp(-cfg.align_recency_decay * (n_hist - i)) for i in sel_indices]
        pose_cpu: Tensor = _align_pose_cpu(poses_cpu, [self._overlap_poses_cpu[i] for i in sel_indices], scale, weights=align_weights)
        device = depths_v.device
        pose: Tensor = pose_cpu.to(device, non_blocking=True)
        matrix: Tensor = matrix_cpu.to(device, non_blocking=True)
        result = LiveFrameResult(self.frame_index, pose, depth, matrix, views, cfg.loops, scale)
        self.window.append((patches, image))
        self.overlap.append((pose, depth))
        self._overlap_poses_cpu.append(pose_cpu)
        self.frame_index += 1
        return result
