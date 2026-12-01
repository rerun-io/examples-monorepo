"""Train a reduced hand model on mix-1 ground truth and its deployed teacher, then export it to RKNN's ONNX interface."""

import copy
import io
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional as F

from handtrack.apis.train import RerunStreamSettings, StreamSettings, build_source
from handtrack.data.augment import DetNetAugment
from handtrack.data.batches import BatchSource, DetNetBatch, KeyNetBatch
from handtrack.models.blocks import InvertedResidual
from handtrack.models.detnet import DetNetF, DetNetOutput, detnet_loss
from handtrack.models.keynet import KeyNetOutput, keynet_from_state, keynet_loss
from handtrack.models.onnx_graphs import DetNetGraph, KeyNetGraph, export_graph, read_checked_state
from handtrack.train.checkpoint import atomic_write


@dataclass(frozen=True)
class Config:
    net: Literal["detnet", "keynet"]
    weights: Path
    """Current teacher checkpoint (.weights.pt with checksum, or .safetensors)."""
    output: Path
    """Static batch-one ONNX. A resumable .train.pt is written alongside it."""
    catalog_url: str
    """Mix-1 training catalog. HOT3D is evaluation only."""
    steps: int = 50_000
    batch: int = 128
    checkpoint_every: int = 1_000
    resume: bool = False
    detector_width: Literal[160, 128] = 160
    """128 fine-tunes the full detector on 128x96 inputs. The teacher always sees 160x120."""

    def __post_init__(self) -> None:
        if self.net == "keynet" and self.detector_width != 160:
            raise ValueError("detector_width applies only to DetNet")
        if self.steps < 1 or self.checkpoint_every < 1 or self.batch < 4 or self.batch % 4:
            raise ValueError("steps and checkpoint_every must be positive and batch must divide into four equal dataset shares")


def resize_detector(image: Tensor) -> Tensor:
    """Area-average 160x120 to 128x96 with the same pixel footprints as OpenCV INTER_AREA."""
    weight = image.new_tensor([0.8, 0.6, 0.4, 0.2])
    for axis in (-1, -2):
        groups = image.transpose(axis, -1).unflatten(-1, (-1, 5))
        image = (groups[..., :-1] * weight + groups[..., 1:] * (1 - weight)).flatten(-2).transpose(axis, -1)
    return image.contiguous(memory_format=torch.channels_last)


def objective(batch: DetNetBatch | KeyNetBatch, heads: tuple[Tensor, ...], targets: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
    """Mix-1's labeled loss plus supervision from the teacher on the identical augmented draw."""
    if isinstance(batch, DetNetBatch):
        center, radius, presence = heads
        sup = detnet_loss(DetNetOutput(center, radius, presence), batch.circle, batch.presence, batch.presence_mask, batch.circle_mask,
                          circle_weight=100.0, presence_weight=10.0).total
        # A soft target keeps the confidence information between 0 and 1. Teacher circles matter where it sees a hand.
        confidence = targets[2].sigmoid()
        error = (center - targets[0]).square().sum(-1) + (radius - targets[1]).square()
        kd = 100.0 * (confidence * error).sum() / (3 * confidence.sum().clamp_min(1)) + 10.0 * F.binary_cross_entropy_with_logits(presence, confidence)
    else:
        heatmaps, distance, presence, pinch = heads
        out = KeyNetOutput(heatmaps, distance, presence.flatten(), pinch_logit=pinch.flatten())
        sup = keynet_loss(out, batch.heatmaps, batch.distance, batch.presence, batch.positive, batch.presence_mask, 4.5, heatmap_reduction="pixel_sum").total
        # The heatmap and depth targets use the same per-landmark pixel sums as the supervised mix-1 loss.
        kd = (heatmaps - targets[0]).square().sum((-1, -2)).mean() + 0.05 * (distance - targets[1]).square().sum(-1).mean()
        kd = kd + 4.5 * F.binary_cross_entropy_with_logits(presence, targets[2].sigmoid()) + F.binary_cross_entropy_with_logits(pinch, targets[3].sigmoid())
    return sup, kd


def train(config: Config, source: BatchSource) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    teacher: nn.Module
    state = load_file(config.weights) if config.weights.suffix == ".safetensors" else read_checked_state(config.weights)[0]
    if config.net == "detnet":
        detector = DetNetF()
        detector.load_state_dict(state)
        teacher = DetNetGraph(detector, pooled=True)
        image = torch.zeros(1, 1, config.detector_width * 3 // 4, config.detector_width)
        example, inputs, outputs = (image,), ["image"], ["center", "radius", "presence_logit"]
    else:
        teacher = KeyNetGraph(keynet_from_state(state))
        example = (torch.zeros(1, 1, 96, 96), torch.zeros(1, 63))
        inputs, outputs = ["crop", "keypoints"], ["heatmaps", "distance", "presence_logit", "pinch_logit"]
    nn.utils.convert_conv2d_weight_memory_format(teacher.eval().to(device), torch.channels_last)
    student = copy.deepcopy(teacher)
    if config.detector_width == 160:
        for name, block in list(student.named_modules()):
            if isinstance(block, InvertedResidual) and block.residual:
                student.set_submodule(name, nn.Identity())
    student.train()
    lr = 0.003 if config.net == "detnet" else 0.005
    optimizer = torch.optim.SGD(student.parameters(), lr=lr, momentum=0.9, foreach=True)
    checkpoint = config.output.with_suffix(".train.pt")
    config.output.parent.mkdir(parents=True, exist_ok=True)
    start = 0
    if config.resume:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        student.load_state_dict(saved["student"])
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["step"]
    source.start_epoch(start // config.checkpoint_every)
    freeze_bn_step = max(start + 1, 1_001)
    tick = time.monotonic()
    try:
        for step in range(start + 1, config.steps + 1):
            if config.net == "keynet" and step == freeze_bn_step:
                # Removing residual blocks changes activations. Collect fresh BN statistics before mix-1's frozen-BN phase.
                for layer in student.modules():
                    if isinstance(layer, nn.BatchNorm2d | nn.BatchNorm1d):
                        layer.eval()
            batch: DetNetBatch | KeyNetBatch | None = source.next_detnet_batch() if config.net == "detnet" else source.next_keynet_batch()
            if isinstance(batch, DetNetBatch):
                args = (batch.pooled.contiguous(memory_format=torch.channels_last),)
            elif isinstance(batch, KeyNetBatch):
                args = (batch.crops.contiguous(memory_format=torch.channels_last), batch.keypoints)
            else:
                raise RuntimeError(f"training source exhausted at step {step}")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    targets = tuple(v.float() for v in teacher(*args))
                if config.net == "detnet" and config.detector_width == 128:
                    args = (resize_detector(args[0]),)
                heads = tuple(v.float() for v in student(*args))
            sup, kd = objective(batch, heads, targets)
            loss = sup + kd
            optimizer.param_groups[0]["lr"] = lr * min(step / 500, 1.0) * (1 + math.cos(math.pi * step / config.steps)) / 2
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 10.0)
            optimizer.step()
            if step % 100 == 0:
                print(f"step {step} supervised {sup.item():.5f} distillation {kd.item():.5f} steps/s {100/(time.monotonic()-tick):.2f}", flush=True)
                tick = time.monotonic()
            if step % config.checkpoint_every == 0 or step == config.steps:
                if not bool(loss.detach().isfinite()):
                    raise ValueError(f"non-finite training loss at step {step}")
                buffer = io.BytesIO()
                torch.save({"step": step, "student": student.state_dict(), "optimizer": optimizer.state_dict()}, buffer)
                atomic_write(checkpoint, buffer.getvalue())
                path = config.output.with_suffix(".partial.onnx")
                export_graph(copy.deepcopy(student).cpu().eval(), example, path, inputs, outputs, False, 17)
                path.replace(config.output)
                print(f"checkpoint {step} {config.output}", flush=True)
    finally:
        source.close()


def main(config: Config) -> None:
    rerun = RerunStreamSettings(catalog_url=config.catalog_url, holdout=Path(__file__).resolve().parents[2] / "configs/detector_holdout.json",
                                epoch_steps=config.steps, pool_capacity=8_192, min_fill=512)
    settings = StreamSettings(detnet_batch=config.batch, keynet_batch=config.batch, upright=True, detnet_augment=DetNetAugment(enabled=True),
                              keynet_negative_margin=0.25, rerun=rerun)
    train(config, build_source(settings, "training", config.net, "cuda:0"))
