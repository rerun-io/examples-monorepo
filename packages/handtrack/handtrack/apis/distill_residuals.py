"""Fit a shorter detector or keypoint net to the current teacher on real catalog training frames."""

import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import rerun as rr
import torch
from safetensors.torch import load_file
from torch import Tensor, nn

from handtrack.data.catalog import list_segments, select_split
from handtrack.data.keynet_rerun import stream_cuts
from handtrack.data.rerun_source import nvdec_producer, source_spec
from handtrack.data.stream import KeyNetAugment
from handtrack.models.blocks import InvertedResidual
from handtrack.models.detnet import DetNetF
from handtrack.models.keynet import keynet_from_state
from handtrack.models.onnx_graphs import DetNetGraph, KeyNetGraph, export_graph, read_checked_state


@dataclass(frozen=True)
class Config:
    net: Literal["detnet", "keynet"]
    weights: Path
    """Current teacher checkpoint (.weights.pt with checksum, or .safetensors)."""
    output: Path
    """Static batch-one ONNX for the RKNN converter."""
    catalog_url: str
    """Training catalog containing UmeTrack and SHOW3D."""


def training_inputs(config: Config, device: torch.device) -> tuple[Tensor, ...]:
    images: list[Tensor] = []
    priors: list[Tensor] = []
    client = rr.catalog.CatalogClient(config.catalog_url)
    for index, name in enumerate(("dataforge-umetrack", "dataforge-show3d")):
        train = select_split(list_segments(client.get_dataset(name), name), "train")
        ids = sorted(s.segment_id for s in train if name != "dataforge-umetrack" or s.domain == "real")
        if not ids:
            raise ValueError(f"{name}: no training episodes")
        for seed, segment in enumerate(sorted(random.Random(0).sample(ids, min(16, len(ids))))):
            count = 0
            if config.net == "detnet":
                stream = nvdec_producer(source_spec(name, index, True), [segment], catalog_url=config.catalog_url, device=device,
                                        chunk=128, fetch_block_size=128)
                for frames in stream(0):
                    images.append(frames.pooled[::4].clone())
                    count += len(images[-1])
                    if count >= 256:
                        break
            else:
                cuts = stream_cuts(name, index, [segment], catalog_url=config.catalog_url, device=device,
                                   augments=[KeyNetAugment()], seed=seed, chunk=16, fetch_block_size=64)
                for crops, _, _ in cuts(0):
                    images.append(crops.crops[::4].clone())
                    priors.append(crops.keypoints[::4].clone())
                    count += len(images[-1])
                    if count >= 256:
                        break
    image = (torch.cat(images)[:, None].float() / 255).contiguous(memory_format=torch.channels_last)
    return (image, torch.cat(priors)) if priors else (image,)


def main(config: Config) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    inputs = training_inputs(config, device)
    state = load_file(config.weights) if config.weights.suffix == ".safetensors" else read_checked_state(config.weights)[0]
    teacher: nn.Module
    if config.net == "detnet":
        detector = DetNetF()
        detector.load_state_dict(state)
        teacher = DetNetGraph(detector, pooled=True)
        input_names, output_names = ["image"], ["center", "radius", "presence_logit"]
    else:
        teacher = KeyNetGraph(keynet_from_state(state))
        input_names, output_names = ["crop", "keypoints"], ["heatmaps", "distance", "presence_logit", "pinch_logit"]
    nn.utils.convert_conv2d_weight_memory_format(teacher.eval().to(device), torch.channels_last)
    student = copy.deepcopy(teacher)
    for name, block in list(student.named_modules()):
        if isinstance(block, InvertedResidual) and block.residual:
            student.set_submodule(name, nn.Identity())
    count = len(inputs[0])
    with torch.no_grad():
        batches = [teacher(*(x[i : i + 64] for x in inputs)) for i in range(0, count, 64)]
        targets = [torch.cat(head) for head in zip(*batches, strict=True)]
        scales = [target.square().mean().clamp_min(1e-4) for target in targets]
    student.train()
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.00025)
    for step in range(1500):
        rows = torch.randint(count, (48,), device=device)
        outputs = student(*(x[rows] for x in inputs))
        loss = torch.stack([(value - target[rows]).square().mean() / scale for value, target, scale in zip(outputs, targets, scales, strict=True)]).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1000:
            for group in optimizer.param_groups:
                group["lr"] = 0.00008
    export_graph(student.eval().cpu(), tuple(x[:1].cpu() for x in inputs), config.output, input_names, output_names, False, 17)
