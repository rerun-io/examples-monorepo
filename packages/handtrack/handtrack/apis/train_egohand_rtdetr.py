"""Tyro entry point: fine-tune the EgoHand RT-DETR hand detector (transformers RTDetrV2, r18vd, 3 labels) on the shared batch contract.

``--model`` picks the network (``egohand``: the stock EgoHand weights; ``coco``: COCO RT-DETRv2-R18 with a fresh 3-class head; ``random-r18``:
random init, for tests). ``--data`` picks the batches (``synthetic``: coloured boxes on noise, for the loop's end-to-end test).
"""
import itertools
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
from jaxtyping import Float32, Int64
from serde import serde
from serde.json import to_json
from torch import Tensor
from transformers import RTDetrV2ForObjectDetection

from handtrack.train.rtdetr_augment import LEFT, RIGHT, AugmentSettings, DetectorBatch
from handtrack.train.rtdetr_loop import RTDetrTrainer, TrainSettings


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Config:
    """One fine-tuning run; ``run_root/run_name`` holds train.jsonl, last.pt, best.pt and best_ema/."""

    run_name: str = "smoke"
    run_root: Path = field(default_factory=lambda: Path.home() / "egohand-rtdetr-runs")
    export_dir: Path | None = None
    """When set, the best EMA weights are copied to ``export_dir/run_name/best_ema`` (e.g. the NAS checkpoints folder)."""
    model: Literal["egohand", "coco", "random-r18"] = "egohand"
    data: Literal["synthetic", "catalog"] = "synthetic"
    """``catalog``: GSI RoboCap-10k + Gen-HumanEgo from the catalog (``handtrack.data.rtdetr_batches``), 50/50 per batch."""
    catalog_url: str = "rerun+http://127.0.0.1:51235"
    holdout: Path = Path("/mnt/nas/ssd-8tb/scratch/egohand-rtdetr-ft/holdout.json")
    """Frozen ``DetectorHoldout``: held-out episodes and the fixed validation frames."""
    curation_dir: Path = Path("/mnt/nas/ssd-8tb/scratch/egohand-rtdetr-ft/curations")
    """Frozen per-dataset frame samples (written on first use)."""
    epoch: int = 0
    """Shuffle epoch of the catalog producers; pass a new one on resume so the order differs."""
    batch_size: int = 16
    image_size: int = 640
    val_batches: int = 8
    """Synthetic data: batches in the fixed validation set."""
    synthetic_pool: int = 8
    """Synthetic data: training batches made once and cycled (augmentation still varies them), so data costs nothing and the step
    ceiling shows."""
    device: str = "cuda:0"
    resume: bool = False
    """Continue ``run_root/run_name/last.pt`` (model, EMA, AdamW, step, history)."""
    train: TrainSettings = field(default_factory=TrainSettings)
    augment: AugmentSettings = field(default_factory=AugmentSettings)


def random_rtdetr_r18() -> RTDetrV2ForObjectDetection:
    """RT-DETRv2 with the r18vd layout (basic blocks, 3 decoder layers) and random weights: a stand-in for tests."""
    from transformers import RTDetrResNetConfig, RTDetrV2Config

    # out_features is a BackboneConfigMixin kwarg the stubs do not see.
    backbone: RTDetrResNetConfig = RTDetrResNetConfig(depths=[2, 2, 2, 2], hidden_sizes=[64, 128, 256, 512], layer_type="basic",
                                                      downsample_in_bottleneck=True, out_features=["stage2", "stage3", "stage4"])  # pyrefly: ignore[unexpected-keyword]
    config: RTDetrV2Config = RTDetrV2Config(backbone_config=backbone, encoder_in_channels=[128, 256, 512], hidden_expansion=0.5, decoder_layers=3,
                                            id2label={0: "unused", LEFT: "left_hand", RIGHT: "right_hand"})
    return RTDetrV2ForObjectDetection(config)


def synthetic_batch(batch_size: int, size: int, device: torch.device, generator: torch.Generator) -> DetectorBatch:
    """Noise images with one to three solid boxes: red-ish = left (1), green-ish = right (2); learnable, so the loss must fall."""
    pixels: Float32[Tensor, "b 3 h w"] = torch.rand(batch_size, 3, size, size, device=device, generator=generator) * 0.3 + 0.35
    labels: list[dict[str, Tensor]] = []
    visible: list[Int64[Tensor, " n"]] = []
    for index in range(batch_size):
        count: int = int(torch.randint(1, 4, (1,), generator=generator, device=device))
        sizes: Float32[Tensor, "n 2"] = torch.rand(count, 2, generator=generator, device=device) * 0.3 + 0.08
        centres: Float32[Tensor, "n 2"] = sizes / 2 + torch.rand(count, 2, generator=generator, device=device) * (1 - sizes)
        classes: Int64[Tensor, " n"] = torch.randint(LEFT, RIGHT + 1, (count,), generator=generator, device=device)
        for (cx, cy), (w, h), side in zip(centres.tolist(), sizes.tolist(), classes.tolist(), strict=True):
            x0, x1, y0, y1 = int((cx - w / 2) * size), int((cx + w / 2) * size), int((cy - h / 2) * size), int((cy + h / 2) * size)
            colour: list[float] = [0.9, 0.1, 0.1] if side == LEFT else [0.1, 0.9, 0.1]
            pixels[index, :, y0:y1, x0:x1] = torch.tensor(colour, device=device)[:, None, None]
        labels.append({"class_labels": classes, "boxes": torch.cat([centres, sizes], dim=1)})
        visible.append(torch.randint(5, 22, (count,), generator=generator, device=device))
    return DetectorBatch(pixels, labels, visible)


def build_model(config: Config) -> RTDetrV2ForObjectDetection:
    """The network named by ``config.model``."""
    match config.model:
        case "random-r18":
            return random_rtdetr_r18()
        case "egohand" | "coco":
            from handtrack.models.egohand_rtdetr import build_egohand_rtdetr

            return build_egohand_rtdetr(init=config.model)


def build_data(config: Config, device: torch.device) -> tuple[Iterator[DetectorBatch], Callable[[], Iterable[DetectorBatch]]]:
    """(endless training batches, a callable returning a fresh pass over the fixed validation batches) named by ``config.data``."""
    match config.data:
        case "synthetic":
            validation_generator: torch.Generator = torch.Generator(device=device).manual_seed(12345)
            validation: list[DetectorBatch] = [synthetic_batch(config.batch_size, config.image_size, device, validation_generator)
                                               for _ in range(config.val_batches)]
            generator: torch.Generator = torch.Generator(device=device).manual_seed(config.train.seed + 1)
            pool: list[DetectorBatch] = [synthetic_batch(config.batch_size, config.image_size, device, generator) for _ in range(config.synthetic_pool)]
            return itertools.cycle(pool), lambda: validation
        case "catalog":
            from rerun.catalog import CatalogClient
            from serde.json import from_json

            from handtrack.data.rtdetr_batches import (
                DetectorHoldout,
                DetectorImages,
                RtdetrBatches,
                select_images,
                to_batch,
                training_producers,
                validation_images,
            )

            client: CatalogClient = CatalogClient(config.catalog_url)
            holdout: DetectorHoldout = from_json(DetectorHoldout, config.holdout.read_text())
            held: list[DetectorImages] = list(validation_images(client, holdout, device=device).values())  # uint8 on the host

            def validation_batches() -> Iterator[DetectorBatch]:
                for images in held:
                    for start in range(0, len(images.keys), config.batch_size):
                        part = to_batch(select_images(images, torch.arange(start, min(start + config.batch_size, len(images.keys)))).to(device))
                        yield DetectorBatch(part.pixel_values, part.labels, part.visible)

            producers, shares = training_producers(client, holdout, config.curation_dir, device=device, producers_per_dataset=1,
                                                   fetch_block_size=256, epoch=config.epoch)
            stream: RtdetrBatches = RtdetrBatches(producers, batch_size=config.batch_size, shares=shares, pool=512, seed=config.train.seed + config.epoch)
            return (DetectorBatch(b.pixel_values, b.labels, b.visible) for b in stream), validation_batches


def main(config: Config) -> None:
    device: torch.device = torch.device(config.device)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    run_dir: Path = config.run_root / config.run_name
    trainer: RTDetrTrainer = RTDetrTrainer(build_model(config), config.train, config.augment, run_dir, config.device, export_dir=config.export_dir,
                                           config_json=to_json(config), resume=config.resume)
    batches, validation = build_data(config, device)
    state = trainer.run(batches, validation)
    print(f"done at step {state.step}; best {state.best}; run dir {run_dir}", flush=True)
