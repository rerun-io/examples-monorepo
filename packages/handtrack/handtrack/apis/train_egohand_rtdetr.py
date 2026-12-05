"""Tyro entry point: fine-tune the EgoHand RT-DETR hand detector (stock EgoHand weights in transformers RTDetrV2) on GSI RoboCap-10k
and Gen-HumanEgo from the catalog (``handtrack.data.rtdetr_batches``), 50/50 per batch."""
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import torch
from rerun.catalog import CatalogClient
from serde import serde
from serde.json import from_json, to_json

from handtrack.apis.train import DetectorHoldout, training_segments
from handtrack.data.rtdetr_batches import (
    DETECTOR_LABELS,
    DetectorImages,
    RtdetrBatches,
    select_images,
    to_batch,
    training_producers,
    validation_images,
)
from handtrack.models.egohand_rtdetr import build_egohand_rtdetr
from handtrack.train.rtdetr_augment import AugmentSettings, DetectorBatch
from handtrack.train.rtdetr_loop import RTDetrTrainer, TrainSettings


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Config:
    """One fine-tuning run; ``run_root/run_name`` holds train.jsonl, last.pt, best.pt and best_ema/."""

    run_name: str = "smoke"
    run_root: Path = field(default_factory=lambda: Path.home() / "egohand-rtdetr-runs")
    catalog_url: str = "rerun+http://127.0.0.1:51235"
    holdout: Path = Path("configs/detector_holdout_rtdetr.json")
    """Frozen ``apis.train.DetectorHoldout``: held-out episodes, GSI shards, Gen-HumanEgo sessions and the fixed validation frames."""
    curation_dir: Path = Path("/mnt/nas/ssd-8tb/scratch/egohand-rtdetr-ft/curations")
    """Frozen per-dataset frame samples (written on first use)."""
    epoch: int = 0
    """Shuffle epoch of the catalog producers; pass a new one on resume so the order differs."""
    batch_size: int = 16
    device: str = "cuda:0"
    resume: bool = False
    """Continue ``run_root/run_name/last.pt`` (model, EMA, AdamW, step, history)."""
    train: TrainSettings = field(default_factory=TrainSettings)
    augment: AugmentSettings = field(default_factory=AugmentSettings)


def main(config: Config) -> None:
    device: torch.device = torch.device(config.device)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    run_dir: Path = config.run_root / config.run_name
    trainer: RTDetrTrainer = RTDetrTrainer(build_egohand_rtdetr(), config.train, config.augment, run_dir, config.device,
                                           config_json=to_json(config), resume=config.resume)
    client: CatalogClient = CatalogClient(config.catalog_url)
    holdout: DetectorHoldout = from_json(DetectorHoldout, config.holdout.read_text())
    segments: dict[str, list[str]] = {name: training_segments(client.get_dataset(name=name), name, holdout) for name in DETECTOR_LABELS}
    held: list[DetectorImages] = list(validation_images(client, holdout.validation, device=device).values())  # uint8 on the host

    def validation_batches() -> Iterator[DetectorBatch]:
        for images in held:
            for start in range(0, len(images.keys), config.batch_size):
                yield to_batch(select_images(images, torch.arange(start, min(start + config.batch_size, len(images.keys)))).to(device))

    producers = training_producers(client, segments, config.curation_dir, device=device, fetch_block_size=256, epoch=config.epoch)
    batches: RtdetrBatches = RtdetrBatches(producers, batch_size=config.batch_size, pool=512, seed=config.train.seed + config.epoch)
    state = trainer.run(batches, validation_batches)
    print(f"done at step {state.step}; best {state.best}; run dir {run_dir}", flush=True)
