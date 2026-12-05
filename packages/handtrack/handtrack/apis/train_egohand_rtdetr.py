"""Tyro entry point: fine-tune the EgoHand RT-DETR hand detector (stock EgoHand weights in transformers RTDetrV2) on GSI RoboCap-10k
and Gen-HumanEgo from the catalog (``handtrack.data.rtdetr_batches``), 50/50 per batch."""
import threading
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
    """One fine-tuning run; ``run_root/run_name`` holds train.jsonl, last.pt and best_ema/. The defaults are the shipped long-70k run's."""

    run_name: str = "egohand-rtdetr"
    run_root: Path = field(default_factory=lambda: Path.home() / "egohand-rtdetr-runs")
    catalog_url: str = "rerun+http://127.0.0.1:51235"
    holdout: Path = Path("configs/detector_holdout_rtdetr.json")
    """Frozen ``apis.train.DetectorHoldout``: held-out episodes, GSI shards, Gen-HumanEgo sessions and the fixed validation frames."""
    curation_dir: Path = field(default_factory=lambda: Path.home() / "egohand-rtdetr-runs" / "curations")
    """Frozen per-dataset frame samples, written on first use (seeded: the same training episodes give the same sample)."""
    batch_size: int = 32
    device: str = "cuda:0"
    resume: bool = False
    """Continue ``run_root/run_name/last.pt`` (model, EMA, AdamW, step, history); otherwise the run dir must be fresh."""
    train: TrainSettings = field(default_factory=TrainSettings)
    augment: AugmentSettings = field(default_factory=AugmentSettings)


def main(config: Config) -> None:
    device: torch.device = torch.device(config.device)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(config.train.seed)  # before the model: transformers initialises the denoising embedding randomly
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

    stop: threading.Event = threading.Event()
    epoch: int = trainer.state.step  # a resumed run starts fresh producer passes instead of replaying the first ones
    producers = training_producers(client, segments, config.curation_dir, device=device, stop=stop, fetch_block_size=256, epoch=epoch)
    batches: RtdetrBatches = RtdetrBatches(producers, batch_size=config.batch_size, pool=512, seed=config.train.seed + epoch, stop=stop)
    try:
        state = trainer.run(batches, validation_batches, cancel=stop)
    finally:
        batches.close()
    print(f"done at step {state.step}; best {state.best}; run dir {run_dir}", flush=True)
