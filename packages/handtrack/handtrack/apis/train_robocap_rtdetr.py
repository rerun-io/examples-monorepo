"""Fine-tune the pinned EgoHand detector on RoboCap-10k."""

from dataclasses import dataclass, field
from pathlib import Path

import torch
from serde import serde
from serde.json import to_json

from handtrack.data.robocap_rtdetr_loader import LoaderSettings, held_out_batches, read_manifest, training_batches
from handtrack.models.egohand_rtdetr import build_egohand_rtdetr
from handtrack.train.rtdetr_augment import AugmentSettings
from handtrack.train.rtdetr_loop import RTDetrTrainer, TrainSettings


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True, kw_only=True)
class Config(LoaderSettings):
    """Train on explicit episodes and cache validation images before starting the clock."""

    catalog_url: str = field(kw_only=True)
    """Rerun catalog containing RoboCap-10k."""
    manifest: Path = field(kw_only=True)
    """Frozen subset_manifest.json from the RoboCap subset builder."""
    run_dir: Path = field(kw_only=True)
    """Directory for checkpoints, config and telemetry."""
    max_wall_seconds: float = 7200.0
    """Training wall budget, including loader startup and interim validation."""
    max_steps: int = 70_000
    """Optimizer step limit and schedule length."""
    validate_every: int = 5000
    """Steps between EMA validations."""
    lr: float = 1e-4
    """Peak head learning rate."""
    compile: bool = False
    """Compile the backbone and encoder with torch.compile."""
    resume: bool = False
    """Restore last.pt, restarting the stream and wall budget."""

    def settings(self) -> TrainSettings:
        """Use the loader seed for model initialization, denoising and augmentation too."""
        return TrainSettings(max_steps=self.max_steps, max_wall_seconds=self.max_wall_seconds, validate_every=self.validate_every,
                             lr=self.lr, compile=self.compile, seed=self.seed)


def main(config: Config) -> None:
    manifest = read_manifest(config.manifest)
    torch.multiprocessing.set_start_method("spawn", force=True)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(config.seed)
    trainer = RTDetrTrainer(build_egohand_rtdetr(), config.settings(), AugmentSettings(), config.run_dir, "cuda",
                           config_json=to_json(config), resume=config.resume)
    config.run_dir.mkdir(parents=True, exist_ok=True)
    (config.run_dir / "config.json").write_text(to_json(config))
    validation = list(held_out_batches(config.catalog_url, manifest.held_out_segments, config, final=False))
    if not any(torch.isfinite(batch.targets).all(-1).any() for batch in validation):
        raise ValueError("Validation has no target hands for model selection")
    print(f"Validation ready: {sum(len(batch.images) for batch in validation)} images", flush=True)
    trainer.run(training_batches(config.catalog_url, manifest.train_segments, config), lambda: validation)
