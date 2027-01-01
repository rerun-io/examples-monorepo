"""Measure worker and fetch settings with the same BF16 optimizer steps as training."""

import itertools
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from serde import serde
from serde.json import to_json

from handtrack.data.robocap_rtdetr_loader import LoaderSettings, VideoDevice, read_manifest, training_batches
from handtrack.models.egohand_rtdetr import build_egohand_rtdetr
from handtrack.train.rtdetr_augment import AugmentSettings
from handtrack.train.rtdetr_loop import GpuSampler, MinuteLog, RTDetrTrainer, TrainingWindow, TrainSettings


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Config:
    """Sweep a grid on an explicit training subset. Stop at the first error."""

    catalog_url: str
    """RoboCap-10k catalog URL."""
    manifest: Path
    """Frozen subset_manifest.json from the RoboCap subset builder."""
    out: Path
    """Append one report per point to this JSONL file."""
    num_workers: tuple[int, ...] = (0, 1, 2)
    """Worker counts to compare."""
    fetch_block_size: tuple[int, ...] = (128, 512)
    """Frame counts per fetch."""
    seconds_per_point: float = 45.0
    """Steady measurement duration after warmup."""
    warmup_steps: int = 5
    """Steps excluded from steady throughput."""
    batch_size: int = 32
    """Images per training batch."""
    seed: int = 0
    """Common model and data seed."""
    shuffle_pool: int = 512
    """Number of resized images retained per worker."""
    video_device: VideoDevice = "cuda"
    """TorchCodec device."""
    transfer_to_cpu: bool = True
    """Transfer tensors through host memory."""
    prefetch_factor: int = 2
    """Prefetched batches per worker."""
    compile: bool = False
    """Compile the backbone and encoder."""

    def __post_init__(self) -> None:
        if not self.num_workers or not self.fetch_block_size or not 0 < self.seconds_per_point < float("inf") or self.warmup_steps < 0:
            raise ValueError("Expected a nonempty grid, positive duration and nonnegative warmup")


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class SweepResult:
    """One measurement or the first failure. Rerun does not expose transport retry counts."""

    num_workers: int
    """Spawned processes."""
    fetch_block_size: int
    """Frames per block."""
    metrics: MinuteLog | None
    """Steady interval after warmup."""
    error: str | None
    """Failure that halted the sweep."""
    retries: int = 0
    """Application retries. Never retry a failed catalog request."""


def measure(config: Config, segments: list[str], settings: LoaderSettings, scratch: Path) -> MinuteLog:
    torch.manual_seed(config.seed)
    trainer = RTDetrTrainer(build_egohand_rtdetr(), TrainSettings(seed=config.seed, compile=config.compile), AugmentSettings(), scratch, "cuda")
    batches = training_batches(config.catalog_url, segments, settings)
    for _ in range(config.warmup_steps):
        trainer.step(next(batches))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    sampler = GpuSampler()
    sampler.thread.start()
    window = TrainingWindow(time.perf_counter())
    try:
        while True:
            started = time.perf_counter()
            batch = next(batches)
            waited = time.perf_counter() - started
            window.add(batch, waited, trainer.step(batch))
            if time.perf_counter() - window.started >= config.seconds_per_point:
                return window.report(trainer, sampler, window.started)
    finally:
        sampler.close()


def main(config: Config) -> None:
    torch.multiprocessing.set_start_method("spawn", force=True)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    segments: list[str] = read_manifest(config.manifest).train_segments
    config.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch, config.out.open("a") as stream:
        for workers, block in itertools.product(config.num_workers, config.fetch_block_size):
            settings = LoaderSettings(block, workers, config.batch_size, config.shuffle_pool, config.seed, config.video_device,
                                      config.prefetch_factor, config.transfer_to_cpu)
            try:
                metrics = measure(config, segments, settings, Path(scratch))
            except (RuntimeError, OSError, ValueError) as error:
                stream.write(to_json(SweepResult(workers, block, None, f"{type(error).__name__}: {error}")) + "\n")
                raise
            row: str = to_json(SweepResult(workers, block, metrics, None))
            print(row, flush=True)
            stream.write(row + "\n")
            stream.flush()
