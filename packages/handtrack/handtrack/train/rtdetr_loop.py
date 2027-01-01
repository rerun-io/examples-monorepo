"""Fine-tuning loop for the EgoHand RT-DETR (a transformers ``RTDetrV2ForObjectDetection``) on the shared batch contract.

AdamW with a 0.1x backbone rate and no weight decay on norms and biases, linear warmup, flat, then 10x lower, grad clip, an EMA
of the weights that validation uses, BF16 autocast. Checkpoints reuse ``handtrack.train.checkpoint``'s checksummed
archive (``save_checkpoint``) and ``TrainingState``; SIGTERM saves ``last.pt`` and returns. ``train.jsonl`` holds a summary every ``summary_every``
steps (images/s and the share of time waiting for batches over a synchronised interval, mean loss, peak memory) and the validations.
"""
import copy
import math
import os
import shutil
import signal
import statistics
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import Literal, cast

import torch
from serde import serde
from serde.json import to_json
from torch import Tensor, nn
from transformers import RTDetrV2ForObjectDetection

from handtrack.data.robocap_rtdetr_loader import DetectorImages
from handtrack.models.egohand_rtdetr import detection_loss
from handtrack.train.checkpoint import MetricRecord, TrainingState, load_checkpoint, save_checkpoint
from handtrack.train.rtdetr_augment import AugmentSettings, augment
from handtrack.train.rtdetr_metrics import DetectionAccumulator, DetectionMetrics, query_detections, slot_truth


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class TrainSettings:
    """Optimiser, schedule, EMA and cadence of one run."""

    max_steps: int = 70_000
    max_wall_seconds: float | None = None
    """Stop after this much wall time, including data waits and intermediate validation."""
    lr: float = 1e-4
    """Peak AdamW rate of the encoder, decoder and heads (RT-DETR default)."""
    backbone_lr_scale: float = 0.1
    """Backbone rate = lr x this."""
    weight_decay: float = 1e-4
    """Applied to weights with two or more dimensions; norms and biases get none."""
    warmup_steps: int = 1000
    step_at: float = 0.85
    """Fraction of max_steps after which the rate drops 10x."""
    clip_norm: float = 0.1
    """Global grad-norm clip (RT-DETR default)."""
    ema_decay: float = 0.9999
    ema_warmup_steps: int = 2000
    """EMA decay ramps as decay * (1 - exp(-updates / ema_warmup_steps)) (RT-DETR's ModelEMA)."""
    bf16: bool = True
    compile: bool = False
    """torch.compile the backbone and encoder in place; the decoder's denoising query count varies per batch.
    Off under pytest (PIXI_DEV_MODE=1)."""
    summary_every: int = 200
    """Steps per summary line; each summary costs one CUDA sync."""
    validate_every: int = 5000
    seed: int = 0
    strong_augment_until: float = 0.9
    """Fraction of max_steps after which zoom and photometric jitter stop (flip stays): RT-DETRv2's no-augmentation final epochs."""

    def __post_init__(self) -> None:
        if self.max_wall_seconds is not None and not (0 < self.max_wall_seconds < math.inf):
            raise ValueError("max_wall_seconds must be finite and positive")
        if self.max_steps < 1 or self.summary_every < 1 or self.validate_every < 1:
            raise ValueError("max_steps, summary_every and validate_every must be positive")


def lr_factor(step: int, settings: TrainSettings) -> float:
    """Multiplier of the peak rate for the optimiser step that follows ``step`` completed steps."""
    if step < settings.warmup_steps:
        return (step + 1) / settings.warmup_steps
    return 1.0 if step < settings.step_at * settings.max_steps else 0.1


def augment_for_step(step: int, settings: TrainSettings, augment_settings: AugmentSettings) -> AugmentSettings:
    """The augmentation of the step after ``step``: zoom and photometric jitter off once strong_augment_until is passed."""
    if step < settings.strong_augment_until * settings.max_steps:
        return augment_settings
    return replace(augment_settings, zoom_p=0.0, photometric_p=0.0)


def param_groups(model: nn.Module, settings: TrainSettings) -> list[dict[str, object]]:
    """Four AdamW groups: backbone or not x decayed (ndim >= 2) or not (norms, biases). ``lr_scale`` rides along for the schedule."""
    groups: dict[tuple[bool, bool], list[nn.Parameter]] = {(backbone, decay): [] for backbone in (True, False) for decay in (True, False)}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            groups[("backbone" in name.split("."), parameter.ndim >= 2)].append(parameter)
    return [{"params": params, "lr_scale": settings.backbone_lr_scale if backbone else 1.0, "weight_decay": settings.weight_decay if decay else 0.0,
             "name": f"{'backbone' if backbone else 'rest'}/{'decay' if decay else 'no_decay'}"}
            for (backbone, decay), params in groups.items() if params]


class ModelEMA:
    """Exponential moving average of a model's floating state (parameters and BN statistics); integer buffers are copied."""

    def __init__(self, model: nn.Module, decay: float, warmup_steps: int) -> None:
        self.module: nn.Module = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay: float = decay
        self.warmup_steps: int = warmup_steps
        self.updates: int = 0
        # named_parameters / named_buffers list a tensor shared by two names once (the tied RT-DETR heads); state_dict lists it per name.
        mine: dict[str, Tensor] = {**dict(self.module.named_parameters()), **dict(self.module.named_buffers())}
        source: dict[str, Tensor] = {**dict(model.named_parameters()), **dict(model.named_buffers())}
        self.floats: tuple[list[Tensor], list[Tensor]] = ([mine[k] for k in mine if mine[k].is_floating_point()],
                                                          [source[k] for k in mine if mine[k].is_floating_point()])
        self.others: list[tuple[Tensor, Tensor]] = [(mine[k], source[k]) for k in mine if not mine[k].is_floating_point()]

    @torch.no_grad()
    def update(self) -> None:
        """One EMA step towards the source model's current state."""
        self.updates += 1
        decay: float = self.decay * (1.0 - math.exp(-self.updates / max(1, self.warmup_steps)))
        torch._foreach_lerp_(self.floats[0], self.floats[1], 1.0 - decay)
        for target, value in self.others:
            target.copy_(value)


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class BestCheckpoint:
    """``best_ema/best.json``: the step and validation metrics of the best EMA weights beside it."""

    step: int
    metrics: dict[str, float | None]


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class SummaryLog:
    """One ``train.jsonl`` line per ``summary_every`` steps, over the interval since the previous one (validation time excluded)."""

    kind: Literal["summary"]
    step: int
    images_per_s: float
    data_wait_fraction: float
    """Share of the interval spent waiting for the batch iterator."""
    mean_loss: float
    gpu_memory_peak_mib: float
    lr: float


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class ValidationLog:
    """One ``train.jsonl`` line per validation of the EMA model."""

    kind: Literal["validation"]
    step: int
    seconds: float
    metrics: DetectionMetrics


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class MinuteLog:
    """One training interval, including the final fractional minute."""

    elapsed_s: float
    """Wall time since run start."""
    wall_utc: str
    """End of interval, ISO 8601."""
    step: int
    """Completed optimizer steps."""
    interval_steps: int
    """Steps since the previous row."""
    interval_images: int
    """Camera images consumed in the interval."""
    samples_per_s: float
    """Training images per wall second."""
    gpu_util_mean: float | None
    """Mean GPU utilization in percent when supported."""
    nvdec_util_mean: float | None
    """Mean decoder utilization in percent when supported."""
    gpu_mem_mib: float
    """Peak CUDA allocation in this process."""
    data_wait_fraction: float
    """Fraction of wall time spent in next(loader)."""
    fetch_wait_fraction: float | None
    """Worker fetch stall / (fetch stall + decode), absent if no block completed."""
    mean_loss: float
    """Mean loss per step."""
    lr: float
    """Last head learning rate applied."""


class GpuSampler:
    """Poll GPU and NVDEC independently since the driver can omit either counter."""

    def __init__(self) -> None:
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.samples: tuple[list[float], list[float]] = ([], [])
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self) -> None:
        while not self.stop.is_set():
            started: float = time.perf_counter()
            try:
                output: str = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,utilization.decoder", "--format=csv,noheader,nounits"],
                    timeout=3, text=True, stderr=subprocess.DEVNULL,
                )
            except (subprocess.SubprocessError, OSError):
                output = ""
            with self.lock:
                for values, item in zip(self.samples, output.partition("\n")[0].split(","), strict=False):
                    try:
                        value = float(item)
                    except ValueError:
                        continue
                    if math.isfinite(value):
                        values.append(value)
            self.stop.wait(max(0.0, started + 1.0 - time.perf_counter()))

    def means(self) -> tuple[float | None, float | None]:
        with self.lock:
            gpu, decoder = self.samples
            self.samples = ([], [])
        return statistics.fmean(gpu) if gpu else None, statistics.fmean(decoder) if decoder else None

    def close(self) -> None:
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join()


class TrainingWindow:
    """Measure real optimizer steps in the same way in sweeps and full runs."""

    def __init__(self, started: float) -> None:
        self.started: float = started
        self.losses: list[Tensor] = []
        self.waited: float = 0.0
        self.images: int = 0
        self.fetch: float = 0.0
        self.decode: float = 0.0

    def add(self, batch: DetectorImages, waited: float, loss: Tensor) -> None:
        self.losses.append(loss)
        self.waited += waited
        self.images += len(batch.images)
        self.fetch += batch.fetch_time_s
        self.decode += batch.decode_time_s

    def report(self, trainer: "RTDetrTrainer", sampler: GpuSampler, origin: float) -> MinuteLog:
        """Synchronize before closing the wall interval so it includes outstanding CUDA work."""
        mean_loss: float = float(torch.stack(self.losses).float().mean())
        if not math.isfinite(mean_loss):
            raise ValueError(f"Non-finite training loss at step {trainer.state.step}")
        cuda: bool = trainer.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(trainer.device)
        now: float = time.perf_counter()
        duration: float = max(1e-9, now - self.started)
        step: int = trainer.state.step
        return MinuteLog(
            now - origin, datetime.now(UTC).isoformat(), step, len(self.losses), self.images, self.images / duration, *sampler.means(),
            torch.cuda.max_memory_allocated(trainer.device) / 2**20 if cuda else 0.0, self.waited / duration,
            self.fetch / (self.fetch + self.decode) if self.fetch + self.decode else None, mean_loss,
            trainer.settings.lr * lr_factor(step - 1, trainer.settings),
        )


class RTDetrTrainer:
    """Own the model, its EMA, AdamW and resumable progress in ``run_dir``."""

    def __init__(self, model: RTDetrV2ForObjectDetection, settings: TrainSettings, augment_settings: AugmentSettings, run_dir: Path, device: str, *,
                 config_json: str = "{}", resume: bool = False) -> None:
        self.settings: TrainSettings = settings
        self.augment_settings: AugmentSettings = augment_settings
        self.run_dir: Path = run_dir
        self.device: torch.device = torch.device(device)
        torch.manual_seed(settings.seed)
        self.model: RTDetrV2ForObjectDetection = model
        nn.Module.to(model, device=self.device, memory_format=torch.channels_last)  # pyrefly: ignore[no-matching-overload] (torch stubs omit memory_format)
        self.model.train()
        self.ema: ModelEMA = ModelEMA(self.model, settings.ema_decay, settings.ema_warmup_steps)
        if settings.compile and os.environ.get("PIXI_DEV_MODE") != "1":
            # In place (nn.Module.compile): state_dict keys, checkpoints and save_pretrained stay unchanged.
            self.model.model.backbone.compile()
            self.model.model.encoder.compile()
        self.optimizer: torch.optim.AdamW = torch.optim.AdamW(param_groups(self.model, settings), lr=settings.lr, betas=(0.9, 0.999),  # pyrefly: ignore[bad-argument-type]
                                                              fused=self.device.type == "cuda")
        if not resume and ((run_dir / "minute_metrics.jsonl").exists() or (run_dir / "train.jsonl").exists() or (run_dir / "last.pt").exists()):
            raise ValueError(f"{run_dir} holds a run already: resume it or pick a fresh run dir")
        self.generator: torch.Generator = torch.Generator(device=self.device).manual_seed(settings.seed)
        self.state: TrainingState = TrainingState(config_json=config_json)
        if resume:
            self.load(run_dir / "last.pt")
        self.stopping: bool = False

    def save(self, path: Path) -> None:
        """Model, EMA, AdamW, progress and RNG states as one checksummed archive (``checkpoint.save_checkpoint``)."""
        save_checkpoint(path, {"model": self.model, "ema": self.ema.module}, {"model": self.optimizer}, self.state)

    def load(self, path: Path) -> None:
        """Restore ``save``'s archive (``<path>.prev`` when ``path`` fails verification); keeps this run's config_json. The EMA made one
        update per step, and the augmentation generator restarts from seed + step."""
        self.state = replace(load_checkpoint(path, {"model": self.model, "ema": self.ema.module}, {"model": self.optimizer}),
                             config_json=self.state.config_json)
        self.ema.updates = self.state.step
        self.generator.manual_seed(self.settings.seed + self.state.step)
        print(f"Resumed {path} at step {self.state.step}", flush=True)

    def export_best(self, metrics: DetectionMetrics) -> None:
        """``best_ema/`` (save_pretrained of the EMA model plus ``best.json``), staged beside it and swapped in whole, so the directory
        always holds one step's weights and metrics."""
        best_dir: Path = self.run_dir / "best_ema"
        staged: Path = self.run_dir / "best_ema.staging"
        previous: Path = self.run_dir / "best_ema.previous"
        for leftover in (staged, previous):
            shutil.rmtree(leftover, ignore_errors=True)
        cast(RTDetrV2ForObjectDetection, self.ema.module).save_pretrained(staged)
        (staged / "best.json").write_text(to_json(BestCheckpoint(step=self.state.step, metrics=metrics.rates())))
        if best_dir.exists():
            best_dir.rename(previous)
        staged.rename(best_dir)
        shutil.rmtree(previous, ignore_errors=True)

    def write(self, record: SummaryLog | ValidationLog) -> None:
        """Append ``record`` to ``train.jsonl``."""
        with (self.run_dir / "train.jsonl").open("a") as stream:
            stream.write(to_json(record) + "\n")

    def summarise(self, losses: list[Tensor], images: int, waited: float, seconds: float) -> None:
        """One sync: write and print the SummaryLog of an interval of ``seconds`` with these steps' losses."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        values: list[float] = torch.stack(losses).float().cpu().tolist()
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"non-finite training loss before step {self.state.step}")
        record: SummaryLog = SummaryLog(
            "summary", self.state.step, images / max(seconds, 1e-9), waited / max(seconds, 1e-9), sum(values) / len(values),
            torch.cuda.max_memory_allocated(self.device) / 2**20 if self.device.type == "cuda" else 0.0, self.settings.lr * lr_factor(self.state.step - 1, self.settings))
        self.write(record)
        print(f"step={record.step} loss={record.mean_loss:.4f} images/s={record.images_per_s:.1f} wait={record.data_wait_fraction:.3f} "
              f"mem={record.gpu_memory_peak_mib:.0f}MiB lr={record.lr:.2e}", flush=True)

    def step(self, batch: DetectorImages) -> Tensor:
        """Augment, forward with the HF RT-DETR loss, clip, AdamW step and EMA update; returns the loss unsynced."""
        batch = batch.to(self.device)
        factor: float = lr_factor(self.state.step, self.settings)
        for group in self.optimizer.param_groups:
            group["lr"] = self.settings.lr * group["lr_scale"] * factor
        pixels, targets, _ = augment(batch.images.float().div_(255.0), batch.targets, batch.visible,
                                     augment_for_step(self.state.step, self.settings, self.augment_settings), self.generator)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.settings.bf16):
            loss, _ = detection_loss(self.model, pixels.contiguous(memory_format=torch.channels_last), targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.settings.clip_norm)
        self.optimizer.step()
        self.ema.update()
        self.state = replace(self.state, step=self.state.step + 1)
        return loss.detach()

    @torch.no_grad()
    def validate(self, batches: Iterable[DetectorImages]) -> DetectionMetrics:
        """EMA model on the fixed validation iterable; logs, publishes ``best_ema/`` on a better ap50, then records history and best in
        last.pt."""
        start: float = time.perf_counter()
        accumulator: DetectionAccumulator = DetectionAccumulator()
        for batch in batches:
            pixels: Tensor = batch.images.to(self.device).float().div_(255.0).contiguous(memory_format=torch.channels_last)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.settings.bf16):
                output = self.ema.module(pixel_values=pixels)
            scores, labels, boxes = query_detections(output.logits, output.pred_boxes)
            for index in range(batch.images.shape[0]):
                accumulator.add(boxes[index], scores[index], labels[index], *slot_truth(batch.targets[index], batch.visible[index]))
        metrics: DetectionMetrics = accumulator.summary()
        seconds: float = time.perf_counter() - start
        self.write(ValidationLog("validation", self.state.step, seconds, metrics))
        print(f"validation step={self.state.step} images={accumulator.images} {seconds:.1f}s "
              + " ".join(f"{k}={v:.4f}" for k, v in metrics.rates().items() if v is not None), flush=True)
        ap50: float | None = metrics.ap50
        improved: bool = ap50 is not None and ap50 > self.state.best.get("ap50", -1.0)
        if improved:
            self.export_best(metrics)  # weights first: last.pt records the best score only once they are published
        best: dict[str, float] = {**self.state.best, "ap50": ap50} if improved and ap50 is not None else self.state.best
        self.state = replace(self.state, history=[*self.state.history, MetricRecord(self.state.step, 0, metrics.rates())], best=best)
        self.save(self.run_dir / "last.pt")
        return metrics

    def handle_sigterm(self, signum: int, frame: FrameType | None) -> None:
        del signum, frame
        self.stopping = True

    def run(self, batches: Iterator[DetectorImages], validation: Callable[[], Iterable[DetectorImages]]
            ) -> TrainingState:
        """Train from ``state.step`` to ``max_steps`` (or until the iterator ends or SIGTERM), validating on cadence and at the end.
        SIGTERM saves the current checkpoint after the in-flight step."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        previous = signal.signal(signal.SIGTERM, self.handle_sigterm)
        sampler = GpuSampler()
        if self.device.type == "cuda":
            sampler.thread.start()
        origin: float = time.perf_counter()
        minute = TrainingWindow(origin)
        summary = TrainingWindow(origin)
        validated_at: int = -1
        try:
            while self.state.step < self.settings.max_steps and not self.stopping:
                started: float = time.perf_counter()
                if self.settings.max_wall_seconds is not None and self.state.step and started - origin >= self.settings.max_wall_seconds:
                    break
                batch = next(batches, None)
                waited: float = time.perf_counter() - started
                if batch is None:
                    break
                loss: Tensor = self.step(batch)
                minute.add(batch, waited, loss)
                summary.add(batch, waited, loss)
                if time.perf_counter() - minute.started >= 60.0:
                    minute = self.log_minute(minute, sampler, origin)
                if self.state.step % self.settings.summary_every == 0:
                    self.summarise(summary.losses, summary.images, summary.waited, time.perf_counter() - summary.started)
                    summary = TrainingWindow(time.perf_counter())
                if self.state.step % self.settings.validate_every == 0 and not self.stopping:
                    if minute.losses:
                        self.log_minute(minute, sampler, origin)
                    began: float = time.perf_counter()
                    self.validate(validation())
                    sampler.means()
                    now_after_val: float = time.perf_counter()
                    summary.started += now_after_val - began
                    minute = TrainingWindow(now_after_val)
                    validated_at = self.state.step
            if minute.losses:
                self.log_minute(minute, sampler, origin)
            if summary.losses:
                self.summarise(summary.losses, summary.images, summary.waited, time.perf_counter() - summary.started)
            if self.stopping:
                self.save(self.run_dir / "last.pt")
            elif validated_at != self.state.step:
                self.validate(validation())
            return self.state
        finally:
            sampler.close()
            signal.signal(signal.SIGTERM, previous)

    def log_minute(self, window: TrainingWindow, sampler: GpuSampler, origin: float) -> TrainingWindow:
        record: MinuteLog = window.report(self, sampler, origin)
        with (self.run_dir / "minute_metrics.jsonl").open("a") as stream:
            stream.write(to_json(record) + "\n")
        print(to_json(record), flush=True)
        return TrainingWindow(origin + record.elapsed_s)
