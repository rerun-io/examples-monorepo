"""Fine-tuning loop for the EgoHand RT-DETR (a transformers ``RTDetrV2ForObjectDetection``) on the shared batch contract.

AdamW with a 0.1x backbone rate and no weight decay on norms and biases, linear warmup then cosine (or flat-then-step) decay, grad
clip, an EMA of the weights that validation and export use, BF16 autocast. Checkpoints reuse ``handtrack.train.checkpoint``'s
checksummed archive and ``TrainingState``; SIGTERM saves ``last.pt`` and returns. ``train.jsonl`` holds one line per step (data
wait, CUDA compute time, images/s, loss), a summary every ``summary_every`` steps, background NVML GPU samples and validations.
"""
import copy
import io
import math
import os
import shutil
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import FrameType
from typing import Literal, cast

import torch
from serde import serde
from serde.json import from_json, to_json
from torch import Tensor, nn
from transformers import RTDetrV2ForObjectDetection

from handtrack.models.egohand_rtdetr import detection_loss
from handtrack.train.checkpoint import MetricRecord, TrainingState, save_archive, verified_payload
from handtrack.train.rtdetr_augment import AugmentSettings, DetectorBatch, augment
from handtrack.train.rtdetr_metrics import DetectionAccumulator, cxcywh_to_xyxy, query_detections

BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class TrainSettings:
    """Optimiser, schedule, EMA and cadence of one run."""

    max_steps: int = 20_000
    lr: float = 1e-4
    """Peak AdamW rate of the encoder, decoder and heads (RT-DETR default)."""
    backbone_lr_scale: float = 0.1
    """Backbone rate = lr x this."""
    weight_decay: float = 1e-4
    """Applied to weights with two or more dimensions; norms and biases get none."""
    warmup_steps: int = 1000
    schedule: Literal["cosine", "flat-step"] = "flat-step"
    min_lr_ratio: float = 0.01
    """cosine: the rate at max_steps as a fraction of the peak."""
    step_at: float = 0.85
    """flat-step: fraction of max_steps after which the rate drops 10x."""
    clip_norm: float = 0.1
    """Global grad-norm clip (RT-DETR default)."""
    ema_decay: float = 0.9999
    ema_warmup_steps: int = 2000
    """EMA decay ramps as decay * (1 - exp(-updates / ema_warmup_steps)) (RT-DETR's ModelEMA)."""
    bf16: bool = True
    channels_last: bool = True
    compile: bool = True
    """torch.compile the backbone and encoder in place (RECIPE.md: +18 %); the decoder's denoising query count varies per batch.
    Off under pytest (PIXI_DEV_MODE=1)."""
    log_every: int = 50
    """Steps between flushes of per-step lines (one CUDA sync each)."""
    summary_every: int = 200
    validate_every: int = 2000
    validate_every_s: float = 3600.0
    """Also validate when this many seconds passed since the last validation."""
    gpu_sample_s: float = 2.0
    seed: int = 0
    strong_augment_until: float = 0.9
    """Fraction of max_steps after which zoom and photometric jitter stop (flip stays): RT-DETRv2's no-augmentation final epochs."""

    def __post_init__(self) -> None:
        if self.max_steps < 1 or self.log_every < 1 or self.summary_every < 1 or self.validate_every < 1:
            raise ValueError("max_steps, log_every, summary_every and validate_every must be positive")


def lr_factor(step: int, settings: TrainSettings) -> float:
    """Multiplier of the peak rate for the optimiser step that follows ``step`` completed steps."""
    if step < settings.warmup_steps:
        return (step + 1) / settings.warmup_steps
    if settings.schedule == "flat-step":
        return 1.0 if step < settings.step_at * settings.max_steps else 0.1
    progress: float = min(1.0, (step - settings.warmup_steps) / max(1, settings.max_steps - settings.warmup_steps))
    return settings.min_lr_ratio + (1.0 - settings.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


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
        mine: dict[str, Tensor] = self.module.state_dict()
        source: dict[str, Tensor] = model.state_dict()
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
class StepLog:
    """One ``train.jsonl`` line per training step."""

    kind: Literal["step"]
    step: int
    loss: float
    grad_norm: float
    lr: float
    images: int
    data_wait_ms: float
    """Time blocked on the batch iterator."""
    compute_ms: float
    """CUDA-event time of augmentation, forward, backward, optimiser and EMA update."""
    wall_ms: float
    """Wall time from asking for the batch to the step's last launch."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class SummaryLog:
    """One ``train.jsonl`` line per ``summary_every`` steps: throughput, data wait and GPU use over the interval."""

    kind: Literal["summary"]
    step: int
    images_per_s: float
    data_wait_fraction: float
    compute_fraction: float
    """Sum of CUDA compute time / wall time over the interval: near 1 means GPU-bound."""
    mean_loss: float
    gpu_util_mean: float | None
    gpu_util_min: float | None
    gpu_memory_peak_mib: float
    lr: float


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class GpuSample:
    """One background NVML sample in ``train.jsonl``."""

    kind: Literal["gpu"]
    time: float
    """Unix seconds."""
    util_percent: float
    memory_used_mib: float


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class ValidationLog:
    """One ``train.jsonl`` line per validation of the EMA model."""

    kind: Literal["validation"]
    step: int
    seconds: float
    images: int
    metrics: dict[str, float | None]


class GpuSampler:
    """NVML utilisation and memory every ``period`` seconds on a daemon thread; ``drain`` hands over the samples so far."""

    def __init__(self, device_index: int, period: float) -> None:
        import pynvml

        pynvml.nvmlInit()
        self._nvml = pynvml
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        self._period: float = period
        self._samples: list[GpuSample] = []
        self._lock: threading.Lock = threading.Lock()
        self._stop: threading.Event = threading.Event()
        self._thread: threading.Thread = threading.Thread(target=self._run, daemon=True, name="nvml-sampler")
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._period):
            utilisation = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
            memory = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
            with self._lock:
                self._samples.append(GpuSample("gpu", time.time(), float(utilisation.gpu), float(memory.used) / 2**20))

    def drain(self) -> list[GpuSample]:
        """The samples taken since the last drain."""
        with self._lock:
            samples, self._samples = self._samples, []
        return samples

    def close(self) -> None:
        self._stop.set()
        self._thread.join()


@dataclass(slots=True)
class _Pending:
    """A launched step whose GPU numbers are read at the next flush (one sync per ``log_every`` steps)."""

    step: int
    images: int
    wait_s: float
    wall_s: float
    lr: float
    loss: Tensor
    grad_norm: Tensor
    events: tuple[torch.cuda.Event, torch.cuda.Event] | None


@dataclass(slots=True)
class _Interval:
    images: int = 0
    wait_s: float = 0.0
    wall_s: float = 0.0
    compute_s: float = 0.0
    losses: list[float] = field(default_factory=list)


class RTDetrTrainer:
    """Own the model, its EMA, AdamW and resumable progress in ``run_dir``; the best EMA weights are mirrored to ``export_dir``."""

    def __init__(self, model: RTDetrV2ForObjectDetection, settings: TrainSettings, augment_settings: AugmentSettings, run_dir: Path, device: str, *,
                 export_dir: Path | None = None, config_json: str = "{}", resume: bool = False) -> None:
        self.settings: TrainSettings = settings
        self.augment_settings: AugmentSettings = augment_settings
        self.run_dir: Path = run_dir
        self.export_dir: Path | None = export_dir
        self.device: torch.device = torch.device(device)
        torch.manual_seed(settings.seed)
        self.model: RTDetrV2ForObjectDetection = model.to(self.device)  # pyrefly: ignore[bad-assignment]
        if settings.channels_last:
            self.model.to(memory_format=torch.channels_last)  # pyrefly: ignore[no-matching-overload]  (the stubs omit memory_format)
        self.model.train()
        self.ema: ModelEMA = ModelEMA(self.model, settings.ema_decay, settings.ema_warmup_steps)  # eager copy: validation and export
        if settings.compile and os.environ.get("PIXI_DEV_MODE") != "1":
            # In place (nn.Module.compile): state_dict keys, checkpoints and save_pretrained stay unchanged.
            self.model.model.backbone.compile()
            self.model.model.encoder.compile()
        self.optimizer: torch.optim.AdamW = torch.optim.AdamW(param_groups(self.model, settings), lr=settings.lr, betas=(0.9, 0.999),  # pyrefly: ignore[bad-argument-type]
                                                              fused=self.device.type == "cuda")
        self.generator: torch.Generator = torch.Generator(device=self.device).manual_seed(settings.seed)
        self.state: TrainingState = TrainingState(config_json=config_json)
        if resume:
            self.load(run_dir / "last.pt")
        self.stopping: bool = False
        self.sampler: GpuSampler | None = None

    # -- checkpoints -------------------------------------------------------------------------------------------------------------
    def save(self, path: Path) -> None:
        """Model, EMA, AdamW, progress and RNG states as one checksummed archive (``checkpoint.save_archive``)."""
        buffer: io.BytesIO = io.BytesIO()
        torch.save({"model": self.model.state_dict(), "ema": self.ema.module.state_dict(), "ema_updates": self.ema.updates,
                    "optimizer": self.optimizer.state_dict(), "metadata": to_json(self.state), "rng": torch.get_rng_state(),
                    "generator": self.generator.get_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}, buffer)
        save_archive(path, buffer.getvalue())

    def load(self, path: Path) -> None:
        """Restore ``save``'s archive (``<path>.prev`` when ``path`` fails verification); keeps this run's config_json."""
        try:
            payload: bytes = verified_payload(path)
        except (OSError, ValueError) as error:
            print(f"Checkpoint {path} failed verification: {error}; trying {path}.prev", flush=True)
            payload = verified_payload(Path(f"{path}.prev"))
        archive = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        self.model.load_state_dict(archive["model"])
        self.ema.module.load_state_dict(archive["ema"])
        self.ema.updates = int(archive["ema_updates"])
        self.optimizer.load_state_dict(archive["optimizer"])
        self.state = replace(from_json(TrainingState, archive["metadata"]), config_json=self.state.config_json)
        torch.set_rng_state(archive["rng"])
        self.generator.set_state(archive["generator"])
        if archive["cuda_rng"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(archive["cuda_rng"])
        print(f"Resumed {path} at step {self.state.step}", flush=True)

    def export_best(self, metrics: dict[str, float | None]) -> None:
        """best.pt (full checkpoint) plus ``best_ema/`` (save_pretrained of the EMA model) and ``best.json``; mirrored to export_dir."""
        self.save(self.run_dir / "best.pt")
        best_dir: Path = self.run_dir / "best_ema"
        cast(RTDetrV2ForObjectDetection, self.ema.module).save_pretrained(best_dir)
        (best_dir / "best.json").write_text(to_json(BestCheckpoint(step=self.state.step, metrics=metrics)))
        if self.export_dir is not None:
            target: Path = self.export_dir / self.run_dir.name / "best_ema"
            shutil.copytree(best_dir, target, dirs_exist_ok=True)
            for path in (target.parent, target):
                path.chmod(0o775)
            for path in target.iterdir():
                path.chmod(0o644)

    # -- logging -----------------------------------------------------------------------------------------------------------------
    def write(self, *records: StepLog | SummaryLog | GpuSample | ValidationLog) -> None:
        """Append ``records`` to ``train.jsonl``."""
        with (self.run_dir / "train.jsonl").open("a") as stream:
            for record in records:
                stream.write(to_json(record) + "\n")

    def flush(self, pending: list[_Pending], interval: _Interval) -> None:
        """One sync: turn launched steps into StepLog lines and add them to the summary interval."""
        if not pending:
            return
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        losses: list[float] = torch.stack([p.loss for p in pending]).float().cpu().tolist()
        norms: list[float] = torch.stack([p.grad_norm for p in pending]).float().cpu().tolist()
        records: list[StepLog] = []
        for item, loss, norm in zip(pending, losses, norms, strict=True):
            if not math.isfinite(loss):
                raise ValueError(f"non-finite training loss at step {item.step}")
            compute_ms: float = item.events[0].elapsed_time(item.events[1]) if item.events is not None else item.wall_s * 1e3
            records.append(StepLog("step", item.step, loss, norm, item.lr, item.images, item.wait_s * 1e3, compute_ms, item.wall_s * 1e3))
            interval.images += item.images
            interval.wait_s += item.wait_s
            interval.wall_s += item.wall_s
            interval.compute_s += compute_ms / 1e3
            interval.losses.append(loss)
        self.write(*records)
        pending.clear()

    def summarise(self, interval: _Interval) -> None:
        """Write and print the SummaryLog of ``interval`` (with the GPU samples since the last one), then reset it."""
        samples: list[GpuSample] = self.sampler.drain() if self.sampler is not None else []
        utilisation: list[float] = [s.util_percent for s in samples]
        record: SummaryLog = SummaryLog(
            "summary", self.state.step, interval.images / max(interval.wall_s, 1e-9), interval.wait_s / max(interval.wall_s, 1e-9),
            interval.compute_s / max(interval.wall_s, 1e-9), sum(interval.losses) / max(1, len(interval.losses)),
            sum(utilisation) / len(utilisation) if utilisation else None, min(utilisation) if utilisation else None,
            torch.cuda.max_memory_allocated(self.device) / 2**20 if self.device.type == "cuda" else 0.0,
            self.settings.lr * lr_factor(self.state.step, self.settings))
        self.write(*samples, record)
        gpu: str = f" gpu={record.gpu_util_mean:.0f}% (min {record.gpu_util_min:.0f})" if record.gpu_util_mean is not None else ""
        print(f"step={record.step} loss={record.mean_loss:.4f} images/s={record.images_per_s:.1f} wait={record.data_wait_fraction:.3f} "
              f"compute={record.compute_fraction:.3f}{gpu} mem={record.gpu_memory_peak_mib:.0f}MiB lr={record.lr:.2e}", flush=True)
        interval.images, interval.wait_s, interval.wall_s, interval.compute_s, interval.losses = 0, 0.0, 0.0, 0.0, []

    # -- train / validate --------------------------------------------------------------------------------------------------------
    def to_device(self, batch: DetectorBatch) -> DetectorBatch:
        """``batch``'s pixels and labels on the training device (non-blocking)."""
        labels: list[dict[str, Tensor]] = [{k: v.to(self.device, non_blocking=True) for k, v in target.items()} for target in batch.labels]
        return DetectorBatch(batch.pixel_values.to(self.device, non_blocking=True), labels, batch.visible)

    def step(self, batch: DetectorBatch) -> tuple[Tensor, Tensor, float]:
        """Augment, forward with the HF RT-DETR loss, clip, AdamW step and EMA update; returns (loss, grad norm, lr) unsynced."""
        factor: float = lr_factor(self.state.step, self.settings)
        for group in self.optimizer.param_groups:
            group["lr"] = self.settings.lr * group["lr_scale"] * factor
        batch = augment(self.to_device(batch), augment_for_step(self.state.step, self.settings, self.augment_settings), self.generator)
        pixels: Tensor = batch.pixel_values
        if self.settings.channels_last:
            pixels = pixels.contiguous(memory_format=torch.channels_last)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.settings.bf16):
            loss, _ = detection_loss(self.model, pixels, batch.labels)  # not model(...).loss: transformers 5.17 matches denoising queries
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm: Tensor = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.settings.clip_norm)
        self.optimizer.step()
        self.ema.update()
        self.state = replace(self.state, step=self.state.step + 1)
        return loss.detach(), grad_norm.detach(), self.settings.lr * factor

    @torch.no_grad()
    def validate(self, batches: Iterable[DetectorBatch]) -> dict[str, float | None]:
        """EMA model on the fixed validation iterable; logs, records in history, saves last.pt and (on a better ap50) the best."""
        start: float = time.perf_counter()
        accumulator: DetectionAccumulator = DetectionAccumulator()
        for raw in batches:
            batch: DetectorBatch = self.to_device(raw)
            pixels: Tensor = batch.pixel_values.contiguous(memory_format=torch.channels_last) if self.settings.channels_last else batch.pixel_values
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.settings.bf16):
                output = self.ema.module(pixel_values=pixels)
            scores, labels, boxes = query_detections(output.logits, output.pred_boxes)
            for index, target in enumerate(batch.labels):
                accumulator.add(boxes[index], scores[index], labels[index], cxcywh_to_xyxy(target["boxes"].float()), target["class_labels"],
                                batch.visible[index])
        metrics: dict[str, float | None] = accumulator.summary()
        seconds: float = time.perf_counter() - start
        self.write(ValidationLog("validation", self.state.step, seconds, accumulator.images, metrics))
        print(f"validation step={self.state.step} images={accumulator.images} {seconds:.1f}s "
              + " ".join(f"{k}={v:.4f}" for k, v in metrics.items() if v is not None), flush=True)
        ap50: float | None = metrics.get("ap50")
        improved: bool = ap50 is not None and ap50 > self.state.best.get("ap50", -1.0)
        best: dict[str, float] = {**self.state.best, "ap50": ap50} if improved and ap50 is not None else self.state.best
        self.state = replace(self.state, history=[*self.state.history, MetricRecord(self.state.step, 0, metrics)], best=best)
        self.save(self.run_dir / "last.pt")
        if improved:
            self.export_best(metrics)
        return metrics

    def handle_sigterm(self, signum: int, frame: FrameType | None) -> None:
        del signum, frame
        self.stopping = True

    def run(self, batches: Iterator[DetectorBatch], validation: Callable[[], Iterable[DetectorBatch]]) -> TrainingState:
        """Train from ``state.step`` to ``max_steps`` (or until the iterator ends or SIGTERM), validating on cadence and at the end."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        previous = signal.signal(signal.SIGTERM, self.handle_sigterm)
        if self.device.type == "cuda":
            try:
                self.sampler = GpuSampler(self.device.index or 0, self.settings.gpu_sample_s)
            except BeartypeException:
                raise
            except Exception as error:  # noqa: BLE001  (NVML is optional instrumentation; the run goes on without it)
                print(f"NVML sampling off: {error}", flush=True)
        pending: list[_Pending] = []
        interval: _Interval = _Interval()
        last_validation: float = time.monotonic()
        validated_at: int = -1
        try:
            while self.state.step < self.settings.max_steps and not self.stopping:
                started: float = time.perf_counter()
                try:
                    batch: DetectorBatch | None = next(batches, None)
                except BaseException:
                    print(f"batch iterator failed at step {self.state.step}: saving last.pt", flush=True)
                    self.save(self.run_dir / "last.pt")  # the model is between steps, so the state is consistent
                    raise
                waited: float = time.perf_counter() - started
                if batch is None:
                    print(f"batch iterator ended at step {self.state.step}", flush=True)
                    break
                events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
                if self.device.type == "cuda":
                    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                    events[0].record()
                loss, grad_norm, lr = self.step(batch)
                if events is not None:
                    events[1].record()
                pending.append(_Pending(self.state.step, batch.pixel_values.shape[0], waited, time.perf_counter() - started, lr, loss, grad_norm, events))
                if self.state.step % self.settings.log_every == 0:
                    self.flush(pending, interval)
                if self.state.step % self.settings.summary_every == 0:
                    self.flush(pending, interval)
                    self.summarise(interval)
                due: bool = self.state.step % self.settings.validate_every == 0 or time.monotonic() - last_validation >= self.settings.validate_every_s
                if due and not self.stopping:
                    self.flush(pending, interval)
                    self.validate(validation())
                    self.model.train()
                    last_validation, validated_at = time.monotonic(), self.state.step
            self.flush(pending, interval)
            if interval.images:
                self.summarise(interval)
            if self.stopping:
                print(f"SIGTERM: saving last.pt at step {self.state.step}", flush=True)
                self.save(self.run_dir / "last.pt")
            elif validated_at != self.state.step:
                self.validate(validation())
            return self.state
        finally:
            signal.signal(signal.SIGTERM, previous)
            if self.sampler is not None:
                self.sampler.close()
                self.sampler = None
