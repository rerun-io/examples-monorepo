"""EgoHand RT-DETR fine-tuning loop: schedule, parameter groups, EMA, checkpoints, resume and SIGTERM, on CPU with a tiny input."""
import json
import os
import signal
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers", reason="the RT-DETR loop needs transformers (handtrack-dev)")


def random_rtdetr_r18():
    """RT-DETRv2 with the r18vd layout (basic blocks, 3 decoder layers) and random weights: a CPU stand-in for the stock model."""
    from transformers import RTDetrResNetConfig, RTDetrV2Config, RTDetrV2ForObjectDetection

    backbone = RTDetrResNetConfig(depths=[2, 2, 2, 2], hidden_sizes=[64, 128, 256, 512], layer_type="basic", downsample_in_bottleneck=True,
                                  out_features=["stage2", "stage3", "stage4"])  # pyrefly: ignore[unexpected-keyword]
    config = RTDetrV2Config(backbone_config=backbone, encoder_in_channels=[128, 256, 512], hidden_expansion=0.5, decoder_layers=3,
                            id2label={0: "unused", 1: "left_hand", 2: "right_hand"})
    return RTDetrV2ForObjectDetection(config)


def synthetic_batch(batch_size: int, size: int, generator: torch.Generator):
    """Noise images with one to three solid boxes: red-ish = left (1), green-ish = right (2)."""
    from handtrack.train.rtdetr_augment import DetectorBatch

    pixels = torch.rand(batch_size, 3, size, size, generator=generator) * 0.3 + 0.35
    labels, visible = [], []
    for index in range(batch_size):
        count = int(torch.randint(1, 4, (1,), generator=generator))
        sizes = torch.rand(count, 2, generator=generator) * 0.3 + 0.08
        centres = sizes / 2 + torch.rand(count, 2, generator=generator) * (1 - sizes)
        classes = torch.randint(1, 3, (count,), generator=generator)
        for (cx, cy), (w, h), side in zip(centres.tolist(), sizes.tolist(), classes.tolist(), strict=True):
            pixels[index, :, int((cy - h / 2) * size):int((cy + h / 2) * size), int((cx - w / 2) * size):int((cx + w / 2) * size)] = (
                torch.tensor([0.9, 0.1, 0.1] if side == 1 else [0.1, 0.9, 0.1])[:, None, None])
        labels.append({"class_labels": classes, "boxes": torch.cat([centres, sizes], dim=1)})
        visible.append(torch.randint(5, 22, (count,), generator=generator))
    return DetectorBatch(pixels, labels, visible)


def test_lr_factor_warmup_cosine_and_step() -> None:
    from handtrack.train.rtdetr_loop import TrainSettings, lr_factor

    cosine = TrainSettings(max_steps=1000, warmup_steps=100, schedule="cosine", min_lr_ratio=0.01)
    assert lr_factor(0, cosine) == pytest.approx(0.01)
    assert lr_factor(99, cosine) == pytest.approx(1.0)
    assert lr_factor(100, cosine) == pytest.approx(1.0)
    assert lr_factor(550, cosine) == pytest.approx(0.505)
    assert lr_factor(1000, cosine) == pytest.approx(0.01)
    flat = TrainSettings(max_steps=1000, warmup_steps=0, schedule="flat-step", step_at=0.8)
    assert lr_factor(799, flat) == 1.0 and lr_factor(800, flat) == 0.1


def test_strong_augmentation_stops_near_the_end() -> None:
    from handtrack.train.rtdetr_augment import AugmentSettings
    from handtrack.train.rtdetr_loop import TrainSettings, augment_for_step

    settings = TrainSettings(max_steps=100, strong_augment_until=0.9)
    base = AugmentSettings(zoom_p=0.5, photometric_p=0.5, flip_p=0.5)
    assert augment_for_step(89, settings, base) == base
    late = augment_for_step(90, settings, base)
    assert late.zoom_p == 0.0 and late.photometric_p == 0.0 and late.flip_p == 0.5


def test_param_groups_backbone_scale_and_no_decay_on_norms() -> None:
    from handtrack.train.rtdetr_loop import TrainSettings, param_groups

    model = random_rtdetr_r18()
    groups = {group["name"]: group for group in param_groups(model, TrainSettings(backbone_lr_scale=0.1, weight_decay=1e-4))}
    assert groups["backbone/decay"]["lr_scale"] == 0.1 and groups["rest/decay"]["lr_scale"] == 1.0
    assert groups["rest/no_decay"]["weight_decay"] == 0.0 and groups["rest/decay"]["weight_decay"] == 1e-4
    assert all(p.ndim <= 1 for p in groups["rest/no_decay"]["params"])  # pyrefly: ignore[not-iterable]
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert sum(p.numel() for g in groups.values() for p in g["params"]) == trainable  # pyrefly: ignore[not-iterable]


def test_ema_ramps_towards_the_model() -> None:
    from handtrack.train.rtdetr_loop import ModelEMA

    model = torch.nn.Linear(2, 2)
    ema = ModelEMA(model, decay=0.9, warmup_steps=1)
    with torch.no_grad():
        model.weight.add_(1.0)
    before = ema.module.weight.clone()
    ema.update()
    decay = 0.9 * (1 - torch.exp(torch.tensor(-1.0)))
    torch.testing.assert_close(ema.module.weight, before + (1 - decay) * 1.0)


def make_trainer(run_dir: Path, steps: int, resume: bool = False, export_dir: Path | None = None):
    from handtrack.train.rtdetr_augment import AugmentSettings
    from handtrack.train.rtdetr_loop import RTDetrTrainer, TrainSettings

    settings = TrainSettings(max_steps=steps, warmup_steps=2, bf16=False, log_every=2, summary_every=2, validate_every=3, ema_warmup_steps=2)
    return RTDetrTrainer(random_rtdetr_r18(), settings, AugmentSettings(), run_dir, "cpu", export_dir=export_dir, resume=resume)


def batches(seed: int, size: int = 128):

    generator = torch.Generator().manual_seed(seed)
    while True:
        yield synthetic_batch(2, size, generator)


def test_run_validates_checkpoints_and_resumes(tmp_path: Path) -> None:

    validation = [synthetic_batch(2, 128, torch.Generator().manual_seed(7))]
    run_dir = tmp_path / "run"
    state = make_trainer(run_dir, 4, export_dir=tmp_path / "nas").run(batches(0), lambda: validation)
    assert state.step == 4
    assert [record.step for record in state.history] == [3, 4]  # cadence, then the final validation
    assert (run_dir / "last.pt").exists() and (run_dir / "best.pt").exists()
    assert (tmp_path / "nas" / "run" / "best_ema" / "best.json").exists()
    assert (tmp_path / "nas" / "run" / "best_ema" / "model.safetensors").exists()
    lines = [json.loads(line) for line in (run_dir / "train.jsonl").read_text().splitlines()]
    kinds = [line["kind"] for line in lines]
    assert kinds.count("step") == 4 and kinds.count("validation") == 2 and "summary" in kinds
    step = next(line for line in lines if line["kind"] == "step")
    assert step["images"] == 2 and step["data_wait_ms"] >= 0 and step["compute_ms"] > 0
    assert set(next(line for line in lines if line["kind"] == "validation")["metrics"]) >= {"ap50", "ap75", "ap50_left", "recall_vis5-16", "fp_per_image"}

    resumed = make_trainer(run_dir, 6, resume=True)
    assert resumed.state.step == 4 and resumed.ema.updates == 4 and len(resumed.state.history) == 2
    final = resumed.run(batches(1), lambda: validation)
    assert final.step == 6 and [record.step for record in final.history] == [3, 4, 6]


def test_sigterm_saves_last_and_returns(tmp_path: Path) -> None:
    from handtrack.train.rtdetr_augment import DetectorBatch

    def stopping():
        for index, batch in enumerate(batches(0)):
            if index == 2:
                os.kill(os.getpid(), signal.SIGTERM)
            yield batch

    validation: list[DetectorBatch] = [synthetic_batch(2, 128, torch.Generator().manual_seed(7))]
    run_dir = tmp_path / "run"
    state = make_trainer(run_dir, 100).run(stopping(), lambda: validation)
    assert state.step == 3  # the third batch was in hand when the signal arrived: it trains, then the loop stops
    assert make_trainer(run_dir, 100, resume=True).state.step == 3


def test_time_based_validation_and_loader_failure_checkpoint(tmp_path: Path) -> None:
    from dataclasses import replace


    validation = [synthetic_batch(2, 128, torch.Generator().manual_seed(7))]
    trainer = make_trainer(tmp_path / "timed", 2)
    trainer.settings = replace(trainer.settings, validate_every=1000, validate_every_s=0.0)
    assert [record.step for record in trainer.run(batches(0), lambda: validation).history] == [1, 2]

    def failing():
        yield next(batches(0))
        raise RuntimeError("decoder died")

    with pytest.raises(RuntimeError, match="decoder died"):
        make_trainer(tmp_path / "failing", 10).run(failing(), lambda: validation)
    assert make_trainer(tmp_path / "failing", 10, resume=True).state.step == 1
