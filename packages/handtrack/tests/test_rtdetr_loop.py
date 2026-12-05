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


def test_lr_factor_warmup_flat_then_step() -> None:
    from handtrack.train.rtdetr_loop import TrainSettings, lr_factor

    settings = TrainSettings(max_steps=1000, warmup_steps=100, step_at=0.8)
    assert lr_factor(0, settings) == pytest.approx(0.01)
    assert lr_factor(99, settings) == pytest.approx(1.0)
    assert lr_factor(799, settings) == 1.0 and lr_factor(800, settings) == 0.1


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
    torch.testing.assert_close(ema.module.weight, before + 0.431091)  # decay 0.9 x (1 - e^-1) = 0.568909 after one update


def test_ema_moves_a_parameter_shared_by_two_names_once() -> None:
    """The RT-DETR heads are tied (top-level class_embed is the decoder's): one interpolation per tensor, not one per name."""
    from handtrack.train.rtdetr_loop import ModelEMA

    layer = torch.nn.Linear(2, 2)
    model = torch.nn.Module()
    model.head = layer
    model.add_module("decoder_head", layer)
    ema = ModelEMA(model, decay=0.9, warmup_steps=1)
    with torch.no_grad():
        layer.weight.add_(1.0)
    before = ema.module.head.weight.clone()
    ema.update()
    torch.testing.assert_close(ema.module.head.weight, before + 0.431091)  # once; twice would be + 0.676


def make_trainer(run_dir: Path, steps: int, resume: bool = False):
    from handtrack.train.rtdetr_augment import AugmentSettings
    from handtrack.train.rtdetr_loop import RTDetrTrainer, TrainSettings

    settings = TrainSettings(max_steps=steps, warmup_steps=2, bf16=False, summary_every=2, validate_every=3, ema_warmup_steps=2)
    return RTDetrTrainer(random_rtdetr_r18(), settings, AugmentSettings(), run_dir, "cpu", resume=resume)


def batches(seed: int, size: int = 128):

    generator = torch.Generator().manual_seed(seed)
    while True:
        yield synthetic_batch(2, size, generator)


def test_run_validates_checkpoints_and_resumes(tmp_path: Path) -> None:

    validation = [synthetic_batch(2, 128, torch.Generator().manual_seed(7))]
    run_dir = tmp_path / "run"
    state = make_trainer(run_dir, 4).run(batches(0), lambda: validation)
    assert state.step == 4
    assert [record.step for record in state.history] == [3, 4]  # cadence, then the final validation
    assert (run_dir / "last.pt").exists() and not (run_dir / "best.pt").exists()
    assert (run_dir / "best_ema" / "best.json").exists() and (run_dir / "best_ema" / "model.safetensors").exists()
    kinds = [json.loads(line)["kind"] for line in (run_dir / "train.jsonl").read_text().splitlines()]
    assert kinds == ["summary", "validation", "summary", "validation"]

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


def test_sigterm_reaches_a_trainer_waiting_on_a_stalled_source(tmp_path: Path) -> None:
    """A producer that never yields must not hold the trainer: SIGTERM cancels the wait, last.pt is saved and the threads end."""
    import threading
    import time

    from handtrack.data.rtdetr_batches import RtdetrBatches

    release = threading.Event()

    def stalled():
        release.wait(60)
        yield from ()

    batches = RtdetrBatches([stalled()], batch_size=2, pool=2)
    validation = [synthetic_batch(2, 128, torch.Generator().manual_seed(7))]
    threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGTERM)).start()
    started = time.monotonic()
    try:
        state = make_trainer(tmp_path / "run", 100).run(batches, lambda: validation, cancel=batches.stop)
    finally:
        release.set()
        batches.close()
    assert time.monotonic() - started < 20 and state.step == 0 and (tmp_path / "run" / "last.pt").exists()
    assert not any(thread.is_alive() for thread in batches.threads)


def test_a_fresh_run_refuses_a_used_run_dir(tmp_path: Path) -> None:
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "train.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="resume"):
        make_trainer(tmp_path / "run", 4)


def test_a_failed_best_publication_leaves_the_previous_best_and_score(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The best score is recorded only after its weights are published: a disk failure mid-publication keeps the previous pair."""
    from transformers import RTDetrV2ForObjectDetection

    from handtrack.train import rtdetr_loop

    trainer = make_trainer(tmp_path / "run", 10)
    trainer.run_dir.mkdir(parents=True)
    scores = iter([0.5, 0.6])
    monkeypatch.setattr(rtdetr_loop.DetectionAccumulator, "summary", lambda self: {"ap50": next(scores)})
    trainer.validate([])
    assert sorted(p.name for p in trainer.run_dir.iterdir() if not p.name.startswith("last.pt")) == ["best_ema", "train.jsonl"]  # no best.pt

    def full_disk(self, *args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(RTDetrV2ForObjectDetection, "save_pretrained", full_disk)
    with pytest.raises(OSError):
        trainer.validate([])
    assert json.loads((trainer.run_dir / "best_ema" / "best.json").read_text())["metrics"] == {"ap50": 0.5}
    assert make_trainer(tmp_path / "run", 10, resume=True).state.best == {"ap50": 0.5}
