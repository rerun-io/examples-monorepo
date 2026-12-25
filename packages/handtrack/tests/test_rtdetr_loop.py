"""EgoHand RT-DETR fine-tuning loop: schedule, parameter groups, EMA, checkpoints, resume and SIGTERM, on CPU with a tiny input."""
import os
import signal
from pathlib import Path

import pytest
import torch
from serde.json import from_json

pytest.importorskip("transformers", reason="the RT-DETR loop needs transformers (handtrack-dev)")


def random_rtdetr_r18():
    """RT-DETRv2 with the r18vd layout (basic blocks, 3 decoder layers) and random weights: a CPU stand-in for the stock model."""
    from transformers import RTDetrResNetConfig, RTDetrV2Config, RTDetrV2ForObjectDetection

    backbone = RTDetrResNetConfig(depths=[1, 1, 1, 1], hidden_sizes=[16, 32, 64, 128], embedding_size=16, layer_type="basic", downsample_in_bottleneck=True,
                                  out_features=["stage2", "stage3", "stage4"])  # pyrefly: ignore[unexpected-keyword]
    config = RTDetrV2Config(backbone_config=backbone, encoder_in_channels=[32, 64, 128], d_model=32, encoder_hidden_dim=32, decoder_in_channels=[32, 32, 32], num_queries=20, num_denoising=10, decoder_layers=3,
                            id2label={0: "unused", 1: "left_hand", 2: "right_hand"})
    return RTDetrV2ForObjectDetection(config)


def synthetic_batch(batch_size: int, size: int, generator: torch.Generator):
    """Noise images with up to two solid boxes in their hand slots: red-ish = left (slot 0), green-ish = right (slot 1)."""
    from handtrack.data.robocap_rtdetr_loader import DetectorImages

    pixels = torch.rand(batch_size, 3, size, size, generator=generator) * 0.3 + 0.35
    present = torch.rand(batch_size, 2, generator=generator) < 0.7
    sizes = torch.rand(batch_size, 2, 2, generator=generator) * 0.3 + 0.08
    centres = sizes / 2 + torch.rand(batch_size, 2, 2, generator=generator) * (1 - sizes)
    for index, slot in present.nonzero().tolist():
        (cx, cy), (w, h) = centres[index, slot].tolist(), sizes[index, slot].tolist()
        pixels[index, :, int((cy - h / 2) * size):int((cy + h / 2) * size), int((cx - w / 2) * size):int((cx + w / 2) * size)] = (
            torch.tensor([0.9, 0.1, 0.1] if slot == 0 else [0.1, 0.9, 0.1])[:, None, None])
    targets = torch.where(present[..., None], torch.cat([centres, sizes], dim=-1), torch.nan)
    return DetectorImages((pixels * 255).round().to(torch.uint8), targets, torch.randint(5, 22, (batch_size, 2), generator=generator),
                          torch.zeros(batch_size, dtype=torch.int64), [("synthetic", index) for index in range(batch_size)])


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


def test_param_groups_backbone_scale_and_no_decay_on_norms_and_biases() -> None:
    from handtrack.train.rtdetr_loop import TrainSettings, param_groups

    model = torch.nn.Module()
    model.backbone = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4))
    model.head = torch.nn.Linear(4, 2)
    groups = {group["name"]: group for group in param_groups(model, TrainSettings(backbone_lr_scale=0.1, weight_decay=1e-4))}
    sizes = {name: sorted(p.numel() for p in group["params"]) for name, group in groups.items()}  # pyrefly: ignore[not-iterable]
    assert sizes == {"backbone/decay": [108], "backbone/no_decay": [4, 4, 4], "rest/decay": [8], "rest/no_decay": [2]}
    assert groups["backbone/decay"]["lr_scale"] == 0.1 and groups["rest/decay"]["lr_scale"] == 1.0
    assert groups["rest/no_decay"]["weight_decay"] == 0.0 and groups["rest/decay"]["weight_decay"] == 1e-4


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


def make_trainer(run_dir: Path, steps: int, resume: bool = False, augment: bool = True):
    from handtrack.train.rtdetr_augment import AugmentSettings
    from handtrack.train.rtdetr_loop import RTDetrTrainer, TrainSettings

    torch.manual_seed(0)  # the same random model every time (the api seeds before building the model too)
    settings = TrainSettings(max_steps=steps, warmup_steps=2, bf16=False, summary_every=2, validate_every=3, ema_warmup_steps=2)
    augment_settings = AugmentSettings() if augment else AugmentSettings(flip_p=0.0, zoom_p=0.0, photometric_p=0.0)
    return RTDetrTrainer(random_rtdetr_r18(), settings, augment_settings, run_dir, "cpu", resume=resume)


def batches(seed: int, size: int = 128):

    generator = torch.Generator().manual_seed(seed)
    while True:
        yield synthetic_batch(2, size, generator)


def test_run_validates_checkpoints_and_resumes(tmp_path: Path) -> None:
    from handtrack.train.rtdetr_loop import SummaryLog, ValidationLog

    validation = [synthetic_batch(2, 128, torch.Generator().manual_seed(7))]
    run_dir = tmp_path / "run"
    state = make_trainer(run_dir, 4).run(batches(0), lambda: validation)
    assert state.step == 4
    assert [record.step for record in state.history] == [3, 4]  # cadence, then the final validation
    assert (run_dir / "last.pt").exists() and not (run_dir / "best.pt").exists()
    assert (run_dir / "best_ema" / "best.json").exists() and (run_dir / "best_ema" / "model.safetensors").exists()
    lines = (run_dir / "train.jsonl").read_text().splitlines()
    kinds = [from_json(SummaryLog if i % 2 == 0 else ValidationLog, line).kind for i, line in enumerate(lines)]
    assert kinds == ["summary", "validation", "summary", "validation"]

    resumed = make_trainer(run_dir, 6, resume=True)
    assert resumed.state.step == 4 and resumed.ema.updates == 4 and len(resumed.state.history) == 2
    final = resumed.run(batches(1), lambda: validation)
    assert final.step == 6 and [record.step for record in final.history] == [3, 4, 6]


def test_sigterm_saves_last_and_returns(tmp_path: Path) -> None:
    def stopping():
        for index, batch in enumerate(batches(0)):
            if index == 2:
                os.kill(os.getpid(), signal.SIGTERM)
            yield batch

    validation = [synthetic_batch(2, 128, torch.Generator().manual_seed(7))]
    run_dir = tmp_path / "run"
    state = make_trainer(run_dir, 100).run(stopping(), lambda: validation)
    assert state.step == 3  # the third batch was in hand when the signal arrived: it trains, then the loop stops
    assert make_trainer(run_dir, 100, resume=True).state.step == 3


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
    none: dict[str, None] = dict.fromkeys(("ap75", "ap50_left", "ap50_right", "ap75_left", "ap75_right", "recall_vis5_16", "recall_vis17_21", "fp_per_image", "side_accuracy"))
    monkeypatch.setattr(rtdetr_loop.DetectionAccumulator, "summary", lambda self: rtdetr_loop.DetectionMetrics(images=1, ap50=next(scores), **none))
    trainer.validate([])
    assert sorted(p.name for p in trainer.run_dir.iterdir() if not p.name.startswith("last.pt")) == ["best_ema", "train.jsonl"]  # no best.pt

    def full_disk(self, *args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(RTDetrV2ForObjectDetection, "save_pretrained", full_disk)
    with pytest.raises(OSError):
        trainer.validate([])
    assert from_json(rtdetr_loop.BestCheckpoint, (trainer.run_dir / "best_ema" / "best.json").read_text()).metrics["ap50"] == 0.5
    assert make_trainer(tmp_path / "run", 10, resume=True).state.best == {"ap50": 0.5}


def test_a_resumed_run_ends_where_an_uninterrupted_one_does(tmp_path: Path) -> None:
    """Model, EMA, AdamW and the global RNG (the denoising queries draw from it) survive save_checkpoint / load_checkpoint."""
    data = [synthetic_batch(2, 128, torch.Generator().manual_seed(seed)) for seed in (1, 2)]
    validation = [synthetic_batch(2, 128, torch.Generator().manual_seed(7))]
    straight = make_trainer(tmp_path / "straight", 2, augment=False)
    straight.run(iter(data), lambda: validation)
    make_trainer(tmp_path / "split", 1, augment=False).run(iter(data[:1]), lambda: validation)
    resumed = make_trainer(tmp_path / "split", 2, resume=True, augment=False)
    resumed.run(iter(data[1:]), lambda: validation)
    for (name, a), b in zip(straight.ema.module.state_dict().items(), resumed.ema.module.state_dict().values(), strict=True):
        torch.testing.assert_close(a, b, msg=name)
    for a, b in zip(straight.model.parameters(), resumed.model.parameters(), strict=True):
        torch.testing.assert_close(a, b)


def test_wall_stop_writes_partial_minute_and_validates(tmp_path: Path) -> None:
    from dataclasses import replace

    from handtrack.train.rtdetr_loop import MinuteLog

    trainer = make_trainer(tmp_path, 100)
    trainer.settings = replace(trainer.settings, max_wall_seconds=1e-6)
    batch = replace(next(batches(7)), fetch_time_s=1.0, decode_time_s=3.0)
    state = trainer.run(iter([batch, batch]), lambda: [batch])
    assert state.step == 1 and state.history[-1].step == 1
    assert (tmp_path / "last.pt").exists() and (tmp_path / "best_ema/model.safetensors").exists()
    row = from_json(MinuteLog, (tmp_path / "minute_metrics.jsonl").read_text())
    assert row.step == row.interval_steps == 1 and row.interval_images == 2
    assert row.fetch_wait_fraction == 0.25 and row.gpu_util_mean is None
    assert row.samples_per_s == pytest.approx(2 / row.elapsed_s)
    assert row.lr == pytest.approx(trainer.settings.lr / 2)


def test_train_config_carries_one_seed_for_shuffling_and_initialization(tmp_path: Path) -> None:
    from serde.json import to_json

    from handtrack.apis.train_robocap_rtdetr import Config

    config = Config(catalog_url="test", manifest=tmp_path / "manifest", run_dir=tmp_path, seed=42)
    assert config.settings().seed == 42 and config.settings().max_wall_seconds == 7200.0
    assert from_json(Config, to_json(config)) == config


def test_sweep_fails_before_fetching_when_the_grid_is_empty(tmp_path: Path) -> None:
    from handtrack.apis.sweep_robocap_loader import Config

    with pytest.raises(ValueError, match="grid"):
        Config(catalog_url="test", manifest=tmp_path / "manifest", out=tmp_path / "sweep.jsonl", num_workers=())


def test_missing_decoder_reading_does_not_drop_gpu_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    from handtrack.train.rtdetr_loop import GpuSampler

    sampler = GpuSampler()

    def read(*args, **kwargs):
        sampler.stop.set()
        return "82, [N/A]\n"

    monkeypatch.setattr(subprocess, "check_output", read)
    sampler.sample()
    assert sampler.means() == (82.0, None)
    assert sampler.means() == (None, None)


def test_per_worker_fetch_fraction_is_weighted_by_measured_time(tmp_path: Path) -> None:
    from dataclasses import replace

    from handtrack.train.rtdetr_loop import MinuteLog

    first = replace(next(batches(7)), fetch_time_s=1.0, decode_time_s=1.0)
    second = replace(next(batches(8)), fetch_time_s=2.0, decode_time_s=6.0)
    make_trainer(tmp_path, 2).run(iter([first, second]), lambda: [first])
    row = from_json(MinuteLog, (tmp_path / "minute_metrics.jsonl").read_text())
    assert row.fetch_wait_fraction == pytest.approx(0.3)
    assert row.interval_steps == 2 and row.interval_images == 4
