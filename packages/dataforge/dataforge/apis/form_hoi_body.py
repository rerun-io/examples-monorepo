"""``dataforge-form-hoi-body``: write the ``soma`` layer, FORM-HOI's GPU layer (``FormHoiDataset.gpu_layers``).

Runs in the ``dataforge-soma-x`` environment (py-soma-x, CUDA torch). For each selected extracted episode it poses SOMA
(``dataforge.datasets.form_hoi_forward``) and writes ``soma/<recording_id>.rrd`` (``datasets.form_hoi_body``) through the dataset's
own targets and layer recording. ``dataforge-convert`` writes the ``mhr`` layer (the release ships that mesh);
``dataforge-form-hoi-check`` measures how the two agree. It prints the layer bytes per frame, the seconds per segment and
the peak GPU memory.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
from simplecv.run_record import start_run

from dataforge import paths
from dataforge.datasets.base import RUN_ENVIRONMENT
from dataforge.datasets.form_hoi import DATASET, FormHoiConfig, FormHoiDataset
from dataforge.datasets.form_hoi_body import (
    SOMA_LAYER,
    SOMA_LOD,
    BodyTrack,
    SomaLod,
    read_soma_params,
    write_soma_layer,
)
from dataforge.datasets.form_hoi_forward import soma_track, soma_x_assets
from dataforge.datasets.form_hoi_source import FormHoiEpisode, read_episode
from dataforge.identity import SequenceIdentity
from dataforge.timing import SequenceTimer


@dataclass
class Config:
    """Write the ``soma`` layer of extracted FORM-HOI episodes."""

    root: Path = field(default_factory=lambda: paths.raw_root() / DATASET)
    """Raw root of the extracted episodes (``FormHoiConfig.root``); ``dataforge-tier`` passes its own."""
    sequences: tuple[str, ...] | None = None
    """Episodes to write, named as every verb names them (a key, a recording id or a part); None writes every extracted
    episode under ``root`` into the converted tree (``paths.output_root()``)."""
    force: bool = False
    """Write a new version of a layer that already exists (``paths.write_target``)."""
    soma_lod: SomaLod = SOMA_LOD
    """SOMA's level of detail."""
    device: Literal["cuda", "cpu"] = "cuda"
    """Where the SOMA forward runs."""
    assets: Path | None = None
    """Local SOMA-X directory; None takes the pinned snapshot."""


def timed_forward(build: Callable[[], BodyTrack], device: str) -> tuple[BodyTrack, float, float]:
    """A forward, its seconds and its peak GPU memory (MB; 0 on the CPU)."""
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started: float = time.perf_counter()
    track: BodyTrack = build()
    seconds: float = time.perf_counter() - started
    return track, seconds, torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else 0.0


def write_soma(config: Config, dataset: FormHoiDataset, identity: SequenceIdentity, episode: FormHoiEpisode, target: Path, assets: Path) -> None:
    """Pose SOMA on one episode and write its layer."""
    started: float = time.perf_counter()
    soma, seconds, peak = timed_forward(
        lambda: soma_track(read_soma_params(episode.soma_params_path), assets=assets, lod=config.soma_lod, device=config.device), config.device
    )
    with dataset.layer_recording(identity, SOMA_LAYER, target) as recording:
        write_soma_layer(recording, soma, times_ns=episode.times_ns, frame_indices=episode.frame_indices)
    size: int = target.stat().st_size
    print(f"  {identity.recording_id}: soma layer {size / 1e6:.1f} MB = {size / episode.count / 1e3:.1f} KB/frame; forward {seconds:.2f} s, peak GPU {peak:.0f} MB")
    print(f"    segment total {time.perf_counter() - started:.1f} s for {episode.count} frames")


def main(config: Config) -> None:
    """Write the dataset's GPU layer (``soma``) of every selected episode that lacks it (or a new version with ``force``);
    an existing layer file is never rewritten in place, so a registered file keeps its bytes."""
    dataset: FormHoiDataset = FormHoiDataset(FormHoiConfig(root=config.root, sequences=config.sequences))
    dataset.run = start_run(config, source=Path(__file__), environment=RUN_ENVIRONMENT)
    episodes: list[tuple[SequenceIdentity, Path]] = dataset.selected()
    assets: Path = soma_x_assets(config.assets)
    print(f"dataforge-form-hoi-body: {len(episodes)} episode(s) under {dataset.config.root} -> {paths.output_root()}")
    for identity, source in episodes:
        targets, pending = dataset.pending_layers(identity, force=config.force, roots=[dataset.config.root])
        if SOMA_LAYER not in pending:
            print(f"  {identity.recording_id}: {SOMA_LAYER} exists, skipped")
            continue
        dataset.timer = SequenceTimer()
        write_soma(config, dataset, identity, read_episode(source), targets[SOMA_LAYER], assets)
