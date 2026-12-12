"""``dataforge-form-hoi-body``: write the FORM-HOI ``soma`` GPU layer (runs in ``dataforge-soma-x``)."""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
from simplecv.run_record import start_run

from dataforge import paths
from dataforge.datasets.base import RUN_ENVIRONMENT
from dataforge.datasets.form_hoi import DATASET, FormHoiConfig, FormHoiDataset
from dataforge.datasets.form_hoi_body import SOMA_LAYER, SOMA_LOD, BodyTrack, SomaLod, read_soma_params, write_soma_layer
from dataforge.datasets.form_hoi_forward import soma_track, soma_x_assets
from dataforge.datasets.form_hoi_source import FormHoiEpisode, read_episode
from dataforge.timing import SequenceTimer


@dataclass
class Config:
    root: Path = field(default_factory=lambda: paths.raw_root() / DATASET)
    sequences: tuple[str, ...] | None = None
    force: bool = False
    soma_lod: SomaLod = SOMA_LOD
    device: Literal["cuda", "cpu"] = "cuda"
    assets: Path | None = None


def main(config: Config) -> None:
    dataset: FormHoiDataset = FormHoiDataset(FormHoiConfig(root=config.root, sequences=config.sequences))
    dataset.run = start_run(config, source=Path(__file__), environment=RUN_ENVIRONMENT)
    episodes, assets = dataset.selected(), soma_x_assets(config.assets)
    print(f"dataforge-form-hoi-body: {len(episodes)} episode(s) under {dataset.config.root} -> {paths.output_root()}")
    for identity, source in episodes:
        targets, pending = dataset.pending_layers(identity, force=config.force, roots=[dataset.config.root])
        if SOMA_LAYER not in pending:
            print(f"  {identity.recording_id}: {SOMA_LAYER} exists, skipped")
            continue
        dataset.timer = SequenceTimer()
        episode: FormHoiEpisode = read_episode(source)
        t0: float = time.perf_counter()
        if config.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        soma: BodyTrack = soma_track(read_soma_params(episode.soma_params_path), assets=assets, lod=config.soma_lod, device=config.device)
        fwd_s, peak = time.perf_counter() - t0, torch.cuda.max_memory_allocated() / 1e6 if config.device == "cuda" else 0.0
        with dataset.layer_recording(identity, SOMA_LAYER, targets[SOMA_LAYER]) as recording:
            write_soma_layer(recording, soma, times_ns=episode.times_ns, frame_indices=episode.frame_indices)
        size: int = targets[SOMA_LAYER].stat().st_size
        print(f"  {identity.recording_id}: soma {size / 1e6:.1f} MB ({size / episode.count / 1e3:.1f} KB/f); fwd {fwd_s:.2f} s, peak {peak:.0f} MB, total {time.perf_counter() - t0:.1f} s ({episode.count} f)")
