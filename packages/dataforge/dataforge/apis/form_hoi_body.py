"""``dataforge-form-hoi-body``: write the FORM-HOI ``soma`` GPU layer (runs in ``dataforge-soma-x``)."""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
from simplecv.run_record import start_run

from dataforge import paths
from dataforge.apis.tier import gpu_layer_problem
from dataforge.datasets.base import RUN_ENVIRONMENT
from dataforge.datasets.form_hoi import DATASET, FormHoiConfig, FormHoiDataset
from dataforge.datasets.form_hoi_body import SOMA_LAYER, SOMA_LOD, BodyTrack, SomaLod, read_soma_params, write_soma_layer
from dataforge.datasets.form_hoi_forward import soma_track, soma_x_assets
from dataforge.datasets.form_hoi_source import read_episode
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
    episodes, assets = dataset.selected(), None
    print(f"dataforge-form-hoi-body: {len(episodes)} episode(s) under {dataset.config.root} -> {paths.output_root()}")
    for identity, source in episodes:
        targets, pending = dataset.pending_layers(identity, force=config.force, roots=[dataset.config.root])
        target, episode = targets[SOMA_LAYER], read_episode(source)
        check_kw = dict(recording_id=identity.recording_id, expected_props={"soma:lod": config.soma_lod}, expected_components=dataset.gpu_layer_components.get(SOMA_LAYER), expected_static=dataset.gpu_layer_static.get(SOMA_LAYER), expected_frames=episode.count, expected_times_ns=episode.times_ns)
        if SOMA_LAYER not in pending:
            if (problem := gpu_layer_problem(target, **check_kw)) is None:
                print(f"  {identity.recording_id}: {SOMA_LAYER} exists, skipped")
                continue
            print(f"  {identity.recording_id}: existing {SOMA_LAYER} unusable ({problem}), writing new version")
            target = paths.write_target(paths.rrd_path(paths.output_root(), layer=SOMA_LAYER, identity=identity), force=True)
        assets = assets or soma_x_assets(config.assets)
        dataset.timer, t0 = SequenceTimer(), time.perf_counter()
        if config.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        soma: BodyTrack = soma_track(read_soma_params(episode.soma_params_path), assets=assets, lod=config.soma_lod, device=config.device)
        fwd_s, peak = time.perf_counter() - t0, (torch.cuda.max_memory_allocated() / 1e6 if config.device == "cuda" else 0.0)
        try:
            with dataset.layer_recording(identity, SOMA_LAYER, target, exclusive=True) as rec:
                write_soma_layer(rec, soma, times_ns=episode.times_ns, frame_indices=episode.frame_indices)
        except FileExistsError:
            if (problem := gpu_layer_problem(target, **check_kw)) is not None:
                raise RuntimeError(f"{target}: concurrent write left invalid {SOMA_LAYER} ({problem})") from None
            print(f"  {identity.recording_id}: {SOMA_LAYER} published concurrently, skipped")
            continue
        size: int = target.stat().st_size
        print(f"  {identity.recording_id}: soma {size / 1e6:.1f} MB ({size / episode.count / 1e3:.1f} KB/f); fwd {fwd_s:.2f} s, peak {peak:.0f} MB, total {time.perf_counter() - t0:.1f} s ({episode.count} f)")
