"""``dataforge-trail``: write the ``trail`` layer (``dataforge.trail``) of a worn dataset's converted segments from their files."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from dataforge import paths
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig, select_recordings
from dataforge.datasets.hocap import HocapConfig
from dataforge.datasets.registry import AnnotatedDatasetUnion
from dataforge.trail import TRAIL_LAYER, RigTrail, derive_trail


@dataclass
class Config:
    """Derive the head trails of a worn dataset from the rig poses its layers carry (no catalog, no raw data)."""

    dataset: AnnotatedDatasetUnion = field(default_factory=HocapConfig)
    """Dataset whose segments get a trail layer; ``--sequences`` selects some."""
    force: bool = False
    """Derive a new version of trail files that exist (``trail/v<stamp>/``; register it with ``dataforge-register --replace``).
    A registered rrd is never rewritten (``paths.rebuild_target``)."""


def main(config: Config) -> None:
    """One trail file per converted segment of a dataset that declares ``trail_rigs``."""
    dataset_config: DataforgeDatasetConfig = config.dataset
    dataset: DataforgeDataset = dataset_config.setup()
    if not dataset.trail_rigs:
        raise SystemExit(f"{dataset_config.name} declares no trail_rigs: its pose layers write their own trails, or nothing moves")
    root: Path = paths.output_root()
    bases: list[Path] = paths.layer_files(root / paths.BASE_LAYER, dataset_config.name)
    if dataset_config.sequences is not None:
        bases = select_recordings(bases, dataset_config.name, dataset_config.sequences)
    layers: dict[str, dict[str, Path]] = {layer: {path.stem: path for path in paths.layer_files(root / layer, dataset_config.name)} for layer in dataset.layers}
    stamp: str = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    for base in bases:
        target: Path | None = paths.rebuild_target(root / TRAIL_LAYER, base.stem, force=config.force, stamp=stamp)
        if target is None:
            print(f"skip {base.stem}: derived already (--force derives a new version)")
            continue
        files: list[Path] = [found[base.stem] for found in layers.values() if base.stem in found]  # the versions dataforge-register takes
        written: list[RigTrail] = derive_trail(files, base.stem, target, dataset.trail_rigs)
        print(f"{base.stem}: " + (", ".join(f"rig_{w.rig:02d} {w.num_poses} poses {w.span_m:.2f} m" for w in written) or "no moving rig, no file"))
