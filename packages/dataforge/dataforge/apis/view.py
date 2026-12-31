"""``dataforge-view``: open one converted recording — every layer of it — from disk."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import rerun as rr
from simplecv.rerun_log_utils import RerunTyroConfig

from dataforge import paths
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig, select_recordings
from dataforge.datasets.registry import AnnotatedDatasetUnion
from dataforge.datasets.robocap import RobocapConfig


@dataclass
class Config:
    """View one converted recording: its base layer and every derived layer on disk."""

    rr_config: RerunTyroConfig = field(default_factory=RerunTyroConfig)
    """Viewer/save/connect behaviour; pass ``--rr-config.headless`` without a display."""
    dataset: AnnotatedDatasetUnion = field(default_factory=RobocapConfig)
    """Dataset to view; its registry key prefixes the recording filenames. ``<dataset> --sequences X`` opens the one recording X
    names by the generic rule (``select_recordings``: recording id, key or one part); without it, the first one found."""


def main(config: Config) -> None:
    """Load the selected recording's layers into the stream configured by ``rr_config``.

    The base layer is what a sequence is selected by, but every layer shares its
    recording id, so handing the viewer the siblings too merges them onto the
    same entities — which is the only way an msd recording shows its ground truth.
    """
    dataset_config: DataforgeDatasetConfig = config.dataset
    dataset: DataforgeDataset = dataset_config.setup()
    name: str = dataset_config.name
    base_root: Path = dataset.layer_root(paths.BASE_LAYER) / paths.BASE_LAYER
    candidates: list[Path] = select_recordings(dataset.layer_files(dataset.layers)[paths.BASE_LAYER], dataset_config.recording_prefix, dataset_config.sequences)
    if not candidates:
        raise FileNotFoundError(f"no {paths.BASE_LAYER}-layer rrd for {name} under {base_root}")
    if dataset_config.sequences is not None and len(candidates) > 1:
        raise ValueError(f"--sequences {' '.join(dataset_config.sequences)} names {len(candidates)} recordings, view opens one: {[path.stem for path in candidates]}")

    # The file name is the recording id, and the sibling layers are that same
    # name under another layer directory.
    selected: Path = candidates[0]
    versions: list[Path] = [paths.current_version(dataset.layer_root(layer) / layer / selected.name) for layer in dataset.layers]
    found: list[Path] = [path for path in versions if path.suffix == ".rrd" and path.is_file()]  # a dropped layer's is its tombstone
    print(f"viewing {', '.join(str(path) for path in found)}")
    for layer_path in found:
        rr.log_file_from_path(layer_path)
