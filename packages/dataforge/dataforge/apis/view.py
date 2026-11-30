"""``dataforge-view``: open one converted recording — every layer of it — from disk."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import rerun as rr
from simplecv.rerun_log_utils import RerunTyroConfig

from dataforge import paths
from dataforge.datasets import AnnotatedDatasetUnion, RobocapConfig
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig, select_sequences
from dataforge.identity import SequenceIdentity


@dataclass
class Config:
    """View one converted recording: its base layer and every derived layer on disk."""

    rr_config: RerunTyroConfig = field(default_factory=RerunTyroConfig)
    """Viewer/save/connect behaviour; pass ``--rr-config.headless`` without a display."""
    dataset: AnnotatedDatasetUnion = field(default_factory=RobocapConfig)
    """Dataset to view; its registry key prefixes the recording filenames. ``<dataset> --sequences X`` opens the one recording X
    names by the generic rule (``select_sequences``: key, recording id or one part); without it, the first one found."""


def main(config: Config) -> None:
    """Load the selected recording's layers into the stream configured by ``rr_config``.

    The base layer is what a sequence is selected by, but every layer shares its
    recording id, so handing the viewer the siblings too merges them onto the
    same entities — which is the only way an msd recording shows its ground truth.
    """
    dataset_config: DataforgeDatasetConfig = config.dataset
    dataset: DataforgeDataset = dataset_config.setup()
    name: str = dataset_config.name
    output_root: Path = paths.output_root()
    base_root: Path = output_root / paths.BASE_LAYER
    files: list[tuple[SequenceIdentity, Path]] = [(SequenceIdentity.from_recording_id(path.stem), path) for path in sorted(base_root.glob(f"{name}__*.rrd"))]
    candidates: list[Path] = [path for _, path in select_sequences(files, dataset_config.sequences)]
    if not candidates:
        raise FileNotFoundError(f"no {paths.BASE_LAYER}-layer rrd for {name} under {base_root}")
    if dataset_config.sequences is not None and len(candidates) > 1:
        raise ValueError(f"--sequences {' '.join(dataset_config.sequences)} names {len(candidates)} recordings, view opens one: {[path.stem for path in candidates]}")

    # The file name is the recording id, and the sibling layers are that same
    # name under another layer directory.
    selected: Path = candidates[0]
    found: list[Path] = [path for path in (output_root / layer / selected.name for layer in dataset.layers) if path.is_file()]
    print(f"viewing {', '.join(str(path) for path in found)}")
    for layer_path in found:
        rr.log_file_from_path(layer_path)
