"""``dataforge-download``: fetch (or, for local corpora, verify) a dataset's raw tree."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from serde.json import to_json

from dataforge import tiers
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig
from dataforge.datasets.registry import AnnotatedDatasetUnion
from dataforge.datasets.robocap import RobocapConfig


@dataclass
class Config:
    """Download/verify one dataset's raw corpus."""

    dataset: AnnotatedDatasetUnion = field(default_factory=RobocapConfig)
    """Dataset to download; the raw-tree location and the selection (``<dataset> --sequences a b``, where the dataset can fetch
    one) live on the dataset config."""
    tier: str = "full"
    """smoke, bench, small, full, or a final-output budget ``<N>gb`` (``dataforge.tiers``): the segments to fetch."""
    confirm_over_1tb: bool = False
    """Start a selection whose estimated final output passes 1 TB."""
    list_remote: bool = False
    """Print the source's sequences as JSON lines (key, size_bytes, files, group) instead of downloading."""


def main(config: Config) -> None:
    """Run the dataset's download verb; a selection the dataset cannot honour is refused, never ignored."""
    if config.list_remote:
        if config.dataset.sequences is not None or config.tier != "full":
            raise ValueError("--list-remote lists every sequence the source offers: drop --sequences and --tier")
        for sequence in config.dataset.setup().remote_sequences():
            print(to_json(sequence))
        return
    if config.dataset.sequences is not None and not config.dataset.setup().download_selects:
        raise ValueError(
            f"dataforge-download {config.dataset.command} cannot fetch a selection: it fetches or verifies the whole corpus; drop --sequences "
            "(dataforge-convert takes it)"
        )
    dataset_config: DataforgeDatasetConfig = tiers.narrow(config.dataset, config.tier, confirm=config.confirm_over_1tb)
    dataset: DataforgeDataset = dataset_config.setup()
    if not dataset.download_selects:  # a tier's selection: such a dataset fetches or verifies its whole corpus (TartanAir: the tier's trajectories)
        dataset = replace(dataset_config, sequences=None).setup()
    dataset.download()
