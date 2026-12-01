"""``dataforge-download``: fetch (or, for local corpora, verify) a dataset's raw tree."""

from __future__ import annotations

from dataclasses import dataclass, field

from serde.json import to_json

from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig
from dataforge.datasets.registry import AnnotatedDatasetUnion
from dataforge.datasets.robocap import RobocapConfig


@dataclass
class Config:
    """Download/verify one dataset's raw corpus."""

    dataset: AnnotatedDatasetUnion = field(default_factory=RobocapConfig)
    """Dataset to download; the raw-tree location and the selection (``<dataset> --sequences a b``, where the dataset can fetch
    one) live on the dataset config."""
    list_remote: bool = False
    """Print the source's sequences as JSON lines (key, size_bytes, files) instead of downloading."""


def main(config: Config) -> None:
    """Run the dataset's download verb; a selection the dataset cannot honour is refused, never ignored."""
    dataset_config: DataforgeDatasetConfig = config.dataset
    dataset: DataforgeDataset = dataset_config.setup()
    if dataset_config.sequences is not None:
        if config.list_remote:
            raise ValueError("--list-remote lists every sequence the source offers: drop --sequences")
        if not dataset.download_selects:
            raise ValueError(
                f"dataforge-download {dataset_config.command} cannot fetch a selection: it fetches or verifies the whole corpus; drop --sequences "
                "(dataforge-convert takes it)"
            )
    if config.list_remote:
        for sequence in dataset.remote_sequences():
            print(to_json(sequence))
        return
    dataset.download()
