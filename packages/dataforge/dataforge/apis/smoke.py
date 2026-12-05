"""``dataforge-smoke``: download, convert and register a dataset's smoke sample (``smoke_sequences``) into a catalog.

The raw and layer roots come from ``DATAFORGE_RAW_ROOT`` and ``DATAFORGE_OUTPUT_ROOT``, as for every verb; point both at fresh
directories, and ``--catalog-url`` at a catalog of its own, so a smoke run never mixes with a corpus.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from time import perf_counter

from dataforge.apis import convert, download, register
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig
from dataforge.datasets.registry import AnnotatedDatasetUnion
from dataforge.datasets.robocap import RobocapConfig


@dataclass
class Config:
    """Run the dataset's verbs on its smoke sample, one after the other, and print each one's wall time."""

    catalog_url: str
    """gRPC URL of the catalog the sample is registered into; deliberately no default, so a smoke run never lands on a shared one."""
    dataset: AnnotatedDatasetUnion = field(default_factory=RobocapConfig)
    """Dataset to smoke; its ``smoke_sequences`` replace any ``--sequences``."""
    keep_raw: bool = False
    """Keep the sample's raw files after convert (re-converting while iterating on a converter skips the download)."""


def main(config: Config) -> None:
    """download → convert → (``dataforge-soma-x`` for a dataset with GPU layers) → register, stopping at the first failure."""
    sample: DataforgeDatasetConfig = config.dataset.smoke()
    # A download that cannot select (it verifies or lists the whole corpus, or takes its own selection) gets no --sequences.
    dataset: DataforgeDataset = sample.setup()
    fetched: DataforgeDatasetConfig = sample if dataset.download_selects else replace(sample, sequences=None)
    # SHOW3D and Gen-HumanEgo delete their raw files by their own keep_raw, not convert's.
    own_raw: bool = config.keep_raw and any(f.name == "keep_raw" for f in fields(sample))
    converted: DataforgeDatasetConfig = replace(sample, keep_raw=True) if own_raw else sample  # pyrefly: ignore[unexpected-keyword]
    steps: list[tuple[str, Callable[[], object]]] = [
        ("download", lambda: download.main(download.Config(dataset=fetched))),
        ("convert", lambda: convert.main(convert.Config(dataset=converted, keep_raw=config.keep_raw))),
    ]
    if dataset.gpu_layers:  # the GPU step lives in its own (CUDA) environment
        command: list[str] = ["pixi", "run", "--frozen", "-e", "dataforge-soma-x", "dataforge-soma-x", "--dataset", sample.name, "--sequences", *sample.smoke_sequences]
        steps.append(("dataforge-soma-x", lambda: subprocess.run(command, check=True)))
    steps.append(("register", lambda: register.main(register.Config(dataset=sample, catalog_url=config.catalog_url))))
    for name, run in steps:
        started: float = perf_counter()
        run()
        print(f"smoke {sample.name} {name}: {perf_counter() - started:.1f} s")
