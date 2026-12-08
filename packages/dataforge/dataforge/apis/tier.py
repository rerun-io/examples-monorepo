"""``dataforge-tier``: download, convert and register one size tier of a dataset (``dataforge.tiers``) into a catalog.

The raw and layer roots come from ``DATAFORGE_RAW_ROOT`` and ``DATAFORGE_OUTPUT_ROOT``, as for every verb; point the output root
at the tier's own folder (``dataforge-<tier>/<name>``) and ``--catalog-url`` at a catalog of its own for a smoke run.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from time import perf_counter

from dataforge import tiers
from dataforge.apis import convert, download, preview, register
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig
from dataforge.datasets.registry import AnnotatedDatasetUnion
from dataforge.datasets.robocap import RobocapConfig


@dataclass
class Config:
    """Run the dataset's verbs on one tier, one after the other, and print each one's wall time."""

    catalog_url: str
    """gRPC URL of the catalog the tier is registered into; deliberately no default, so a smoke run never lands on a shared one."""
    dataset: AnnotatedDatasetUnion = field(default_factory=RobocapConfig)
    """Dataset to run; the tier selects its segments, so it takes no ``--sequences``."""
    tier: str = "smoke"
    """smoke, small, full, or a final-output budget ``<N>gb``."""
    confirm_over_1tb: bool = False
    """Start a selection whose estimated final output passes 1 TB."""
    keep_raw: bool = False
    """Keep the tier's raw files after convert (re-converting while iterating on a converter skips the download)."""


def main(config: Config) -> None:
    """download → convert → (``dataforge-soma-x`` for a dataset with GPU layers) → register → preview → register the preview and
    publish the blueprints, stopping at the first failure."""
    selected: DataforgeDatasetConfig = tiers.narrow(config.dataset, config.tier, confirm=config.confirm_over_1tb)
    dataset: DataforgeDataset = selected.setup()
    # SHOW3D and Gen-HumanEgo delete their raw files by their own keep_raw, not convert's.
    own_raw: bool = config.keep_raw and any(f.name == "keep_raw" for f in fields(config.dataset))
    converted: DataforgeDatasetConfig = replace(config.dataset, keep_raw=True) if own_raw else config.dataset  # pyrefly: ignore[unexpected-keyword]
    confirm: bool = config.confirm_over_1tb
    steps: list[tuple[str, Callable[[], object]]] = [
        ("download", lambda: download.main(download.Config(dataset=config.dataset, tier=config.tier, confirm_over_1tb=confirm))),
        ("convert", lambda: convert.main(convert.Config(dataset=converted, tier=config.tier, confirm_over_1tb=confirm, keep_raw=config.keep_raw))),
    ]
    if dataset.gpu_layers:  # the GPU step lives in its own (CUDA) environment
        command: list[str] = ["pixi", "run", "--frozen", "-e", "dataforge-soma-x", "dataforge-soma-x", "--dataset", selected.name, "--sequences", *(selected.sequences or ())]
        steps.append(("dataforge-soma-x", lambda: subprocess.run(command, check=True)))
    # The card is published once, after the preview layer is registered: a viewer keeps the card it first loads.
    layers = register.Config(dataset=config.dataset, tier=config.tier, catalog_url=config.catalog_url, blueprints=False)
    steps += [
        ("register", lambda: register.main(layers)),
        ("preview", lambda: preview.main(preview.Config(dataset=config.dataset, tier=config.tier, catalog_url=config.catalog_url))),
        ("register preview and blueprints", lambda: register.main(replace(layers, blueprints=True))),
    ]
    for name, run in steps:
        started: float = perf_counter()
        run()
        print(f"{config.tier} {selected.name} {name}: {perf_counter() - started:.1f} s")
