"""``dataforge-register``: register a dataset's rrd layers into a local Rerun catalog.

One catalog dataset holds every layer under ``output_root()`` (and a sub-dataset's parent
layers, from the parent's output root), keyed by the directory it sits in: ``base`` is the sensor recording each converter writes and
is required. Each dataset declares its derived layers, which share the base
recording identity. A declared layer with no files is not registered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from socket import gethostname
from time import perf_counter

from rerun.catalog import CatalogClient, DatasetEntry, OnDuplicateSegmentLayer

from dataforge import paths, preview, tiers
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig, select_recordings
from dataforge.datasets.registry import AnnotatedDatasetUnion
from dataforge.datasets.robocap import RobocapConfig
from dataforge.registration import register_sources, republish_blueprints
from dataforge.timing import RegisterRecord, SequenceTimer, append_record
from dataforge.trail import TRAIL_LAYER


@dataclass
class Config:
    """Register a dataset's converted recordings into a catalog."""

    dataset: AnnotatedDatasetUnion = field(default_factory=RobocapConfig)
    """Dataset whose rrds get registered, into the catalog dataset ``dataforge.<tier>.<name>``. ``<dataset> --sequences a b`` registers only
    the files those entries name by the generic rule (``select_recordings``: recording id, key or one part), whatever rule the
    dataset's own ``discover`` applies."""
    tier: str = "full"
    """smoke, bench, small, full or ``<N>gb`` (``dataforge.tiers``): registers the tier's output root, every segment in it, into
    ``dataforge.<tier>.<name>`` (full: ``dataforge.full.<name>``)."""
    catalog_url: str = "rerun+http://127.0.0.1:51235"
    """gRPC URL of a locally running ``rerun server`` catalog."""
    catalog_name: str | None = None
    """Override the catalog name (default from ``--tier``) without changing file identities."""
    blueprints: bool = True
    """Publish the segment and card blueprints. ``--no-blueprints`` before a ``dataforge-preview`` step: a viewer keeps the card it
    first loads, so the card is published once, by the register after the preview layer exists."""
    replace: bool = False
    """Re-register a layer the catalog already holds for a segment, instead of skipping it.

    Use ``dataforge-swap-layer`` for gated replacement on the shared server.

    Registration is normally ``SKIP``, so re-running it over a corpus is cheap
    and idempotent. But a regenerated layer — ``rm gt/*.rrd`` and a convert, per
    README#the-layer-rule — is a *new file at a registered path*, and ``SKIP``
    leaves the server serving the old registration: the rebuilt rrd stays
    unregistered and nothing says so. ``--replace`` is what to use after a
    rebuild."""


def main(config: Config) -> None:
    """Create the dataset if needed, register every layer's rrds (idempotent), and republish its blueprints."""
    timer: SequenceTimer = SequenceTimer()
    dataset_config: DataforgeDatasetConfig = config.dataset
    dataset: DataforgeDataset = dataset_config.setup()
    name: str = dataset_config.name
    output_root: Path = paths.output_root()
    tiers.require_tier_root(config.tier, output_root)
    # dataforge-trail and dataforge-preview write the derived trail and preview layers
    layers: tuple[str, ...] = tuple(dict.fromkeys((*dataset.layers, TRAIL_LAYER, preview.PREVIEW_LAYER)))
    paths_by_layer: dict[str, list[Path]] = dataset.layer_files(layers)
    if dataset_config.sequences is not None:
        wanted: set[str] = {path.stem for path in select_recordings(paths_by_layer[paths.BASE_LAYER], dataset_config.recording_prefix, dataset_config.sequences)}
        paths_by_layer = {layer: [path for path in files_of_layer if path.stem in wanted] for layer, files_of_layer in paths_by_layer.items()}
    if not paths_by_layer[paths.BASE_LAYER]:
        raise FileNotFoundError(f"no {paths.BASE_LAYER}-layer rrds for {name} under {dataset.layer_root(paths.BASE_LAYER) / paths.BASE_LAYER}")

    catalog_name: str = config.catalog_name or tiers.catalog_name(name, config.tier)
    client: CatalogClient = CatalogClient(config.catalog_url)
    entry: DatasetEntry = client.create_dataset(catalog_name, exist_ok=True)
    on_duplicate: OnDuplicateSegmentLayer = OnDuplicateSegmentLayer.REPLACE if config.replace else OnDuplicateSegmentLayer.SKIP
    for layer, rrd_paths in paths_by_layer.items():
        if not rrd_paths:
            continue  # a derived layer nobody has produced yet
        with timer.stage(layer):
            entry.register([path.resolve().as_uri() for path in rrd_paths], layer_name=layer, on_duplicate=on_duplicate).wait()

    register_sources(entry, dataset, [path.stem for path in paths_by_layer[paths.BASE_LAYER]], on_duplicate, timer)
    started: float = perf_counter()
    if config.blueprints:
        dataset.register_assets(entry, output_root)
        republish_blueprints(entry, dataset, catalog_name, output_root)
    blueprint_s: float = perf_counter() - started
    counted: str = ", ".join(f"{len(found)} {layer}" for layer, found in paths_by_layer.items() if found)
    how: str = "replacing duplicates" if config.replace else "skipping duplicates"
    print(f"registered {counted} rrds into '{catalog_name}' at {config.catalog_url} ({how})")

    append_record(
        output_root / "timing/register.jsonl",
        RegisterRecord(
            dataset=catalog_name,
            started_at=timer.started_at,
            layer_s=timer.stage_s,
            blueprint_s=blueprint_s,
            segment_count=len(paths_by_layer[paths.BASE_LAYER]),
            total_s=timer.total_s,
            host=gethostname(),
        ),
    )
