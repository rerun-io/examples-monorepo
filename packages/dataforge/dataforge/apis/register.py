"""``dataforge-register``: register a dataset's rrd layers into a local Rerun catalog.

One catalog dataset holds every layer under ``output_root()``, keyed by the
directory it sits in: ``base`` is the sensor recording each converter writes and
is required. Each dataset declares its derived layers, which share the base
recording identity. A declared layer with no files is not registered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from socket import gethostname
from time import perf_counter
from typing import Any
from urllib.parse import unquote, urlparse

import rerun.blueprint as rrb
from rerun.catalog import CatalogClient, DatasetEntry, OnDuplicateSegmentLayer
from simplecv.catalog_layers import register_named_blueprint

from dataforge import blueprints, paths, preview, schema, writing
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig, select_recordings
from dataforge.datasets.registry import AnnotatedDatasetUnion
from dataforge.datasets.robocap import RobocapConfig
from dataforge.timing import RegisterRecord, SequenceTimer, append_record
from dataforge.trail import TRAIL_LAYER

DEFAULT_BLUEPRINT: str = "default"
"""Name of the segment default blueprint. Names are per dataset, so they carry no catalog prefix."""
TABLE_BLUEPRINT: str = "table"
"""Name of the segment-table blueprint."""


@dataclass
class Config:
    """Register a dataset's converted recordings into a catalog."""

    dataset: AnnotatedDatasetUnion = field(default_factory=RobocapConfig)
    """Dataset whose rrds get registered, into the catalog dataset ``dataforge-<name>``. ``<dataset> --sequences a b`` registers only
    the files those entries name by the generic rule (``select_recordings``: recording id, key or one part), whatever rule the
    dataset's own ``discover`` applies."""
    catalog_url: str = "rerun+http://127.0.0.1:51235"
    """gRPC URL of a locally running ``rerun server`` catalog."""
    catalog_name: str | None = None
    """Override the catalog name (default ``dataforge-<dataset name>``) without changing file identities."""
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
    # dataforge-trail and dataforge-preview write the derived trail and preview layers
    layers: tuple[str, ...] = tuple(dict.fromkeys((*dataset.layers, TRAIL_LAYER, preview.PREVIEW_LAYER)))
    paths_by_layer: dict[str, list[Path]] = {layer: paths.layer_files(output_root / layer, name) for layer in layers}
    if dataset_config.sequences is not None:
        wanted: set[str] = {path.stem for path in select_recordings(paths_by_layer[paths.BASE_LAYER], name, dataset_config.sequences)}
        paths_by_layer = {layer: [path for path in files_of_layer if path.stem in wanted] for layer, files_of_layer in paths_by_layer.items()}
    if not paths_by_layer[paths.BASE_LAYER]:
        raise FileNotFoundError(f"no {paths.BASE_LAYER}-layer rrds for {name} under {output_root / paths.BASE_LAYER}")

    catalog_name: str = config.catalog_name or f"dataforge-{name}"
    client: CatalogClient = CatalogClient(config.catalog_url)
    entry: DatasetEntry = client.create_dataset(catalog_name, exist_ok=True)
    on_duplicate: OnDuplicateSegmentLayer = OnDuplicateSegmentLayer.REPLACE if config.replace else OnDuplicateSegmentLayer.SKIP
    for layer, rrd_paths in paths_by_layer.items():
        if not rrd_paths:
            continue  # a derived layer nobody has produced yet
        with timer.stage(layer):
            entry.register([path.resolve().as_uri() for path in rrd_paths], layer_name=layer, on_duplicate=on_duplicate).wait()

    dataset.register_assets(entry, output_root)
    started: float = perf_counter()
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


def published_layouts(entry: DatasetEntry, dataset: DataforgeDataset) -> tuple[rrb.Blueprint, rrb.Blueprint | rrb.table.TableBlueprint]:
    """The segment layout and the table card a dataset publishes: its own, plus a worn dataset's head trails (from its trail
    layer, ``dataforge-trail``). No segment view shows the preview layer (``preview.without_preview``). ``dataforge-preview``
    builds from the same card, so a preview copies what the card shows."""
    segment_layout, table_layout = dataset.catalog_blueprints(entry)
    if dataset.trail_rigs and isinstance(table_layout, rrb.Blueprint):
        table_layout = blueprints.with_head_trails(table_layout, dataset.trail_rigs, blueprints.CARD_TRAIL_S, whole_path=False)
    return published_segment_layout(dataset, segment_layout), table_layout


def published_segment_layout(dataset: DataforgeDataset, layout: rrb.Blueprint) -> rrb.Blueprint:
    """A segment layout as published: without the preview layer, with a worn dataset's head trails (the default and every
    ``extra_blueprints`` layout alike)."""
    layout = preview.without_preview(layout)
    if dataset.trail_rigs:
        layout = blueprints.with_head_trails(layout, dataset.trail_rigs, blueprints.TRAIL_WINDOW_S, whole_path=not dataset.path_sources)
    return layout


def republish_blueprints(entry: DatasetEntry, dataset: DataforgeDataset, catalog_name: str, output_root: Path) -> None:
    """Publish fresh default blueprints and the dataset's ``extra_blueprints``, and retire their previous catalog entries."""
    # Every run republishes the blueprints from the current code, so a new layer's columns and a changed
    # layout both land without a separate step. A live server holds registered files open (never overwrite
    # them), so the run writes new stamped files and registers them under the dataset's two names, which retires
    # the entries that held them. It then also retires every other entry the blueprint dataset listed before it
    # (unnamed ones from Rerun < 0.44, leftovers of an interrupted run) and deletes the files of all of them.
    blueprint_entries: DatasetEntry | None = entry.blueprint_dataset()  # None while the dataset has no blueprints
    retiring: dict[str, Path] = {}
    if blueprint_entries is not None:
        listed: list[dict[str, Any]] = (
            blueprint_entries.segment_table().select("rerun_segment_id", "rerun_storage_urls").to_arrow_table().to_pylist()
        )
        retiring = {row["rerun_segment_id"]: Path(unquote(urlparse(row["rerun_storage_urls"][0]).path)) for row in listed}
    stamp: str = datetime.now().strftime("%Y%m%d-%H%M%S-%f")  # microseconds: back-to-back runs never share a file name
    blueprint_path: Path = paths.blueprint_path(output_root, catalog_name, stamp=stamp).resolve()
    segment_layout, table_layout = published_layouts(entry, dataset)
    timeline: str = schema.TIMELINE
    if isinstance(table_layout, rrb.Blueprint) and preview.has_preview(entry):  # one built segment is enough to turn the cards on
        table_layout, timeline = preview.preview_card(table_layout), schema.PREVIEW_TIMELINE
    with writing.atomic_write(blueprint_path) as temp_path:
        segment_layout.save(catalog_name, str(temp_path))
    register_named_blueprint(entry, blueprint_path.as_uri(), DEFAULT_BLUEPRINT)
    table_path: Path = paths.blueprint_path(output_root, catalog_name, segment_table=True, stamp=stamp).resolve()
    columns: list[str] = entry.segment_table().schema().names
    published: writing.PublishedColumns
    if isinstance(table_layout, rrb.table.TableBlueprint):  # a dataset's own table, complete with its timeline and columns
        with writing.atomic_write(table_path) as temp_path:
            table_layout.save(catalog_name, str(temp_path))
        published = writing.published_columns(dataset.table_fields(), columns)
    else:
        published = writing.save_table_blueprint(
            table_layout, table_path, timeline=timeline, loop=timeline == schema.PREVIEW_TIMELINE, fields=dataset.table_fields(), columns=columns
        )
    register_named_blueprint(entry, table_path.as_uri(), TABLE_BLUEPRINT, table=True)
    for suffix, layout in dataset.extra_blueprints():  # named, never the default; files start with catalog_name, so retiring deletes them
        extra_path: Path = paths.blueprint_path(output_root, f"{catalog_name}-{suffix.replace(' ', '-')}", stamp=stamp).resolve()
        with writing.atomic_write(extra_path) as temp_path:
            published_segment_layout(dataset, layout).save(catalog_name, str(temp_path))
        register_named_blueprint(entry, extra_path.as_uri(), suffix, set_default=False)
    # The viewer refuses a table whose blueprint names a column the table lacks; check against the table as it is now.
    unknown: list[str] = writing.unknown_table_columns(published, entry.segment_table().schema().names)
    if unknown:
        raise ValueError(f"the '{catalog_name}' table blueprint names columns its segment table lacks, so the viewer cannot load it: {unknown}")
    if blueprint_entries is not None and retiring:
        blueprint_entries.unregister(segments_to_drop=list(retiring), layers_to_drop=[]).wait()
        # Only this dataset's own .rbl files in its blueprint directory (both resolved) are deleted: an entry can point anywhere.
        ours: list[Path] = [
            path for path in retiring.values() if path.parent == blueprint_path.parent and path.suffix == ".rbl" and path.name.startswith(catalog_name)
        ]
        for path in ours:
            path.unlink(missing_ok=True)
        print(f"retired {len(retiring)} older blueprint entries of '{catalog_name}' and deleted {len(ours)} of their files")
