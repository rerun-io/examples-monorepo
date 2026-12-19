"""The catalog side of ``dataforge-register``: publish a dataset's blueprints, and ``dataforge-ingest``'s batch registration.
Kept apart from its command line so ``dataforge-ingest`` registers without importing every dataset (``datasets.registry``)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import rerun.blueprint as rrb
from rerun.catalog import DatasetEntry, OnDuplicateSegmentLayer
from simplecv.catalog_layers import register_named_blueprint

from dataforge import blueprints, paths, preview, schema, writing
from dataforge.datasets.base import DataforgeDataset
from dataforge.timing import SequenceTimer

DEFAULT_BLUEPRINT: str = "default"
"""Name of the segment default blueprint. Names are per dataset, so they carry no catalog prefix."""
TABLE_BLUEPRINT: str = "table"
"""Name of the segment-table blueprint."""


def register_batch(entry: DatasetEntry, files_by_layer: dict[str, list[Path]], on_duplicate: OnDuplicateSegmentLayer, timer: SequenceTimer) -> None:
    """Register one batch of segments in two calls: the first layer (base) alone, then every other layer in one call (a layer
    name per file), timed as ``register:<first layer>`` and ``register:derived``. The server's work per call grows with the dataset, so
    two calls a batch instead of one per layer; the derived layers still register after their base."""
    first, *rest = files_by_layer
    with timer.stage(f"register:{first}"):
        entry.register([path.resolve().as_uri() for path in files_by_layer[first]], layer_name=first, on_duplicate=on_duplicate).wait()
    files: list[tuple[str, Path]] = [(layer, path) for layer in rest for path in files_by_layer[layer]]
    if files:
        with timer.stage("register:derived"):
            uris: list[str] = [path.resolve().as_uri() for _, path in files]
            entry.register(uris, layer_name=[layer for layer, _ in files], on_duplicate=on_duplicate).wait()


def register_sources(entry: DatasetEntry, dataset: DataforgeDataset, segments: list[str], on_duplicate: OnDuplicateSegmentLayer, timer: SequenceTimer) -> None:
    """Register the dataset's ``source_layer`` of each segment from the source's own file, timed as ``register:<layer>``;
    nothing for a dataset without one. The file keeps its own recording id, so the segment id is given."""
    if dataset.source_layer is None or not segments:
        return
    with timer.stage(f"register:{dataset.source_layer}"):
        uris: list[str] = [dataset.source_uri(segment) for segment in segments]
        entry.register(uris, layer_name=dataset.source_layer, segment_id=segments, on_duplicate=on_duplicate).wait()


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


@dataclass(frozen=True, slots=True)
class SavedBlueprints:
    """The two ``.rbl`` files ``save_blueprints`` wrote, by the segment table they were built for."""

    columns: list[str]
    """The segment table's columns when they were built."""
    published: writing.PublishedColumns
    """The columns the table blueprint names."""


def save_blueprints(entry: DatasetEntry, dataset: DataforgeDataset, default_path: Path, table_path: Path, *, application_id: str) -> SavedBlueprints:
    """Write the dataset's published segment layout and table blueprint (``published_layouts``, the preview card once ``entry``
    has a preview layer) as two ``.rbl`` files of ``application_id``, built for ``entry``'s segment table as it is now."""
    segment_layout, table_layout = published_layouts(entry, dataset)
    timeline: str = schema.TIMELINE
    if isinstance(table_layout, rrb.Blueprint) and preview.has_preview(entry):  # one built segment is enough to turn the cards on
        table_layout, timeline = preview.preview_card(table_layout), schema.PREVIEW_TIMELINE
    with writing.atomic_write(default_path) as temp_path:
        segment_layout.save(application_id, str(temp_path))
    columns: list[str] = entry.segment_table().schema().names
    if isinstance(table_layout, rrb.table.TableBlueprint):  # a dataset's own table, complete with its timeline and columns
        with writing.atomic_write(table_path) as temp_path:
            table_layout.save(application_id, str(temp_path))
        return SavedBlueprints(columns, writing.published_columns(dataset.table_fields(), columns))
    published: writing.PublishedColumns = writing.save_table_blueprint(
        table_layout,
        table_path,
        timeline=timeline,
        loop=timeline == schema.PREVIEW_TIMELINE,
        fields=dataset.table_fields(),
        columns=columns,
        application_id=application_id,
    )
    return SavedBlueprints(columns, published)


def republish_blueprints(entry: DatasetEntry, dataset: DataforgeDataset, catalog_name: str, output_root: Path) -> list[str]:
    """Publish fresh default blueprints and the dataset's ``extra_blueprints``, and retire their previous catalog entries; returns the segment table's columns the table
    blueprint was built for (a later registration that changes them calls for a new publication)."""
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
    table_path: Path = paths.blueprint_path(output_root, catalog_name, segment_table=True, stamp=stamp).resolve()
    saved: SavedBlueprints = save_blueprints(entry, dataset, blueprint_path, table_path, application_id=catalog_name)
    register_named_blueprint(entry, blueprint_path.as_uri(), DEFAULT_BLUEPRINT)
    register_named_blueprint(entry, table_path.as_uri(), TABLE_BLUEPRINT, table=True)
    for suffix, layout in dataset.extra_blueprints():  # named, never the default; files start with catalog_name, so retiring deletes them
        extra_path: Path = paths.blueprint_path(output_root, f"{catalog_name}-{suffix.replace(' ', '-')}", stamp=stamp).resolve()
        with writing.atomic_write(extra_path) as temp_path:
            published_segment_layout(dataset, layout).save(catalog_name, str(temp_path))
        register_named_blueprint(entry, extra_path.as_uri(), suffix, set_default=False)
    # The viewer refuses a table whose blueprint names a column the table lacks; check against the table as it is now.
    unknown: list[str] = writing.unknown_table_columns(saved.published, entry.segment_table().schema().names)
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
    return saved.columns
