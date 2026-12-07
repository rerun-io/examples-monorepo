"""Create a laser-GT-clean sub-dataset from the registered dataforge ``arkitscenes`` dataset.

Selection: captures carrying the CA-1M laser-GT layers whose largest interior
GT gap is at most a threshold (``property:gt_poses:max_interior_gap_s``). The
sub-dataset references the source's registered RRD storage — nothing is
copied, so creation takes ~a second — and registers copies of the source's blueprints
(``dataforge-register`` publishes them) under the same names: a later source republish deletes its own files. The OSS
``rerun server`` catalog is in-memory: re-run this after every server restart,
after re-registering the source dataset.
"""

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import pandas as pd
from rerun.catalog import CatalogClient, DatasetEntry, RegisteredBlueprint
from simplecv.catalog_layers import register_named_blueprint

from arkitscenes_download.paths import CATALOG_NAME, DEFAULT_CATALOG_URL


@dataclass(frozen=True, slots=True)
class Config:
    """Configuration for deriving the GT-clean sub-dataset."""

    source_dataset: str = CATALOG_NAME
    """Registered dataset to filter."""
    dataset_name: str = f"{CATALOG_NAME}-gt-clean"
    """Sub-dataset to create."""
    catalog_url: str = DEFAULT_CATALOG_URL
    """gRPC URL of the local Rerun catalog (``rerun server``)."""
    max_interior_gap_s: float = 1.0
    """Largest tolerated hole between consecutive GT frames (10 Hz grid = 0.1 s)."""


def _first(cell: Any) -> Any:
    """Unwrap a segment-table property cell (a component batch) to its scalar."""
    return cell[0] if cell is not None and hasattr(cell, "__len__") and len(cell) else None


def gt_clean_mask(segment_table: pd.DataFrame, max_interior_gap_s: float) -> pd.Series:
    """Select segments with laser GT whose largest interior gap is within tolerance."""
    has_gt: pd.Series = segment_table["property:gt_poses:provenance"].map(_first).notna()
    max_gap: pd.Series = segment_table["property:gt_poses:max_interior_gap_s"].map(_first)
    return has_gt & (max_gap <= max_interior_gap_s).fillna(False)


def copy_blueprints(source: DatasetEntry, target: DatasetEntry) -> list[str]:
    """Register copies of the blueprint files of ``source`` on ``target`` under the same names and defaults; returns the names.

    The copies go to ``<source blueprint dir>/<target name>/``: ``dataforge-register`` deletes the source's files from its
    blueprint directory when it republishes, and never touches a subdirectory, so the target's blueprints stay readable.
    """
    blueprint_dataset: DatasetEntry | None = source.blueprint_dataset()
    if blueprint_dataset is None:
        return []
    rows: list[dict[str, Any]] = blueprint_dataset.segment_table().select("rerun_segment_id", "rerun_storage_urls").to_arrow_table().to_pylist()
    storage: dict[str, str] = {row["rerun_segment_id"]: row["rerun_storage_urls"][0] for row in rows}
    defaults: set[str] = {blueprint.id for blueprint in (source.default_blueprint(), source.default_segment_table_blueprint()) if blueprint is not None}
    copied: list[str] = []
    blueprint: RegisteredBlueprint
    for blueprint in source.blueprints():
        if blueprint.name is None or blueprint.id not in storage:
            continue
        source_file: Path = Path(unquote(urlparse(storage[blueprint.id]).path))
        own_file: Path = source_file.parent / target.name / source_file.name
        own_file.parent.mkdir(exist_ok=True)
        shutil.copyfile(source_file, own_file)
        register_named_blueprint(target, own_file.as_uri(), blueprint.name, table=blueprint.kind == "table", set_default=blueprint.id in defaults)
        copied.append(blueprint.name)
    return copied


def main(config: Config) -> None:
    """Create the sub-dataset by registering the selected segments' existing storage and the source's blueprints."""
    client = CatalogClient(config.catalog_url)
    source: DatasetEntry = client.get_dataset(name=config.source_dataset)
    segment_table: pd.DataFrame = source.segment_table().df.to_pandas()
    selected: pd.DataFrame = segment_table[gt_clean_mask(segment_table, config.max_interior_gap_s)]

    uris: list[str] = []
    layers: list[str] = []
    for _, row in selected.iterrows():
        uris.extend(row["rerun_storage_urls"])
        layers.extend(row["rerun_layer_names"])
    if not uris:
        raise SystemExit(f"no segments in {config.source_dataset!r} pass gt gap <= {config.max_interior_gap_s}s")

    if config.dataset_name in client.dataset_names():
        raise SystemExit(f"dataset {config.dataset_name!r} already exists; the in-memory catalog drops it on server restart")
    sub_dataset: DatasetEntry = client.create_dataset(config.dataset_name)
    sub_dataset.register(uris, layer_name=layers).wait()
    blueprint_names: list[str] = copy_blueprints(source, sub_dataset)
    print(
        f"sub-dataset '{config.dataset_name}' at {config.catalog_url}: {len(selected)} of {len(segment_table)} segments "
        f"(laser GT present, interior gaps <= {config.max_interior_gap_s}s); blueprints {blueprint_names}"
    )
