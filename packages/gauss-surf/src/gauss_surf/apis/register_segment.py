"""Seed a development catalog with one ARKitScenes segment.

Layouts are not registered here: the dataforge ``arkitscenes`` dataset publishes them (``dataforge-register
arkitscenes``), the gauss-surf one as the named blueprint "dataforge-arkitscenes with gauss-surf".
"""

from dataclasses import dataclass, field
from pathlib import Path

from arkitscenes_download.paths import ALL_LAYER_NAMES, BASE_LAYER, DATASET, current_layer_file
from rerun.catalog import CatalogClient, DatasetEntry

from gauss_surf.catalog import DEFAULT_CATALOG_URL, DEFAULT_DATASET_NAME, connect_catalog, register_layer
from gauss_surf.contracts import LAYERS


@dataclass(frozen=True, slots=True)
class Config:
    """Configuration for reseeding one development-catalog segment."""

    video_id: str
    """Segment identifier to register: the dataforge recording id ``arkitscenes__<video_id>``."""
    dataset_root: Path
    """The dataforge ``arkitscenes`` output root, layer-major: ``<layer>/arkitscenes__<video_id>.rrd``."""
    catalog_url: str = DEFAULT_CATALOG_URL
    """Target Rerun catalog server URL."""
    dataset_name: str = DEFAULT_DATASET_NAME
    """Target dataset, created when absent."""
    extra_rrds: list[Path] = field(default_factory=list)
    """Optional derived-layer RRDs; each layer name is inferred from its parent directory."""
    recover_derived_layers: bool = False
    """Register the complete local derived-layer recovery list in addition to standard layers."""


def recovery_rrds(video_id: str) -> list[Path]:
    """Resolve the complete local derived-layer recovery list for one segment."""
    return [Path(pattern.format(video_id=video_id)) for pattern in LAYERS.values()]


def existing_recovery_rrds(video_id: str) -> list[Path]:
    """Resolve the derived-layer recovery paths that have already been generated."""
    return [path for path in recovery_rrds(video_id) if path.is_file()]


def main(config: Config) -> None:
    """Register the segment's dataforge and CA-1M layers present under ``dataset_root``, then the extras."""
    capture: str = config.video_id.removeprefix(f"{DATASET}__")
    found: dict[str, Path] = {layer_name: current_layer_file(config.dataset_root, layer_name, capture) for layer_name in ALL_LAYER_NAMES}
    standard_paths: dict[str, Path] = {layer_name: path for layer_name, path in found.items() if path.is_file()}
    extra_rrds: list[Path] = list(
        dict.fromkeys([*(existing_recovery_rrds(config.video_id) if config.recover_derived_layers else []), *config.extra_rrds])
    )
    missing_paths: list[Path] = [found[BASE_LAYER]] if BASE_LAYER not in standard_paths else []
    missing_extras: list[Path] = [path for path in extra_rrds if not path.is_file()]
    if missing_paths or missing_extras:
        missing_lines: str = "\n".join(f"  {path}" for path in [*missing_paths, *missing_extras])
        raise SystemExit(f"required RRD files are missing:\n{missing_lines}")

    extra_layers: dict[str, Path] = {}
    extra_path: Path
    for extra_path in extra_rrds:
        # Layer-major trees name the parent after the layer; per-segment trees
        # (data/ultrawide_signals/<video_id>/<layer>.rrd) name the file instead.
        layer_name: str = extra_path.stem if extra_path.parent.name == config.video_id else extra_path.parent.name
        if layer_name in ALL_LAYER_NAMES or layer_name in extra_layers:
            raise SystemExit(f"duplicate or reserved extra layer name {layer_name!r} inferred from {extra_path}")
        extra_layers[layer_name] = extra_path

    client: CatalogClient = connect_catalog(config.catalog_url, config.dataset_name, create_missing=True)
    dataset: DatasetEntry = client.get_dataset(config.dataset_name)
    layer_name: str
    rrd_path: Path
    for layer_name, rrd_path in (*standard_paths.items(), *extra_layers.items()):
        register_layer(dataset, rrd_path, layer_name)
        print(f"registered {layer_name}: {rrd_path}")
    print(
        f"segment {config.video_id}: cleanly replaced {len(standard_paths) + len(extra_layers)} layers "
        f"in dataset {config.dataset_name!r}"
    )
