"""Publish a complete named SLAM layout set for a dataset."""

from dataclasses import dataclass
from fcntl import LOCK_EX, flock
from pathlib import Path
from tempfile import mkdtemp

from rerun.catalog import CatalogClient, DatasetEntry, RegisteredBlueprint
from simplecv.catalog_layers import register_named_blueprint
from simplecv.rerun_blueprints import save_named_blueprint

from slam_rs.catalog_blueprints import OVERVIEW, catalog_blueprints

STAGED_MARKER = " [SLAM layout set "


@dataclass(frozen=True, slots=True)
class Config:
    """Publish named layouts from the dataset's camera contract."""

    catalog: str
    dataset: str
    output_dir: Path
    tracked_cameras: tuple[int, ...]
    """Physical camera positions in the dataset's tracking layout."""
    recorded_cameras: tuple[int, ...]
    """Physical camera positions in the dataset's sensor layout."""


def publish_layouts(dataset: DatasetEntry, files: dict[str, Path], version: str) -> None:
    """Activate a complete staged set before dropping any previous layout."""
    previous: list[RegisteredBlueprint] = [
        blueprint for blueprint in dataset.blueprints()
        if blueprint.name is not None and blueprint.name.split(STAGED_MARKER, 1)[0] in files
    ]
    staged: dict[str, RegisteredBlueprint] = {}
    try:
        for name, path in files.items():
            staged[name] = register_named_blueprint(dataset, path.as_uri(), f"{name}{STAGED_MARKER}{version}]", set_default=False)
    except Exception:
        archive: DatasetEntry | None = dataset.blueprint_dataset()
        if archive is not None and staged:
            archive.unregister(segments_to_drop=[bp.id for bp in staged.values()], layers_to_drop=[]).wait()
        raise

    # A failed response may still have switched the default on the server. Preserve both sets for a retry.
    dataset.set_default_blueprint(staged[OVERVIEW])
    active: RegisteredBlueprint | None = dataset.default_blueprint()
    if active is None or active.id != staged[OVERVIEW].id:
        raise RuntimeError("the staged Overview is not active; both sets remain registered")
    archive = dataset.blueprint_dataset()
    if archive is None:
        raise LookupError("the catalog did not expose the staged blueprint dataset")
    if previous:
        archive.unregister(segments_to_drop=[bp.id for bp in previous], layers_to_drop=[]).wait()
    for name, blueprint in staged.items():
        blueprint.rename(name)


def main(config: Config) -> None:
    if not config.tracked_cameras or not set(config.tracked_cameras) <= set(config.recorded_cameras):
        raise ValueError("the dataset layout needs tracked cameras drawn from its recorded cameras")
    root: Path = config.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    dataset: DatasetEntry = CatalogClient(config.catalog).get_dataset(config.dataset)
    with (root / f".{dataset.name}-slam-layouts.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        version: Path = Path(mkdtemp(prefix=f"{dataset.name}-slam-layouts-", dir=root))
        version.chmod(0o755)
        files: dict[str, Path] = {}
        for index, (name, blueprint) in enumerate(catalog_blueprints(config.tracked_cameras, config.recorded_cameras)):
            path: Path = version / f"{index}.rbl"
            save_named_blueprint(blueprint, config.dataset, path)
            files[name] = path
        publish_layouts(dataset, files, version.name)
    print(f"Published {len(files)} SLAM layouts for {config.dataset} from {version}", flush=True)
