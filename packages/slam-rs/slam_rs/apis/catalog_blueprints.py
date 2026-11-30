"""Publish a complete named SLAM layout set for a dataset."""

from dataclasses import dataclass
from fcntl import LOCK_EX, flock
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp

from rerun.catalog import CatalogClient, DatasetEntry, RegisteredBlueprint
from simplecv.rerun_blueprints import save_named_blueprint

from slam_rs.catalog_blueprints import OVERVIEW, catalog_blueprints

LAYOUT_MARKER = " · SLAM "
LEGACY_MARKER = " [SLAM layout set "
LOCK_DIR = Path("/mnt/nas/ssd-8tb/scratch/.locks/slam-blueprints")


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


def publish_layouts(
    dataset: DatasetEntry, files: dict[str, Path], generation: str, *, catalog: str, lock_dir: Path = LOCK_DIR,
) -> None:
    """Replace a layout generation while holding the shared catalog-and-dataset lock."""
    lock_dir.mkdir(parents=True, exist_ok=True)
    key: str = sha256(f"{catalog.rstrip('/')}/{dataset.id}".encode()).hexdigest()
    with (lock_dir / f"{key}.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        previous: list[RegisteredBlueprint] = [
            blueprint for blueprint in dataset.blueprints()
            if blueprint.kind == "recording" and blueprint.name is not None
            and blueprint.name.split(LAYOUT_MARKER, 1)[0].split(LEGACY_MARKER, 1)[0] in files
        ]
        new: dict[str, RegisteredBlueprint] = {}
        try:
            for name, path in files.items():
                # Rerun 0.44 requires distinct catalog names. Use the final name at registration.
                new[name] = dataset.register_blueprint(path.as_uri(), f"{name}{LAYOUT_MARKER}{generation}", set_default=False)
        except Exception:
            archive: DatasetEntry | None = dataset.blueprint_dataset()
            if archive is not None and new:
                archive.unregister(segments_to_drop=[bp.id for bp in new.values()], layers_to_drop=[]).wait()
            raise

        # A failed response may have switched the default. Leave both complete sets in that case.
        dataset.set_default_blueprint(new[OVERVIEW])
        active: RegisteredBlueprint | None = dataset.default_blueprint()
        if active is None or active.id != new[OVERVIEW].id:
            raise RuntimeError("the new Overview is not active; both sets remain registered")
        retired: list[str] = [bp.id for bp in previous if bp.id != active.id]
        if retired:
            archive = dataset.blueprint_dataset()
            if archive is None:
                raise LookupError("the catalog did not expose its blueprint dataset")
            archive.unregister(segments_to_drop=retired, layers_to_drop=[]).wait()


def main(config: Config) -> None:
    if not config.tracked_cameras or not set(config.tracked_cameras) <= set(config.recorded_cameras):
        raise ValueError("the dataset layout needs tracked cameras drawn from its recorded cameras")
    root: Path = config.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    client: CatalogClient = CatalogClient(config.catalog)
    dataset: DatasetEntry = client.get_dataset(config.dataset)
    version: Path = Path(mkdtemp(prefix=f"{dataset.name}-slam-layouts-", dir=root))
    version.chmod(0o755)
    files: dict[str, Path] = {}
    for index, (name, blueprint) in enumerate(catalog_blueprints(config.tracked_cameras, config.recorded_cameras)):
        path: Path = version / f"{index}.rbl"
        save_named_blueprint(blueprint, config.dataset, path)
        files[name] = path
    publish_layouts(dataset, files, version.name.rsplit("-", 1)[-1], catalog=client.url)
    print(f"Published {len(files)} SLAM layouts for {config.dataset} from {version}", flush=True)
