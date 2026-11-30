"""Publish a complete named SLAM layout set for a dataset."""

from dataclasses import dataclass
from fcntl import LOCK_EX, flock
from hashlib import sha256
from logging import getLogger
from pathlib import Path
from tempfile import mkdtemp

import rerun.chunk as rrc
from rerun.catalog import CatalogClient, DatasetEntry, RegisteredBlueprint
from simplecv.rerun_blueprints import save_named_blueprint

from slam_rs.catalog_blueprints import OVERVIEW, catalog_blueprints

LAYOUT_MARKER = " · SLAM "
LEGACY_MARKER = " [SLAM layout set "
LOCK_DIR = Path("/mnt/nas/ssd-8tb/scratch/.locks/slam-blueprints")
logger = getLogger(__name__)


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
        ids: dict[str, str] = {}
        for name, path in files.items():
            (store,) = rrc.RrdReader(path).blueprints()
            ids[name] = store.recording_id
        keep: set[str] = set(ids.values())
        registered: dict[str, RegisteredBlueprint] = {bp.id: bp for bp in dataset.blueprints() if bp.kind == "recording"}
        retired: list[str] = [
            bp.id for bp in registered.values()
            if bp.id not in keep and bp.name is not None
            and bp.name.split(LAYOUT_MARKER, 1)[0].split(LEGACY_MARKER, 1)[0] in files
        ]
        new: dict[str, RegisteredBlueprint] = {}
        added: list[str] = []
        try:
            for name, path in files.items():
                # Store IDs survive renames, including a rename whose response was lost.
                if ids[name] in registered:
                    new[name] = registered[ids[name]]
                else:
                    bp: RegisteredBlueprint = dataset.register_blueprint(path.as_uri(), f"{name}{LAYOUT_MARKER}{generation}", set_default=False)
                    new[name] = bp
                    added.append(bp.id)
        except Exception:
            archive: DatasetEntry | None = dataset.blueprint_dataset()
            if archive is not None and added:
                archive.unregister(segments_to_drop=added, layers_to_drop=[]).wait()
            raise

        # A failed response may have switched the default. Leave both complete sets in that case.
        dataset.set_default_blueprint(new[OVERVIEW])
        active: RegisteredBlueprint | None = dataset.default_blueprint()
        if active is None or active.id != new[OVERVIEW].id:
            raise RuntimeError("the new Overview is not active; both sets remain registered")
        if retired:
            archive = dataset.blueprint_dataset()
            if archive is None:
                raise LookupError("the catalog did not expose its blueprint dataset")
            archive.unregister(segments_to_drop=retired, layers_to_drop=[]).wait()

        pending: list[str] = [name for name, bp in new.items() if bp.name != name]
        for index, name in enumerate(pending):
            try:
                new[name].rename(name)
            except Exception:
                logger.error(
                    "%s generation %s remains active under Overview ID %s. Plain names confirmed: %s. "
                    "Rename to %r was not confirmed. Remaining names: %s. Re-run the publisher to finish.",
                    dataset.name, generation, active.id, [item for item in new if item not in pending[index:]],
                    name, pending[index + 1:],
                )
                raise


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
