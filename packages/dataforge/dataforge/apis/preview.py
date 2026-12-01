"""``dataforge-preview``: write the ``preview`` layer of a dataset's registered segments (``dataforge.preview``).

The files go to ``<output root>/preview/<segment>.rrd``, where ``dataforge-register`` registers them and then publishes
the card table on ``preview_time``. The step only reads the catalog.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import rerun.blueprint as rrb
from rerun.catalog import CatalogClient, DatasetEntry

from dataforge import paths, preview
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig, select_recordings
from dataforge.datasets.registry import AnnotatedDatasetUnion
from dataforge.datasets.robocap import RobocapConfig

# Beartype runs only under pytest (pytest-beartype imports it); its violations must escape broad handlers then.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()


@dataclass
class Config:
    """Write the preview layer of a dataset's segments; ``<dataset> --sequences a b`` selects them like ``dataforge-register``."""

    dataset: AnnotatedDatasetUnion = field(default_factory=RobocapConfig)
    """Dataset whose segments get a preview; its card decides what the preview copies."""
    catalog_url: str = "rerun+http://127.0.0.1:51235"
    """Catalog that holds the segments; only read."""
    catalog_name: str | None = None
    """Catalog dataset name, if not the dataset's registry key."""
    force: bool = False
    """Replace existing preview files (re-register with ``dataforge-register --replace``)."""
    workers: int = 2
    """Segments built at once; each holds one NVENC session."""


def main(config: Config) -> None:
    """Write each selected segment's preview file; a failed segment prints one line, and the run exits nonzero at the end.

    Raises:
        SystemExit: If any segment failed.
    """
    if config.workers < 1:
        raise ValueError("workers must be at least 1")
    dataset_config: DataforgeDatasetConfig = config.dataset
    dataset: DataforgeDataset = dataset_config.setup()
    entry: DatasetEntry = CatalogClient(config.catalog_url).get_dataset(config.catalog_name or dataset_config.name)
    card: rrb.Blueprint | rrb.table.TableBlueprint = dataset.catalog_blueprints(entry)[1]
    if not isinstance(card, rrb.Blueprint):
        raise TypeError(f"{dataset_config.name} publishes its own table blueprint; a preview needs its card views")
    segments: list[str] = [
        path.name for path in select_recordings([Path(s) for s in sorted(entry.segment_ids())], dataset_config.name, dataset_config.sequences)
    ]
    output: Path = paths.output_root() / preview.PREVIEW_LAYER

    def build(segment: str) -> bool:
        started: float = perf_counter()
        target: Path = output / f"{segment}.rrd"
        if target.exists() and not config.force:
            print(f"preview skip {segment}: {target} exists", flush=True)
            return True
        target.unlink(missing_ok=True)
        try:
            result: preview.PreviewResult = preview.build_preview(entry, segment, target, card, dataset.preview_camera)
        except BeartypeException:
            raise
        except Exception as error:
            print(f"preview FAIL {segment}: {' '.join(str(error).split())} ({perf_counter() - started:.0f} s)", flush=True)
            return False
        print(
            f"preview ok   {segment}: {result.camera.video}, window {result.lo_ns / 1e9:.1f}-{result.hi_ns / 1e9:.1f} s, {result.frames} frames "
            f"{result.size[0]}x{result.size[1]}; file {result.file_bytes / 1e6:.2f} MB, video {result.video_bytes / 1e6:.2f} MB, "
            f"2D {result.image_bytes / 1e6:.2f} MB, 3D {result.scene_bytes / 1e6:.2f} MB ({perf_counter() - started:.0f} s)",
            flush=True,
        )
        return True

    with ThreadPoolExecutor(config.workers) as pool:
        built: list[bool] = list(pool.map(build, segments))
    failed: int = built.count(False)
    print(f"wrote {len(segments) - failed}/{len(segments)} preview files to {output}")
    if failed:
        raise SystemExit(f"preview failed for {failed} of {len(segments)} segments")
