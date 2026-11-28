"""``fdanyone-register-catalog``: put a finished 4DAnyone run on a Rerun catalog (no GPU).

The run recording (``fdanyone-run --rr-config.save run.rrd``) is already in the catalog layout (``fdanyone_rerun.catalog``),
its id is the segment id and it carries its properties. This tool drops what only the live view needs (the progress log,
the denoising previews, the training curves), writes the rest as one segment ``.rrd`` with its run record
(``simplecv.run_record``) and registers that file as the segment's ``base`` layer.
"""

from dataclasses import dataclass
from pathlib import Path

import rerun.catalog as rrcat
import rerun.chunk as rrc
from simplecv.catalog_layers import atomic_recording
from simplecv.run_record import RunStart, start_run, write_run_record

from fdanyone_rerun.catalog import DATASET
from fdanyone_rerun.rerun_log import PREVIEWS, PROGRESS, TRAIN_LOSS, TRAIN_PREVIEW

LIVE_ONLY: list[str] = [f"{PROGRESS}/**", f"{PREVIEWS}/**", f"{TRAIN_LOSS}/**", f"{TRAIN_PREVIEW}/**"]
"""Entities only the live view shows."""


@dataclass
class Config:
    """Register one run recording as a catalog segment."""

    rrd: Path
    """The run recording (``fdanyone-run ... --rr-config.save``); its recording id is the segment id."""
    output_dir: Path = Path("/mnt/nas/ssd-8tb/open4dgs/fdanyone/catalog")
    """Where the segment ``.rrd`` goes (the catalog server must read this path)."""
    catalog_url: str | None = "rerun+http://pablo-dl-server:51235"
    """Catalog to register on; None writes the segment file only."""
    dataset: str = DATASET
    """Catalog dataset (created when missing)."""


def main(config: Config) -> Path:
    """Write the segment and register it; returns the segment file.

    Raises:
        ValueError: If the recording holds more than one recording.
    """
    run: RunStart = start_run(config, source=Path(__file__))
    reader: rrc.RrdReader = rrc.RrdReader(config.rrd)
    stores: list[rrc.StoreEntry] = reader.recordings()
    if len(stores) != 1:
        raise ValueError(f"{config.rrd}: expected one recording, found {[store.recording_id for store in stores]}")
    segment: str = stores[0].recording_id
    config.output_dir.mkdir(parents=True, exist_ok=True)
    path: Path = config.output_dir / f"{segment}.rrd"
    # A flow runner checks the base's run record to tell this run's layer from an older one, so the record rides in the same atomic file.
    chunks: rrc.ChunkStore = reader.store().stream().drop(content=LIVE_ONLY).collect(optimize=rrc.OptimizationProfile.OBJECT_STORE)
    with atomic_recording(path, application_id=config.dataset, recording_id=segment, send_properties=False) as recording:
        recording.send_chunks(chunks)
        write_run_record(recording, run.finish("base", segment))
    path.chmod(0o644)
    print(f"{segment} -> {path}")
    if config.catalog_url is not None:
        dataset: rrcat.DatasetEntry = rrcat.CatalogClient(config.catalog_url).create_dataset(config.dataset, exist_ok=True)
        dataset.register([path.resolve().as_uri()], layer_name="base", on_duplicate=rrcat.OnDuplicateSegmentLayer.REPLACE).wait()
        print(f"registered {segment} on {config.catalog_url} / {config.dataset}")
    return path
