"""``fdanyone-run``: generate novel views of the person in a video, stream the run into Rerun and onto a catalog.

Every stage of the run writes its own layer of one catalog segment (``fdanyone_rerun.layers``) and registers it when
it ends; the viewer shows each stage as it happens. The segment URL is printed at the end.
"""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

from open4dgs.trigs_adapter import TrainConfig
from simplecv.rerun_log_utils import RerunTyroConfig
from simplecv.run_record import RunStart, start_run

from fdanyone_rerun.catalog import LIVE_DATASET
from fdanyone_rerun.core import RunConfig, ViewLayout
from fdanyone_rerun.layers import LayerTarget, RunLayers
from fdanyone_rerun.layouts import CAMERA_LAYOUTS
from fdanyone_rerun.outputs import RunMetadata
from fdanyone_rerun.person4d import PersonConfig
from fdanyone_rerun.stream import RunStreamer


@dataclass
class Config:
    """Run 4DAnyone-Turbo on one video: each stage streams into the viewer and lands on the catalog as a layer."""

    rr_config: RerunTyroConfig
    """The viewer (spawn or ``--rr-config.connect``); ``--rr-config.headless`` runs without one. The layer files are the
    saved run, so ``--rr-config.save`` does not apply. No default: building one calls rr.init and spawns or connects a
    viewer, so tyro must build it once, from the flags."""
    catalog_url: str
    """The catalog every layer registers on as its stage ends (``rerun+http://<host>:<port>``); its server must read
    ``layers_dir``."""
    dataset: str = LIVE_DATASET
    """Catalog dataset of the run's segment (created when missing)."""
    layers_dir: Path = Path("data/layers")
    """The layer files go to ``<layers_dir>/<segment>/<layer>.rrd`` and the dataset's layouts to ``<layers_dir>/_blueprints``."""
    run: RunConfig = field(default_factory=RunConfig)
    """What to generate."""
    previews: bool = True
    """Decode each denoising step's x_0 estimate with TAEW2.2 and log it (``previews/<NN>``)."""
    train: bool = True
    """Then train the 4D person on the views and log it as Animated SOG (``/world/person/splats``); ``--no-train`` stops
    after the views."""
    person: PersonConfig = field(default_factory=PersonConfig)
    """The person's training (unused with ``--no-train``). A camera layout with its own steps (48 views: 20,000, over a
    schedule of that length, as in the app) uses them unless the steps or the schedule here differ from the defaults."""


def layout_training(person: PersonConfig, layout: ViewLayout) -> PersonConfig:
    """``person`` with the steps of the named layout that has these cameras; as it is when that layout has none, when no
    named layout has these cameras, or when the steps or the schedule are not the defaults."""
    default: TrainConfig = PersonConfig().train
    steps: int | None = next((choice.steps for choice in CAMERA_LAYOUTS.values() if choice.layout == layout), None)
    if steps is None or (person.train.steps, person.train.schedule_steps) != (default.steps, default.schedule_steps):
        return person
    return person.with_steps(steps)


def main(config: Config) -> RunMetadata:
    """Run, stream and register every stage; print the segment's URL.

    Raises:
        ValueError: With ``--rr-config.save`` (the layer files are the saved run).
        RuntimeError: When the 4D person's training failed; the views are registered.
    """
    if config.rr_config.save is not None:
        raise ValueError("fdanyone-run writes one file per stage under --layers-dir; --rr-config.save does not apply")
    config = dataclasses.replace(config, person=layout_training(config.person, config.run.layout))
    run: RunStart = start_run(config, source=Path(__file__))
    config.rr_config.rec_stream.disconnect()  # the config's own recording stays empty: the run logs through its layers
    target = LayerTarget(output_dir=config.layers_dir, dataset=config.dataset, catalog_url=config.catalog_url)
    layers = RunLayers(config.run.segment, target, lambda _stream: config.rr_config.viewer_sinks(), run)  # a new sink per stream
    print(f"[fdanyone-rerun] segment {config.run.segment} -> {layers.directory}")
    streamer: RunStreamer = RunStreamer(config.run, layers, config.previews, config.person if config.train else None)
    metadata: RunMetadata = streamer.run()
    print(f"[fdanyone-rerun] {layers.segment_url()}")
    if streamer.person_error is not None:
        raise RuntimeError(f"the 4D person's training failed (the views are on the catalog): {streamer.person_error}")
    return metadata
