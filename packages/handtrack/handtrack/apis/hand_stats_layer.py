"""Write and register the ``hand_stats`` layer: per segment the subject's hand size phi, as the recording property ``hand_stats``.

phi (``keynet_rerun._coco_phi``) is the median ratio of the subject's rigid wrist-to-MCP lengths to the generic hand over every
trusted frame of the segment. KeyNet's crops scale with it. Training reads only the frames it trains on (dataloader ``Field``s), so
it cannot compute this median itself: the layer holds it once, and the segment table returns it (``label_fields.PHI_COLUMN``).
"""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import rerun as rr
from dataforge import writing
from rerun.catalog import CatalogClient, DatasetEntry

from handtrack.data.catalog import CATALOG_URL, _generic_model
from handtrack.data.keynet_rerun import coco3d_truth, palm_coefficients
from handtrack.data.rerun_source import DATASET_SPECS

LAYER: str = "hand_stats"


@dataclass(frozen=True, slots=True)
class Config:
    """Compute phi for every segment of a 2D-keypoint dataset (GSI, Gen-HumanEgo, HO-Cap) and register the layer."""

    dataset: str
    """Catalog dataset name (a ``rerun_source.DATASET_SPECS`` entry with 2D-keypoint labels: ``coco133``, ``coco133_mesh``, ``coco133_mano``)."""
    output_dir: Path
    """Directory of the ``<segment>.rrd`` layer files (never a file the catalog already registered: they are replaced atomically)."""
    catalog_url: str = CATALOG_URL
    segments: tuple[str, ...] = ()
    """Only these segments (default: every segment of the dataset)."""
    register: bool = True


def main(config: Config) -> None:
    if DATASET_SPECS[config.dataset][2] == "hand_model":
        raise ValueError(f"{config.dataset}: phi of hand-model datasets comes from their hand profile; no layer needed")
    entry: DatasetEntry = CatalogClient(config.catalog_url).get_dataset(config.dataset)
    segments: list[str] = writing.select_segments(entry, config.segments)
    rest = _generic_model().landmark_rest_positions.float()
    coefficients = palm_coefficients(rest)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    started: float = perf_counter()

    def log(segment: str, recording: rr.RecordingStream) -> None:
        truth = coco3d_truth(entry, config.dataset, segment, coefficients, rest)
        recording.send_property(LAYER, rr.AnyValues(phi=truth.phi))

    writing.write_segment_layer(entry, LAYER, config.output_dir, segments, log, application_id="handtrack", register=config.register)
    print(f"{config.dataset}: {LAYER} for {len(segments)} segments in {perf_counter() - started:.0f} s{' (registered)' if config.register else ''}")
