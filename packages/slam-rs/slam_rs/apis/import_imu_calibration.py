"""Import a Basalt IMU model into existing catalog recordings."""

from dataclasses import dataclass
from pathlib import Path

import rerun as rr
from dataforge import schema
from dataforge.basalt import parse_imu_noise
from dataforge.paths import SENSOR_METADATA_LAYER
from dataforge.writing import select_segments, write_segment_layer
from rerun.catalog import CatalogClient, DatasetEntry
from simplecv.imu_calibration import ImuCalibration, ImuTimeShift

from slam_rs import _core


@dataclass
class Config:
    """Explicit calibration backfill for segments that have no ``sensor_metadata`` layer.

    A converter that knows its sensor writes ``sensor_metadata`` itself (dataforge's MSD, TUM-VI, VSLAM-LAB, RoboCap);
    use this for the rest. The layer it writes holds only this IMU's noise model and shift, and it takes the
    segment's whole ``sensor_metadata`` slot: never run it over a segment whose layer carries more (RoboCap's
    per-camera offsets and shift spread would be lost). Select only recordings made with this sensor model. This does
    not establish calibration accuracy or apply a new timestamp correction to any sample.
    """

    catalog: str
    """Catalog containing the existing recordings."""
    dataset: str
    """Dataset to augment."""
    calibration: Path
    """Original Basalt calibration JSON, parsed by the Rust extension."""
    applied_time_shift_ns: int
    """Relative IMU timestamp shift already applied at ingestion; explicitly zero if none."""
    output_dir: Path
    """Metadata output directory, visible to the catalog server when registering."""
    segments: tuple[str, ...] = ()
    """Target segment IDs; empty selects every segment that has no sensor_metadata layer yet."""
    register: bool = True
    """Disable to prepare files for transfer to the catalog host before registration."""


def main(config: Config) -> None:
    """Write static calibration only; original geometry and sensor streams stay intact."""
    data: bytes = config.calibration.read_bytes()  # one snapshot: validated, parsed and hashed as the same bytes
    _core.Calibration.from_json(data.decode())  # the whole document must load as a slam-rs calibration
    metadata: ImuCalibration = parse_imu_noise(
        data, origin=str(config.calibration), label=f"Basalt calibration {config.calibration.name} (measurement provenance not established)"
    )
    client: CatalogClient = CatalogClient(config.catalog)
    dataset: DatasetEntry = client.get_dataset(config.dataset)

    def log(_segment: str, recording: rr.RecordingStream) -> None:
        recording.log(schema.imu_path(0, 0), metadata, ImuTimeShift(
            applied_ns=config.applied_time_shift_ns,
            source="Existing ingestion correction, explicitly supplied during calibration import",
        ), static=True)

    layers: dict[str, list[str]] = {
        row["rerun_segment_id"]: row["rerun_layer_names"]
        for row in dataset.segment_table().select("rerun_segment_id", "rerun_layer_names").to_arrow_table().to_pylist()
    }
    selected: list[str] = select_segments(dataset, config.segments)
    occupied: list[str] = [segment for segment in selected if SENSOR_METADATA_LAYER in layers.get(segment, [])]
    if occupied and config.segments:
        raise ValueError(f"{', '.join(occupied)} already has a {SENSOR_METADATA_LAYER} layer; this backfill never replaces one")
    for segment in occupied:
        print(f"skip {segment}: it already has a {SENSOR_METADATA_LAYER} layer")
    outputs: list[str] = write_segment_layer(
        dataset, SENSOR_METADATA_LAYER, config.output_dir, [segment for segment in selected if segment not in occupied], log,
        application_id="sensor-metadata", register=config.register, replace=False,
    )
    print(f"{'Registered' if config.register else 'Prepared'} IMU metadata for {len(outputs)} segments of {config.dataset}")
