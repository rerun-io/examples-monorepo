"""Select sharp ARKitScenes frames and publish a catalog layer."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rerun as rr
import torch
from arkitscenes_download.layer_batch import LayerBatchSummary, run_layer_batch, segment_ids_from_selection
from arkitscenes_download.paths import (
    APPLICATION_ID,
    FRAME_SELECTION_ULTRAWIDE,
    FRAME_SELECTION_WIDE,
    SHARPNESS_ULTRAWIDE,
    SHARPNESS_WIDE,
    TIMELINE,
    VIDEO_ULTRAWIDE,
    VIDEO_WIDE,
)
from jaxtyping import Float32
from numpy import ndarray
from rerun.catalog import CatalogClient, DatasetEntry
from simplecv.catalog_layers import atomic_recording
from torch import Tensor

from gauss_surf.catalog import DEFAULT_CATALOG_URL, DEFAULT_DATASET_NAME, SegmentReader, connect_catalog, register_layer
from gauss_surf.contracts import FRAME_SELECTION_LAYER
from gauss_surf.frame_selection import SelectionResult, TimedeltaNs, select_ultrawide_frames, select_wide_frames, sharpness_scores


@dataclass(frozen=True, slots=True)
class Config:
    """Configuration for one or many segments' frame-selection layers."""

    video_id: str | None = None
    """Single ARKitScenes segment identifier to score."""
    video_ids_file: Path | None = None
    """Newline-separated segment identifiers for batch mode; mutually exclusive with ``video_id``."""
    catalog_url: str = DEFAULT_CATALOG_URL
    """URL of the gauss-surf development catalog server."""
    dataset_name: str = DEFAULT_DATASET_NAME
    """Catalog dataset to read and update."""
    output_dir: Path = Path("data/frame_selection")
    """Directory for generated per-segment frame-selection RRDs (``<output_dir>/<video_id>.rrd``)."""
    force: bool = False
    """Regenerate and re-register segments whose output RRD already exists."""
    window_size: int = 6
    """Number of consecutive wide frames in each strict non-overlapping window."""
    min_chosen: int = 200
    """Minimum wide winners required to publish the segment layer."""
    score_batch_size: int = 32
    """Number of decoded CUDA frames scored together."""


@dataclass(frozen=True, slots=True)
class CameraMeasurements:
    """Dense measurements decoded from one camera stream."""

    timestamps: TimedeltaNs
    """Packet timestamp per scored frame, as ``timedelta64[ns]``."""
    sharpness: Float32[ndarray, "n_frames"]
    """Normalized sharpness score per frame."""


def _score_camera(
    reader: SegmentReader,
    entity_path: str,
    device: torch.device,
    batch_size: int,
    *,
    cache_dense: bool = False,
) -> CameraMeasurements:
    """Decode and score every video packet from one camera entity in packet order.

    The packet timeline itself drives iteration, so every packet is scored exactly
    once and ``timestamps`` matches ``sharpness`` by construction — unlike the
    previous fixed-rate sampling grid, whose latest-at resampling could duplicate
    or skip packets whenever the stream's packet spacing was irregular.
    """
    if batch_size < 1:
        raise ValueError("score_batch_size must be positive")
    timestamps_n: TimedeltaNs = reader.video(entity_path).streams[0].times
    sharpness_parts: list[Float32[Tensor, "batch"]] = []
    with torch.inference_mode():
        for frames in reader.dense_batches(entity_path, device=device, batch_size=batch_size, cache_dense=cache_dense):
            sharpness_parts.append(sharpness_scores(frames))
    sharpness_n: Float32[ndarray, "n_frames"] = torch.cat(sharpness_parts).cpu().numpy()
    assert len(sharpness_n) == len(timestamps_n), f"{entity_path} scored {len(sharpness_n)} of {len(timestamps_n)} packets"
    return CameraMeasurements(timestamps=timestamps_n, sharpness=sharpness_n)


def _send_camera_columns(
    recording: rr.RecordingStream,
    sharpness_entity: str,
    chosen_entity: str,
    result: SelectionResult,
) -> None:
    """Write one camera's dense scores and sparse selection rows."""
    rr.send_columns(
        sharpness_entity,
        indexes=[rr.TimeColumn(TIMELINE, duration=result.timestamps)],
        columns=rr.Scalars.columns(scalars=result.sharpness),
        recording=recording,
    )
    chosen_sharpness_n: Float32[ndarray, "n_chosen"] = result.sharpness[result.chosen_indices]
    rr.send_columns(
        chosen_entity,
        indexes=[rr.TimeColumn(TIMELINE, duration=result.chosen_timestamps)],
        columns=rr.AnyValues.columns(
            sharpness=chosen_sharpness_n,
            window=result.windows,
            rule=list(result.rules),
        ),
        recording=recording,
    )


def _print_summary(camera_name: str, result: SelectionResult) -> None:
    """Print one camera's scored/chosen counts and sharpness distribution."""
    score_min: float = float(np.min(result.sharpness))
    score_median: float = float(np.median(result.sharpness))
    score_max: float = float(np.max(result.sharpness))
    print(
        f"{camera_name}: scored={len(result.sharpness)} chosen={len(result.chosen_indices)} "
        f"sharpness[min/median/max]={score_min:.2f}/{score_median:.2f}/{score_max:.2f}"
    )


@dataclass(frozen=True, slots=True)
class ChosenTimes:
    """Packet times published to the two sparse selection entities."""

    wide: TimedeltaNs
    """Window winners on the wide packet timeline."""
    ultrawide: TimedeltaNs
    """Chosen ultrawide packet times."""


def select_segment(reader: SegmentReader, config: Config, rrd_path: Path, device: torch.device, *, cache_dense: bool = False) -> ChosenTimes:
    """Write the selection and retain its packet identities for in-process consumers."""
    video_id: str = reader.video_id
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="score-ultrawide") as pool:
        ultrawide: Future[CameraMeasurements] = pool.submit(
            _score_camera, reader, VIDEO_ULTRAWIDE, device, config.score_batch_size, cache_dense=cache_dense
        )
        wide_measurements: CameraMeasurements = _score_camera(reader, VIDEO_WIDE, device, config.score_batch_size, cache_dense=cache_dense)
        ultrawide_measurements: CameraMeasurements = ultrawide.result()
    wide_result: SelectionResult = select_wide_frames(
        wide_measurements.sharpness,
        wide_measurements.timestamps,
        window_size=config.window_size,
        min_chosen=config.min_chosen,
    )
    ultrawide_result: SelectionResult = select_ultrawide_frames(
        ultrawide_measurements.sharpness,
        ultrawide_measurements.timestamps,
    )
    _print_summary("wide", wide_result)
    _print_summary("ultrawide", ultrawide_result)
    if wide_result.rejected:
        raise RuntimeError(f"segment {video_id} rejected: {wide_result.rejection_reason}; no layer written")

    rrd_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_recording(rrd_path, application_id=APPLICATION_ID, recording_id=video_id, send_properties=False) as recording:
        _send_camera_columns(recording, SHARPNESS_WIDE, FRAME_SELECTION_WIDE, wide_result)
        _send_camera_columns(recording, SHARPNESS_ULTRAWIDE, FRAME_SELECTION_ULTRAWIDE, ultrawide_result)
    return ChosenTimes(wide_result.chosen_timestamps, ultrawide_result.chosen_timestamps)


def process_segment(dataset: DatasetEntry, config: Config, video_id: str, rrd_path: Path, device: torch.device) -> str:
    """Score both cameras, write the layer and summarize the selection for the batch queue."""
    times: ChosenTimes = select_segment(SegmentReader(dataset, video_id), config, rrd_path, device)
    return f"{len(times.wide)} wide + {len(times.ultrawide)} ultrawide chosen"


def main(config: Config) -> None:
    """Run frame selection for one segment or a batch queue with skip-if-exists semantics."""
    video_ids: list[str] = segment_ids_from_selection(config.video_id, config.video_ids_file)
    if not torch.cuda.is_available():
        raise SystemExit("frame selection requires a CUDA device for whole-segment NVDEC decoding")
    client: CatalogClient = connect_catalog(config.catalog_url, config.dataset_name)
    dataset: DatasetEntry = client.get_dataset(config.dataset_name)
    device: torch.device = torch.device("cuda")

    summary: LayerBatchSummary = run_layer_batch(
        video_ids,
        lambda video_id: config.output_dir / f"{video_id}.rrd",
        lambda video_id, rrd_path: process_segment(dataset, config, video_id, rrd_path, device),
        lambda _video_id, rrd_path: register_layer(dataset, rrd_path, FRAME_SELECTION_LAYER),
        force=config.force,
        label="frame-selection",
    )
    if summary.failed:
        raise SystemExit(1)
