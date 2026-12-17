"""Shared Rerun catalog connection, segment reads, and layer registration."""

import sys
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import torch
from arkitscenes_download.cells import component_instance as _single_instance  # noqa: F401  # re-exported
from arkitscenes_download.paths import CATALOG_NAME, TIMELINE
from arkitscenes_download.timestamps import TimedeltaNs, match_exact_timestamps, table_timestamps  # noqa: F401  # re-exported
from datafusion import DataFrame, col
from einops import rearrange
from jaxtyping import Float32, Int64, UInt8
from numpy import ndarray
from rerun.catalog import CatalogClient, DatasetEntry, DatasetSelection, OnDuplicateSegmentLayer, RegistrationOperation
from simplecv.catalog_video_decode import PrefetchedChunks
from simplecv.catalog_video_reader import CatalogVideoReader, ChunkedVideoDecoder, StreamIndex, open_decoders, read_video_index
from torch import Tensor

# Beartype runs only under pytest (pytest-beartype imports it); its violations must escape broad handlers then.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()

DEFAULT_CATALOG_URL: str = "rerun+http://127.0.0.1:51236"
"""Development catalog server URL for gauss-surf."""
DEFAULT_DATASET_NAME: str = CATALOG_NAME
"""The dataforge ARKitScenes dataset name, used for the development catalog of the staged gauss-surf pipeline."""

def _matrix_from_cell(value: Any, component_name: str) -> Float32[ndarray, "3 3"]:
    """Decode one column-major Rerun 3x3 matrix cell."""
    return np.asarray(_single_instance(value, component_name), dtype=np.float32).reshape(3, 3, order="F")


def _resolution_from_cell(value: Any, component_name: str) -> tuple[int, int]:
    """Decode one Rerun resolution cell as width and height."""
    resolution_2: Float32[ndarray, "2"] = np.asarray(_single_instance(value, component_name), dtype=np.float32)
    return int(round(float(resolution_2[0]))), int(round(float(resolution_2[1])))


def connect_catalog(
    catalog_url: str = DEFAULT_CATALOG_URL,
    dataset_name: str = DEFAULT_DATASET_NAME,
    *,
    create_missing: bool = False,
) -> CatalogClient:
    """Connect to a catalog and optionally create the requested dataset.

    Args:
        catalog_url: Rerun catalog server URL.
        dataset_name: Dataset to resolve on the server.
        create_missing: Create ``dataset_name`` when it does not exist.

    Returns:
        Connected catalog client.
    """
    try:
        client: CatalogClient = CatalogClient(catalog_url)
        dataset_names: list[str] = client.dataset_names()
        if create_missing and dataset_name not in dataset_names:
            client.create_dataset(dataset_name, exist_ok=True)
    except BeartypeException:
        raise
    except Exception as error:
        raise SystemExit(f"catalog not reachable at {catalog_url} — start it with `pixi run gauss-surf-serve`") from error
    if not create_missing and dataset_name not in dataset_names:
        raise SystemExit(f"dataset {dataset_name!r} is absent — seed it with `pixi run gauss-surf-register-segment --video-id <id>`")
    return client


@dataclass(slots=True)
class SegmentReader:
    """Composable reads for one existing catalog segment."""

    dataset: DatasetEntry
    """Catalog dataset entry containing the bound segment."""
    video_id: str
    """Exact catalog segment identifier."""
    _cached_row: dict[str, Any] | None = field(default=None, init=False, repr=False)
    """Lazily cached segment-table row."""
    _videos: dict[str, CatalogVideoReader] = field(default_factory=dict, init=False, repr=False)
    """Bounded compressed packet caches shared by scoring and sparse inference."""
    _frames: dict[str, list[UInt8[Tensor, "h w 3"]]] = field(default_factory=dict, init=False, repr=False)
    """Complete short streams retained on device between selection and inference."""

    @classmethod
    def open(
        cls,
        catalog_url: str,
        dataset_name: str,
        video_id: str,
    ) -> "SegmentReader":
        """Connect to an existing dataset and bind a reader to one segment.

        Args:
            catalog_url: Rerun catalog server URL.
            dataset_name: Existing dataset name.
            video_id: Exact segment identifier.

        Returns:
            A reader whose individual methods load only the requested data.
        """
        client: CatalogClient = connect_catalog(catalog_url, dataset_name)
        dataset: DatasetEntry = client.get_dataset(dataset_name)
        return cls(dataset, video_id)

    @classmethod
    def bind(cls, dataset: DatasetEntry, segment_row: dict[str, Any]) -> "SegmentReader":
        """Bind a reader to a segment whose table row the caller already holds.

        Batch stages read the whole segment table once and then process many
        segments, so each reader reuses that row instead of rescanning the
        table (about three seconds per scan on the 5,015-segment dataset).

        Args:
            dataset: Catalog dataset entry containing the segment.
            segment_row: Segment-table row carrying ``rerun_segment_id``.

        Returns:
            A reader whose segment-table row is already resolved.
        """
        reader: SegmentReader = cls(dataset, str(segment_row["rerun_segment_id"]))
        reader._cached_row = segment_row
        return reader

    def row(self) -> dict[str, Any]:
        """Return the unique segment-table row, loading and caching it on first use."""
        if self._cached_row is not None:
            return self._cached_row
        segment_table: DataFrame = self.dataset.segment_table()
        batches: list[pa.RecordBatch] = segment_table.filter(col("rerun_segment_id") == self.video_id).collect()
        matching_rows: list[dict[str, Any]] = [row for batch in batches for row in batch.to_pylist()]
        if not matching_rows:
            ids: pa.Table = segment_table.select("rerun_segment_id").to_arrow_table()
            available_ids: list[str] = [str(value) for value in ids.column("rerun_segment_id").to_pylist()]
            raise SystemExit(f"video id {self.video_id!r} is absent; available ids: {', '.join(available_ids)}")
        if len(matching_rows) != 1:
            raise SystemExit(f"catalog dataset has {len(matching_rows)} rows for segment {self.video_id!r}")
        self._cached_row = matching_rows[0]
        return self._cached_row

    def require_layers(self, required_layers: tuple[str, ...]) -> None:
        """Exit cleanly when the segment lacks any requested upstream layer.

        Args:
            required_layers: Layer names the caller needs before it can run.
        """
        layer_names: set[str] = {str(name) for name in self.row()["rerun_layer_names"]}
        missing_layers: list[str] = sorted(set(required_layers) - layer_names)
        if missing_layers:
            raise SystemExit(f"segment {self.video_id} is missing required layers: {missing_layers}")

    def require_zero_orientation(self, stage_context: str) -> None:
        """Require the baked zero-quarter-turn camera orientation.

        Args:
            stage_context: Human-readable stage constraint used in errors.
        """
        property_name: str = "property:capture:orientation_quarter_turns_ccw"
        property_value: Any = self.row().get(property_name)
        if isinstance(property_value, (list, np.ndarray)):
            if len(property_value) == 0:
                raise SystemExit(f"segment {self.video_id} has an empty catalog property {property_name!r}")
            property_value = property_value[0]
        if property_value is None:
            raise SystemExit(f"segment {self.video_id} is missing required catalog property {property_name!r}")
        quarter_turns: int = int(property_value)
        if quarter_turns != 0:
            raise SystemExit(
                f"segment {self.video_id} has {property_name}={quarter_turns}; {stage_context} supports only zero quarter-turns"
            )

    def segment_view(self) -> DatasetSelection:
        """Return the catalog query view filtered to this segment."""
        self.row()
        return self.dataset.filter_segments(self.video_id)

    def chosen_table(self, chosen_column: str, columns: tuple[str, ...], *, timestamps: TimedeltaNs | None = None) -> pa.Table:
        """Read chosen timestamps and requested latest-at columns in time order.

        Args:
            chosen_column: Sparse component whose non-null rows define selection.
            columns: Components to join at each chosen timestamp.
            timestamps: Fresh selection from this process, before catalog registration.

        Returns:
            Non-empty Arrow table containing ``time`` and ``columns``.
        """
        segment_view: DatasetSelection = self.segment_view()
        available_columns: set[str] = set(segment_view.arrow_schema().names)
        required: tuple[str, ...] = (chosen_column, *columns) if timestamps is None else columns
        missing_columns: list[str] = [name for name in required if name not in available_columns]
        if missing_columns:
            raise SystemExit(f"segment {self.video_id} is missing required chosen-frame columns: {missing_columns}")
        entities: list[str] = sorted({name.partition(":")[0] for name in required})
        selection: DatasetSelection = segment_view.filter_contents(entities)
        query: DataFrame
        if timestamps is None:
            query = selection.reader(index=TIMELINE, fill_latest_at=True).filter(col(f'"{chosen_column}"').is_not_null())
        else:
            query = selection.reader(
                index=TIMELINE, fill_latest_at=True, using_index_values={self.video_id: pa.array(timestamps.view(np.int64))}
            )
        table: pa.Table = query.select(TIMELINE, *columns).sort(TIMELINE).to_arrow_table()
        if timestamps is not None and not np.array_equal(table_timestamps(table), timestamps):
            raise RuntimeError(f"segment {self.video_id} calibration rows do not match the chosen packet timestamps")
        if table.num_rows == 0:
            raise SystemExit(f"segment {self.video_id} selection {chosen_column!r} contains no rows")
        return table

    def pose_table(self, translation_column: str, quaternion_column: str) -> pa.Table:
        """Read a non-empty pose track in timestamp order.

        Args:
            translation_column: Transform translation component.
            quaternion_column: Transform quaternion component.

        Returns:
            Arrow table containing exact pose timestamps and both components.
        """
        segment_view: DatasetSelection = self.segment_view()
        available_columns: set[str] = set(segment_view.arrow_schema().names)
        missing_columns: list[str] = [name for name in (translation_column, quaternion_column) if name not in available_columns]
        if missing_columns:
            raise SystemExit(f"segment {self.video_id} is missing required pose columns: {missing_columns}")
        table: pa.Table = (
            segment_view.reader(index=TIMELINE, fill_latest_at=False)
            .filter(col(f'"{translation_column}"').is_not_null() & col(f'"{quaternion_column}"').is_not_null())
            .select(TIMELINE, translation_column, quaternion_column)
            .sort(TIMELINE)
            .to_arrow_table()
        )
        if table.num_rows == 0:
            raise SystemExit(f"segment {self.video_id} has no pose track")
        return table

    def video(self, entity_path: str) -> CatalogVideoReader:
        """Index a camera once and reuse its packet cache across passes."""
        if entity_path not in self._videos:
            streams: tuple[StreamIndex, ...] = read_video_index(self.dataset, self.video_id, [entity_path], TIMELINE)
            self._videos[entity_path] = CatalogVideoReader(
                self.dataset, self.video_id, streams, TIMELINE, timeline_type=pa.from_numpy_dtype(streams[0].times.dtype)
            )
        return self._videos[entity_path]

    def dense_batches(
        self, entity_path: str, *, device: torch.device, batch_size: int, cache_dense: bool
    ) -> Iterator[UInt8[Tensor, "b h w 3"]]:
        """Yield every packet in decoder layout and optionally retain short streams on device."""
        dense: list[UInt8[Tensor, "h w 3"]] = []
        with closing(ChunkedVideoDecoder(self.video(entity_path), 0, device)) as decoder:
            for start in range(0, len(decoder), batch_size):
                batch: UInt8[Tensor, "b 3 h w"] = decoder.get_frames_at(range(start, min(start + batch_size, len(decoder))))
                # Making this view contiguous changes the reduction order for grayscale and variance.
                frames: UInt8[Tensor, "b h w 3"] = rearrange(batch, "b c h w -> b h w c")
                if cache_dense and frames[0].nbytes * len(decoder) <= 1 << 30:
                    dense.extend(frames.unbind())
                yield frames
            if len(dense) == len(decoder):
                self._frames[entity_path] = dense

    def decode_batches(
        self, entity_path: str, timestamps: TimedeltaNs, *, device: torch.device, batch_size: int
    ) -> Iterator[UInt8[Tensor, "b h w 3"]]:
        """Prefetch exact uint8 RGB batches while the consumer processes the preceding batch."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if len(timestamps) == 0:
            return
        video: CatalogVideoReader = self.video(entity_path)
        indices: Int64[ndarray, "n"] = match_exact_timestamps(video.streams[0].times, timestamps)
        if len(np.unique(indices)) != len(indices):
            raise RuntimeError(f"requested {entity_path} timestamps do not map one-to-one onto video packets")
        chunks: list[list[int]] = [indices[start : start + batch_size].tolist() for start in range(0, len(indices), batch_size)]
        cached: list[UInt8[Tensor, "h w 3"]] | None = self._frames.get(entity_path)
        if cached is not None:
            for chunk in chunks:
                yield torch.stack([cached[index] for index in chunk]).to(device=device)
            return

        for (frames,) in PrefetchedChunks(video, chunks, str(device)):
            yield frames

    def decode_frames(
        self,
        entity_path: str,
        timestamps_n: TimedeltaNs,
        *,
        device: torch.device,
    ) -> Iterator[UInt8[Tensor, "3 h w"]]:
        """Decode video frames at exact requested timestamps.

        Args:
            entity_path: VideoStream entity to decode.
            timestamps_n: Requested ``timedelta64[ns]`` timestamps shaped ``n``.
            device: Torch device that receives decoded frames.

        Yields:
            uint8 RGB frames shaped ``3 h w`` in requested timestamp order.
        """
        if len(timestamps_n) == 0:
            return
        decoder: ChunkedVideoDecoder = open_decoders(self.dataset, self.video_id, [entity_path], TIMELINE, device)[0]
        matched_indices_n: Int64[ndarray, "n"] = match_exact_timestamps(decoder.index.times, timestamps_n)
        if len(np.unique(matched_indices_n)) != len(matched_indices_n):
            raise RuntimeError(f"requested {entity_path} timestamps do not map one-to-one onto video packets")
        for index in matched_indices_n.tolist():
            yield decoder.get_frame_at(index)


def register_layer(dataset: DatasetEntry, rrd_path: Path, layer_name: str) -> None:
    """Register one layer RRD with clean replacement semantics.

    Args:
        dataset: Target catalog dataset.
        rrd_path: Complete local layer recording.
        layer_name: Catalog layer name assigned to the recording.
    """
    if not rrd_path.is_file():
        raise FileNotFoundError(rrd_path)
    registration: RegistrationOperation = dataset.register(
        [rrd_path.resolve().as_uri()],
        layer_name=layer_name,
        on_duplicate=OnDuplicateSegmentLayer.REPLACE,
    )
    registration.wait()
