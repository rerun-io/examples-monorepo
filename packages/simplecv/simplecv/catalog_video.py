"""Fetch encoded camera streams together for persistent segment decoders."""

from dataclasses import dataclass

import numpy as np
import pyarrow as pa
from jaxtyping import Bool, Int64, Shaped, UInt8
from numpy import ndarray

from simplecv.catalog_video_codec import CatalogCodecName, catalog_codec_name


@dataclass(frozen=True, slots=True)
class CatalogVideo:
    """One camera's encoded packets and original catalog timing."""

    times: Shaped[ndarray, " n_frames"]
    """Original catalog index, preserving timestamp, duration or sequence dtype."""
    samples: list[UInt8[ndarray, " n_bytes"]]
    """Packet views into Arrow storage, without per-packet byte copies."""
    keyframes: list[bool]
    """One keyframe flag per packet, including false for sparse null entries."""
    codec: CatalogCodecName
    """Codec carried by the recording."""

    @property
    def t_ns(self) -> Int64[ndarray, " n_frames"]:
        """Integer index values (nanoseconds for temporal indices)."""
        return self.times.view(np.int64)


def catalog_keyframes(column: pa.ChunkedArray) -> list[bool]:
    """Read packet flags, treating both sparse nulls and explicit false as false."""
    flags: pa.ListArray = column.combine_chunks()
    offsets: Int64[ndarray, " n_offsets"] = np.asarray(flags.offsets, dtype=np.int64)
    # A row's flag is the first element of its list; null and empty rows have no elements.
    has_flag: Bool[ndarray, " n_rows"] = offsets[1:] > offsets[:-1]
    result: Bool[ndarray, " n_rows"] = np.zeros(len(flags), dtype=bool)
    if has_flag.any():
        values: Bool[ndarray, " n_values"] = np.asarray(flags.values.to_numpy(zero_copy_only=False), dtype=bool)
        result[has_flag] = values[offsets[:-1][has_flag]]
    return result.tolist()


def packet_views(column: pa.ChunkedArray) -> list[UInt8[ndarray, " n_bytes"]]:
    """One zero-copy view per encoded packet in a ``VideoStream:sample`` column.

    Arrow has no ``list<u8>`` to binary cast, so each chunk's child buffer is sliced
    by its own list offsets. Chunk by chunk, nothing is copied and no offset
    overflows: combining the chunks first copied every packet (27 s of a 9.9 GB
    two-lens read) and, without a cast to ``large_list``, overflowed the 32-bit
    offsets past 2 GiB (a 78-minute RoboCap session). The views keep the column's
    storage alive while they live, and ``av.Packet`` copies from them.
    """
    views: list[UInt8[ndarray, " n_bytes"]] = []
    for chunk in column.chunks:
        blobs: pa.ListArray | pa.LargeListArray = chunk.flatten()
        # ``values`` is the whole child buffer; ``offsets`` index into it, also for a sliced chunk.
        data: UInt8[ndarray, " n_bytes"] = blobs.values.to_numpy(zero_copy_only=True)
        offsets: Int64[ndarray, " n_offsets"] = blobs.offsets.to_numpy(zero_copy_only=True).astype(np.int64)
        views += [data[start:stop] for start, stop in zip(offsets[:-1].tolist(), offsets[1:].tolist(), strict=True)]
    return views


def component_bytes_views(column: pa.ChunkedArray, column_name: str) -> list[UInt8[ndarray, " n_bytes"]]:
    """Return zero-copy byte views into each Arrow chunk for one blob component instance per row.

    Supports both Rerun ``list<list<uint8>>`` (or large-list variants) and ``list<binary>``
    (or large-binary) component columns. Every outer row must contain exactly one non-null
    instance, with zero chunk/inner offsets.

    Args:
        column: Rerun single-instance blob component column.
        column_name: Fully-qualified column name used in validation errors.

    Returns:
        One zero-copy uint8 view into its source chunk's values buffer per row.
    """
    views: list[UInt8[ndarray, " n_bytes"]] = []
    chunk: pa.Array
    for chunk in column.chunks:
        if not isinstance(chunk, (pa.ListArray, pa.LargeListArray)):
            raise ValueError(f"{column_name}: expected list rows, got {chunk.type}")
        if chunk.offset != 0:
            raise ValueError(f"{column_name}: outer chunk offset must be zero, got {chunk.offset}")
        if chunk.null_count != 0:
            raise ValueError(f"{column_name}: outer rows must not be null")
        outer_offsets: Shaped[ndarray, " n_rows_plus_one"] = chunk.offsets.to_numpy(zero_copy_only=False)
        if not bool(np.all(np.diff(outer_offsets) == 1)):
            raise ValueError(f"{column_name}: each row must contain exactly one component instance")

        inner: pa.Array = chunk.values
        if inner.offset != 0:
            raise ValueError(f"{column_name}: inner array offset must be zero, got {inner.offset}")
        if inner.null_count != 0:
            raise ValueError(f"{column_name}: component instances must not be null")

        if isinstance(inner, (pa.ListArray, pa.LargeListArray)):
            data: pa.Array = inner.values
            if not pa.types.is_uint8(data.type):
                raise ValueError(f"{column_name}: expected uint8 component values, got {data.type}")
            if data.null_count != 0:
                raise ValueError(f"{column_name}: component values must not be null")
            data_buffer: pa.Buffer | None = data.buffers()[1]
            if data_buffer is None:
                raise ValueError(f"{column_name}: component values have no Arrow data buffer")
            all_bytes_n: UInt8[ndarray, " all_bytes"] = np.frombuffer(data_buffer, dtype=np.uint8, offset=data.offset, count=len(data))
            inner_offsets: Shaped[ndarray, " n_instances_plus_one"] = inner.offsets.to_numpy(zero_copy_only=False)
            for row in range(len(chunk)):
                instance: int = int(outer_offsets[row])
                start: int = int(inner_offsets[instance]) - data.offset
                end: int = int(inner_offsets[instance + 1]) - data.offset
                views.append(all_bytes_n[start:end])
            continue

        if isinstance(inner, (pa.BinaryArray, pa.LargeBinaryArray)):
            offsets_buffer: pa.Buffer | None = inner.buffers()[1]
            bin_data_buffer: pa.Buffer | None = inner.buffers()[2]
            if offsets_buffer is None or bin_data_buffer is None:
                raise ValueError(f"{column_name}: binary component values have no Arrow data buffer")
            offset_dtype: np.dtype[np.int32] | np.dtype[np.int64] = (
                np.dtype(np.int64) if isinstance(inner, pa.LargeBinaryArray) else np.dtype(np.int32)
            )
            bin_offsets: Shaped[ndarray, " n_instances_plus_one"] = np.frombuffer(offsets_buffer, dtype=offset_dtype, count=len(inner) + 1)
            bin_bytes_n: UInt8[ndarray, " all_bytes"] = np.frombuffer(bin_data_buffer, dtype=np.uint8)
            for row in range(len(chunk)):
                instance = int(outer_offsets[row])
                views.append(bin_bytes_n[int(bin_offsets[instance]) : int(bin_offsets[instance + 1])])
            continue

        raise ValueError(f"{column_name}: expected list or binary component instances, got {inner.type}")
    return views


def catalog_codec(column: pa.ChunkedArray, where: str) -> CatalogCodecName:
    """The codec of a ``VideoStream:codec`` column: logged once as a static, so row zero of the non-null values.

    Raises:
        ValueError: If the stream carries no codec, naming ``where`` it was read.
    """
    codecs: pa.Array = column.combine_chunks().drop_null().flatten()
    if len(codecs) == 0:
        raise ValueError(f"{where}: the video stream carries no codec, so its samples cannot be decoded")
    return catalog_codec_name(int(codecs[0].as_py()))


def catalog_video_from_table(table: pa.Table, entity: str, timeline: str, where: str) -> CatalogVideo:
    """One camera's packets from a table that holds its ``VideoStream`` columns on ``timeline``.

    Raises:
        ValueError: If the camera has no frames with strictly increasing timestamps, or no codec (naming ``where``).
    """
    sample_column: str = f"{entity}:VideoStream:sample"
    # Rows from the other cameras can share timestamps but have null packets.
    # Filter the camera's projected columns before flattening nested buffers; the filter
    # copies every packet (~10x the read on a 17.8 min 1920 px lens), so only when needed.
    camera: pa.Table = table.select([timeline, sample_column, f"{entity}:VideoStream:is_keyframe", f"{entity}:VideoStream:codec"])
    if camera[sample_column].null_count:
        camera = camera.filter(camera[sample_column].is_valid())
    times: Shaped[ndarray, " n_frames"] = camera[timeline].combine_chunks().to_numpy(zero_copy_only=False)
    if not len(times) or not np.all(np.diff(times.view(np.int64)) > 0):
        raise ValueError(f"{where}: expected frames with strictly increasing timestamps")
    codec: CatalogCodecName = catalog_codec(camera[f"{entity}:VideoStream:codec"], where)
    return CatalogVideo(times, packet_views(camera[sample_column]), catalog_keyframes(camera[f"{entity}:VideoStream:is_keyframe"]), codec)
