"""FORM-HOI ``masks`` layer: each view's human and object masks as palette PNGs over its colour video.

The release ships the masks as HDF5 (``frames``, (n, 1152, 1536) uint8 in {0, 255}, gzip). ``Hdf5Reader`` streams each
file (one chunk per frame); a ``DeriveLens`` turns every frame into an ``EncodedImage`` PNG, and the reader's
``row_index`` (the frame index: the masks have one row per frame) becomes ``frame_index`` and ``video_time``.

The encoding is MAMMA's two-colour palette PNG (``mamma_layers.palette_png``), but at the source's full 1536x1152: a
dataset mask is data, so it keeps every source pixel (index 1 = 255, index 0 = 0, transparent). On the two probe
episodes a full-size PNG is 0.6-3.1 KB per mask frame, and the viewer decodes only the frame it shows. A raw
``SegmentationImage`` straight from the lens was measured first: 11.7 KB per mask frame on disk (LZ4), but 1.77 MB per
frame once loaded, so eight masks of a 1,071-frame segment hold 15 GB in a viewer. The lens alone cannot fix that,
because a lens only reshapes arrow data: the PNG encode runs as its selector's Python callback.
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.chunk as rrc
from jaxtyping import Bool, Int64, UInt8
from numpy import ndarray
from rerun.chunk import DeriveLens, LazyChunkStream, Selector
from rerun.experimental import Hdf5Reader

from dataforge import paths, schema
from dataforge.clocks import frame_times
from dataforge.datasets.form_hoi_source import FRAME_RATE, FormHoiCamera, FormHoiEpisode
from dataforge.datasets.mamma_layers import MASK_OPACITY, palette_png
from dataforge.logging_toolkit import FRAME_INDEX_FIELD, VIDEO_TIME_FIELD

MASKS_LAYER: str = paths.MASKS_LAYER
"""Human and object masks of the four views."""
KINDS: dict[str, tuple[int, int, int]] = {"human": (60, 140, 255), "object": (255, 170, 40)}
"""Mask kind -> colour; human in blue, object in orange."""
DRAW_ORDER: dict[str, float] = {"human": 10.0, "object": 11.0}
"""The object draws over the human, whose hands often cover it."""
ROW_INDEX: str = "row_index"
"""The timeline ``Hdf5Reader`` makes from a dataset's leading axis."""
MASK_ENCODING: str = (
    "palette PNG at the source's full 1536x1152, lossless: index 1 = inside (source 255), index 0 = background (source 0, drawn transparent)"
)
"""The layer's ``encoding`` property."""


def mask_path(camera: FormHoiCamera, kind: str) -> str:
    """``/world/rig_NN/cam_00/pinhole/segmentation/<kind>``."""
    return f"{schema.segmentation_path(camera.rig, 0)}/{kind}"


def png_column(frames: pa.Array, *, size: tuple[int, int], colour: tuple[int, int, int]) -> pa.Array:
    """The selector's input, one flat uint8 blob per frame (``list<uint8>``, frame-major), as one PNG blob per frame."""
    width, height = size
    blobs: list[bytes] = []
    for position in range(len(frames)):  # one frame per row: Hdf5Reader emits one chunk per frame
        gray: ndarray = frames[position].values.to_numpy(zero_copy_only=False).reshape(height, width)
        blobs.append(palette_png(gray, size, colour))
    return pa.array([np.frombuffer(blob, dtype=np.uint8) for blob in blobs], type=pa.list_(pa.uint8()))


def retime(chunk: rrc.Chunk) -> list[rrc.Chunk]:
    """``row_index`` -> ``frame_index`` (the same numbers) plus ``video_time`` = frame / 30 s, same rows and row ids."""
    batch: pa.RecordBatch = chunk.to_record_batch()
    index: int = batch.schema.get_field_index(ROW_INDEX)
    if index < 0:
        return [chunk]
    frames: Int64[ndarray, "n"] = np.asarray(batch.column(index), dtype=np.int64)
    batch = batch.set_column(index, FRAME_INDEX_FIELD, pa.array(frames, type=pa.int64()))
    batch = batch.add_column(index, VIDEO_TIME_FIELD, pa.array(frame_times(frames, FRAME_RATE), type=pa.duration("ns")))
    return rrc.Chunk.from_record_batch(batch)


def mask_chunks(path: Path, entity: str) -> LazyChunkStream:
    """A release mask file through Rerun's ``Hdf5Reader``: one chunk per frame at ``entity``, its ``frames`` column a
    list<list<uint8>> (h x w, values 0 or 255); the file's ``__hdf5_properties`` dropped."""
    return Hdf5Reader(path).stream(entity_path_prefix=entity).drop(content=f"{entity}/__hdf5_properties/**")  # a leading /** does not match it


def mask_frames(path: Path, size_wh: tuple[int, int]) -> Iterator[Bool[ndarray, "h w"]]:
    """Every frame of a release mask file, in order, as a boolean mask (for measurements; the layer keeps the PNGs)."""
    for chunk in mask_chunks(path, "/mask"):
        frames: pa.ListArray = chunk.to_record_batch().column("frames")
        pixels: UInt8[ndarray, "k"] = frames.values.values.to_numpy(zero_copy_only=False)
        yield from (pixels.reshape(len(frames), size_wh[1], size_wh[0]) > 0)


def mask_stream(episode: FormHoiEpisode, camera: FormHoiCamera, kind: str) -> LazyChunkStream:
    """One mask file as PNG ``EncodedImage`` blobs at its entity on ``video_time`` and ``frame_index``."""
    path = episode.human_mask_path(camera.view) if kind == "human" else episode.object_mask_path(camera.view)
    size: tuple[int, int] = (camera.width, camera.height)
    stream: LazyChunkStream = mask_chunks(path, mask_path(camera, kind))
    lens = DeriveLens("frames").to_component(
        rr.EncodedImage.descriptor_blob(),
        Selector(".").pipe(lambda frames: png_column(frames, size=size, colour=KINDS[kind])),
        cast_to="auto",  # the viewer reads Blob only as its canonical list<uint8 not null>
    )
    return stream.lenses(lens, output_mode="drop_unmatched").flat_map(retime)


def log_mask_statics(recording: rr.RecordingStream, camera: FormHoiCamera, kind: str) -> None:
    """Media type, opacity and draw order of a mask entity."""
    path: str = mask_path(camera, kind)
    rr.log(
        path,
        rr.EncodedImage.from_fields(media_type="image/png", opacity=MASK_OPACITY, draw_order=DRAW_ORDER[kind]),
        static=True,
        recording=recording,
    )


def write_masks_layer(recording: rr.RecordingStream, episode: FormHoiEpisode) -> int:
    """The ``masks`` layer: the human and the object mask of every view.

    Returns:
        Mask frames written over all views and kinds.

    Raises:
        ValueError: A mask file holds another frame count than the episode.
    """
    for camera in episode.cameras:
        for kind in KINDS:
            log_mask_statics(recording, camera, kind)
    store = LazyChunkStream.merge(*(mask_stream(episode, camera, kind) for camera in episode.cameras for kind in KINDS)).collect()
    counts: dict[str, int] = {}
    for chunk in store.stream().to_chunks():
        counts[chunk.entity_path] = counts.get(chunk.entity_path, 0) + chunk.num_rows
    wrong: dict[str, int] = {path: count for path, count in counts.items() if count != episode.count}
    if wrong or len(counts) != len(episode.cameras) * len(KINDS):
        raise ValueError(
            f"{episode.sequence_id}: mask frames per entity {counts}, expected {episode.count} for each of {len(episode.cameras) * len(KINDS)}"
        )
    rr.send_chunks(store, recording=recording)
    recording.send_property(
        MASKS_LAYER,
        rr.AnyValues(
            encoding=pa.array([MASK_ENCODING], type=pa.string()),
            kinds=pa.array([list(KINDS)], type=pa.list_(pa.string())),
            num_frames=pa.array([sum(counts.values())], type=pa.int64()),
        ),
    )
    return sum(counts.values())
