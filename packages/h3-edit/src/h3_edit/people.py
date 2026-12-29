"""Masks of chosen people from a ``people_masks`` layer (posekit's multi-view people).

Per camera and video frame the layer has one id image: 0 is the background, ``n + 1`` is ``person_n``, and a person has the
same number in all cameras and frames.
"""

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun as rr
import torch
from jaxtyping import Bool, UInt8
from numpy import ndarray
from simplecv.segmentation_media import decode_segmentation_png
from torch import Tensor

PREFIX, SUFFIX = "/world/", "/pinhole/pred/multiview_people/segmentation"
BLOB: str = ":EncodedSegmentationImage:blob"


@dataclass(frozen=True, slots=True)
class PeopleMasks:
    """The people of one camera."""

    chosen: Bool[Tensor, "n h w"]
    """Where the chosen people are."""
    others: Bool[Tensor, "n h w"]
    """Where everybody else is; a removal must not touch them."""
    people: list[int]
    """All numbers in these frames."""


def blob_of(cell: pa.Scalar) -> bytes | None:
    """The PNG of one frame. None: nobody looked at this frame, which is not the same as nobody being there."""
    values: list[list[int] | None] = cell.as_py() or [None]
    return bytes(values[0]) if values[0] else None


def read_people(layer: Path, camera: str, people: Collection[int] | None, first: int, count: int) -> PeopleMasks:
    """Read the masks of ``count`` video frames.

    Args:
        layer: The layer's ``.rrd`` file.
        camera: Such as ``rig_01/cam_00``.
        people: The numbers of the chosen people; None takes all.
        first: ``frame_index`` of the first frame.
        count: How many frames.

    Raises:
        ValueError: If the layer has no such camera, person or frame.
    """
    with rr.server.Server(datasets={"layer": [str(layer)]}) as server:
        client = server.client()
        dataset = client.get_dataset("layer")
        cameras: list[str] = sorted({c.entity_path.removeprefix(PREFIX).removesuffix(SUFFIX) for c in dataset.schema().component_columns() if c.entity_path.endswith(SUFFIX)})
        if camera not in cameras:
            raise ValueError(f"The layer has no camera {camera}; it has {', '.join(cameras) or 'none'}.")
        entity: str = f"{PREFIX}{camera}{SUFFIX}"
        table: pa.Table = dataset.filter_contents([entity]).reader(index="frame_index").to_arrow_table()
    rows: dict[int, int] = {int(index): row for row, index in enumerate(table.column("frame_index").to_pylist()) if index is not None}
    cells: pa.ChunkedArray = table.column(entity + BLOB)
    blobs: dict[int, bytes | None] = {index: blob_of(cells[rows[index]]) if index in rows else None for index in range(first, first + count)}
    missing: list[int] = [index for index, blob in blobs.items() if blob is None]
    if missing:
        raise ValueError(f"{len(missing)} frames were not segmented in the layer, the first and last of them: {missing[0]} to {missing[-1]}.")
    ids: UInt8[ndarray, "n h w"] = np.stack([decode_segmentation_png(blob) for blob in blobs.values() if blob is not None])
    present: list[int] = [int(value) - 1 for value in np.flatnonzero(np.bincount(ids.ravel(), minlength=256)) if value]
    wanted: list[int] = present if people is None else sorted(people)
    for person in wanted:
        if person not in present:
            raise ValueError(f"There is no person {person} in these frames; there are {', '.join(map(str, present)) or 'none'}.")
    chosen: Bool[Tensor, "n h w"] = torch.from_numpy(np.isin(ids, [person + 1 for person in wanted]))
    return PeopleMasks(chosen, torch.from_numpy(ids > 0) & ~chosen, present)
