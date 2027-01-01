"""The people of a clip: posekit's multi-view masks, one id per person over all cameras and frames."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from jaxtyping import Bool, UInt8
from numpy import ndarray
from open4dgs.catalog_clip import FRAME_TIMELINE, MultiViewClip
from posekit.apis import multiview_people
from posekit.multiview_people import layer
from posekit.multiview_people.rig_identity import RigIdentityConfig
from posekit.multiview_people.rig_tracker import RigTrackerConfig
from simplecv.catalog_layers import LocalSegment
from simplecv.segmentation_media import decode_segmentation_png
from torch import Tensor

from studiorecon.contract import CLIP_LAYER, layer_file

MASKS_LAYER: str = layer.LAYER
"""Posekit's ``people_masks`` layer name."""


@dataclass(frozen=True, slots=True)
class ClipPeople:
    """Who is in a clip, and where."""

    ids: tuple[UInt8[Tensor, "frames h w"], ...]
    """Per camera: 0 is background, ``n + 1`` is ``person_n``. Doubtful people are in it too."""
    people: tuple[int, ...]
    """The people to reconstruct; ``read_people`` names the doubtful ones too."""

    def mask(self, camera: int, people: tuple[int, ...] | None = None) -> Bool[Tensor, "frames h w"]:
        """Pixels of the given people, or of anybody at all."""
        if people is None:
            return self.ids[camera] > 0
        return torch.isin(self.ids[camera], torch.tensor([person + 1 for person in people], dtype=torch.uint8))


def write_people_masks(folder: Path, segment: str, people: int | None) -> None:
    """Track everybody in the clip (posekit's ``people_masks`` layer), with the number of people when it is known."""
    multiview_people.main(
        multiview_people.MultiviewPeopleConfig(
            output_dir=folder / MASKS_LAYER,
            rrd=layer_file(folder, CLIP_LAYER, segment),
            tracker=RigTrackerConfig(identity=RigIdentityConfig(people=people)),
        )
    )


def read_people_masks(local: LocalSegment, clip: MultiViewClip) -> ClipPeople:
    """The ``people_masks`` layer of a served clip, on the clip's cameras and frames.

    Raises:
        ValueError: If a frame was not segmented, or the masks have another image size than the clip.
    """
    view = local.dataset.filter_segments(local.segment)
    entities: list[str] = [layer.segmentation_entity(camera) for camera in clip.camera_names]
    columns: list[str] = [f"{entity}:EncodedSegmentationImage:blob" for entity in entities]
    table: pa.Table = view.filter_contents(entities).reader(index=FRAME_TIMELINE).select(FRAME_TIMELINE, *columns).to_arrow_table()
    row_of: dict[int, int] = {frame: row for row, frame in enumerate(table.column(FRAME_TIMELINE).to_pylist())}
    ids: list[UInt8[Tensor, "frames h w"]] = []
    for column, frames in zip(columns, clip.frames, strict=True):
        cells = table.column(column)
        blobs: list[bytes] = []
        for frame in clip.frame_indices.tolist():
            cell: object | None = cells[row_of[frame]].as_py() if frame in row_of else None
            blob: object | None = cell[0] if isinstance(cell, list) and cell else cell
            if not blob:
                raise ValueError(f"{local.segment}: {column} has no mask at frame {frame}")
            blobs.append(bytes(blob))  # pyrefly: ignore[bad-argument-type]
        images: UInt8[ndarray, "frames h w"] = np.stack([decode_segmentation_png(blob) for blob in blobs])
        if images.shape != frames.shape[:3]:
            raise ValueError(f"{local.segment}: {column} has masks of size {images.shape[1:]}, the clip has {tuple(frames.shape[1:3])}")
        ids.append(torch.from_numpy(images))

    return ClipPeople(ids=tuple(ids), people=read_people(local)[0])


def read_people(local: LocalSegment) -> tuple[tuple[int, ...], dict[int, int]]:
    """The people to reconstruct, and the doubtful ones with the number of frames in which posekit saw them."""
    records: pa.Table = local.dataset.filter_segments(local.segment).filter_contents(f"{layer.WORLD_ROOT}/people/**").reader(index=None).to_arrow_table()
    kept: list[int] = []
    left_out: dict[int, int] = {}
    for name in records.column_names:
        if name.endswith(":doubtful"):
            entity: str = name.removesuffix(":doubtful")
            person: int = int(entity.rpartition("_")[2])
            if records.column(name)[0].as_py()[0]:
                left_out[person] = int(records.column(f"{entity}:frames")[0].as_py()[0])
            else:
                kept.append(person)
    return tuple(sorted(kept)), left_out
