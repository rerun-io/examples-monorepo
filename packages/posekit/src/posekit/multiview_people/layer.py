"""The ``people_masks`` layer: one id image per camera and frame, on the source recording's own clocks.

The contract for a reader (a person remover above all):

- ``<camera>/pinhole/pred/multiview_people/segmentation``: ``EncodedSegmentationImage``, lossless 8-bit PNG at the size of
  the video frame; 0 = background, ``n + 1`` = ``person_n``. One row for every video frame, on every clock of the video. A
  frame that was not segmented (a run over a part, or a camera that is longer than the others) has an empty blob: that is not "nobody".
- ``AnnotationContext`` with the people's names and colours on ``<camera>/pinhole/pred/multiview_people``.
- ``/world/pred/multiview_people/people/person_NN``: ``Points3D`` (centre of the body, metres), a row per frame, empty
  where fewer than two cameras see the person; static ``PersonRecord`` fields beside it.
- ``/world/pred/multiview_people/unsure``: ``Scalars``, one row per segmented frame: how many people overlap there and may
  have each other's id; 0 = nobody. Places worth a look, not a list of the errors.

:func:`select_people` turns an id image into the mask of chosen people. A binary ``people_mask`` (posekit.mask_layer) is
another contract and another layer.
"""

import colorsys
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rerun as rr
from jaxtyping import Bool, Float32, Int64, UInt8
from numpy import ndarray
from rerun.catalog import DatasetEntry
from simplecv.catalog_layers import register_layer
from simplecv.catalog_rig_layout import catalog_components
from simplecv.segmentation_media import decode_segmentation_png, encode_segmentation_png, log_encoded_segmentation_images

from posekit.rerun_logging import PERSON_COLORS

LAYER: str = "people_masks"
"""Layer name on a catalog."""
METHOD: str = "multiview_people"
"""The method under ``pred/`` (exoego schema section 3: a layer's name never appears in a path)."""
WORLD_ROOT: str = f"/world/pred/{METHOD}"
"""Root of the 3D entities."""
UNSURE: str = f"{WORLD_ROOT}/unsure"
"""Entity that says, per frame, how many people may have each other's id."""
LOG_BATCH: int = 64
"""Id images per column batch."""
MASK_ALPHA: int = 140
"""Opacity of a person's colour over the video."""


@dataclass(frozen=True, slots=True)
class PersonRecord:
    """One person of a clip."""

    person: int
    """Index ``n`` of ``person_n``; the id images hold ``n + 1``."""
    frames: int
    """Frames in which at least one camera has a mask of the person."""
    cameras: tuple[str, ...]
    """Cameras in which the detector found the person, e.g. ``rig_01/cam_00``."""
    confidence: float
    """0 to 1: how often and how surely the detector finds the person where there is a mask, halved for a person whom
    only one camera of a rig ever saw (no second view confirms the id)."""
    doubtful: bool = False
    """The detector supports a person only weakly: a mannequin, a machine or a limb, but also a person far away whom one
    camera sees. A reader decides."""

    @property
    def name(self) -> str:
        """Name in the viewer."""
        return f"person_{self.person:02d}"


def person_colour(person: int) -> tuple[int, int, int]:
    """A fixed colour per person: posekit's palette, then golden-ratio hues."""
    if person < len(PERSON_COLORS):
        red, green, blue = PERSON_COLORS[person][:3]
        return int(red), int(green), int(blue)
    rgb: tuple[float, float, float] = colorsys.hsv_to_rgb((person * 0.618034) % 1.0, 0.65, 1.0)
    return int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255)


def people_context(people: Collection[int], hidden: Collection[int] = ()) -> rr.AnnotationContext:
    """Names and colours of the people; ``hidden`` ones keep their name but are transparent."""
    infos: list[rr.AnnotationInfo] = [rr.AnnotationInfo(id=0, label="background", color=(0, 0, 0, 0))]
    infos += [
        rr.AnnotationInfo(id=person + 1, label=f"person_{person:02d}", color=(*person_colour(person), 0 if person in hidden else MASK_ALPHA))
        for person in sorted(people)
    ]
    return rr.AnnotationContext(infos)


def camera_root(camera: str) -> str:
    """Entity under which a camera (``rig_01/cam_00``) holds this method's output."""
    return f"/world/{camera}/pinhole/pred/{METHOD}"


def segmentation_entity(camera: str) -> str:
    """Entity of a camera's id images."""
    return f"{camera_root(camera)}/segmentation"


def person_entity(person: int) -> str:
    """Entity of a person's 3D track."""
    return f"{WORLD_ROOT}/people/person_{person:02d}"


def relabel(blob: bytes, table: UInt8[ndarray, "256"]) -> bytes:
    """An id PNG with every id replaced by ``table[id]``; the blob itself when nothing in it changes."""
    image: UInt8[ndarray, "h w"] = decode_segmentation_png(blob)
    present: ndarray = np.flatnonzero(np.bincount(image.ravel(), minlength=256))
    return blob if np.array_equal(table[present], present) else encode_segmentation_png(table[image])


def log_people(recording: rr.RecordingStream, cameras: Sequence[str], people: Collection[int], hidden: Collection[int] = ()) -> None:
    """Names and colours, on every camera and in the world."""
    context: rr.AnnotationContext = people_context(people, hidden)
    for entity in [*(camera_root(camera) for camera in cameras), WORLD_ROOT]:
        recording.log(entity, context, static=True)


def log_id_images(recording: rr.RecordingStream, camera: str, blobs: Sequence[bytes], indexes: Sequence[rr.TimeColumn]) -> None:
    """Id PNGs of one camera, one per row of ``indexes``."""
    log_encoded_segmentation_images(recording, segmentation_entity(camera), list(blobs), indexes=list(indexes))


def log_unsegmented(recording: rr.RecordingStream, camera: str, count: int, indexes: Sequence[rr.TimeColumn]) -> None:
    """Mark ``count`` video frames after the end of a run: a viewer or a latest-at reader must not take the last mask for them.

    One mark per frame: the catalog's latest-at fill honours a ``Clear`` only at its own time.
    """
    recording.send_columns(segmentation_entity(camera), indexes=list(indexes), columns=rr.Clear.columns(is_recursive=[False] * count))


def log_positions(recording: rr.RecordingStream, person: int, positions: Float32[ndarray, "n 3"], indexes: Sequence[rr.TimeColumn]) -> None:
    """A person's 3D track; rows with NaN become empty."""
    known: Bool[ndarray, "n"] = np.isfinite(positions).all(axis=1)
    columns = rr.Points3D.columns(positions=positions[known], class_ids=np.full(int(known.sum()), person + 1, dtype=np.uint16), radii=np.full(int(known.sum()), 0.08, dtype=np.float32))
    recording.send_columns(person_entity(person), indexes=list(indexes), columns=columns.partition(known.astype(np.int64)))


def log_unsure(recording: rr.RecordingStream, people: Int64[ndarray, "n"], indexes: Sequence[rr.TimeColumn]) -> None:
    """Per frame, the number of people whose ids may be exchanged."""
    recording.send_columns(UNSURE, indexes=list(indexes), columns=rr.Scalars.columns(scalars=people.astype(np.float64)))


def log_records(recording: rr.RecordingStream, people: Mapping[int, PersonRecord]) -> None:
    """The people's records: static fields on their entities, and the counts as recording properties."""
    for person, record in people.items():
        recording.log(person_entity(person), rr.AnyValues(frames=record.frames, cameras=list(record.cameras), confidence=record.confidence, doubtful=record.doubtful), static=True)
    recording.send_property(LAYER, rr.AnyValues(people=len(people), method=METHOD, encoding="8-bit PNG id image at video size: 0 background, n + 1 = person_n"))


def register(dataset: DatasetEntry, segment: str, path: Path, cameras: Collection[str]) -> None:
    """Register a layer file as the segment's :data:`LAYER`, in place of the one it has.

    Raises:
        ValueError: When the segment has id images of a camera that this file does not cover: they would be lost.
    """
    entities: set[str] = {c.entity_path for c in catalog_components(dataset.filter_segments(segment).schema())}
    held: set[str] = {camera for e in entities if e == segmentation_entity(camera := e.removeprefix("/world/").partition("/pinhole/")[0])}
    lost: list[str] = sorted(held - set(cameras))
    if lost:
        raise ValueError(f"the catalog also has masks of {', '.join(lost)}, and registering replaces the whole layer: run with those cameras too")
    register_layer(dataset, [path], LAYER)


def relabel_all(blobs: Sequence[bytes], tables: Sequence[UInt8[ndarray, "256"]], pool: ThreadPoolExecutor) -> list[bytes]:
    """:func:`relabel` for a whole stream, with a table per image."""
    same: ndarray = np.arange(256)
    return list(pool.map(lambda blob, table: blob if np.array_equal(table, same) else relabel(blob, table), blobs, tables))


def grow_mask(mask: Bool[ndarray, "h w"], radius_px: int) -> Bool[ndarray, "h w"]:
    """All pixels within ``radius_px`` of the mask (OpenCV's ellipse kernel, which
    ``posekit.ops.people_masks.dilate_mask`` uses for the lens masks, is wider in one direction)."""
    offsets: ndarray = np.arange(-radius_px, radius_px + 1)
    disc: UInt8[ndarray, "k k"] = (offsets[:, None] ** 2 + offsets**2 <= radius_px**2).astype(np.uint8)
    return cv2.dilate(mask.astype(np.uint8), disc) > 0


def select_people(
    id_image: UInt8[ndarray, "h w"], people: Collection[int], *, grow_px: int = 0, protect_others: bool = True
) -> Bool[ndarray, "h w"]:
    """The mask of chosen people, for example to remove them.

    Args:
        id_image: One id image of the layer (0 = background, ``n + 1`` = ``person_n``).
        people: Indices ``n`` of the people to take. A person who is not in the image adds nothing.
        grow_px: Radius, in pixels, by which the mask grows: over hair, blur and a soft edge.
        protect_others: Keep the growth off the other people's pixels.

    Returns:
        True on the chosen people.

    Raises:
        ValueError: For an index outside 0..254 or a negative radius.
    """
    if any(not 0 <= person <= 254 for person in people) or grow_px < 0:
        raise ValueError(f"people are indices 0..254 and grow_px is at least 0; got {sorted(people)} and {grow_px}")
    table: Bool[ndarray, "256"] = np.zeros(256, dtype=bool)
    table[[person + 1 for person in people]] = True
    mask: Bool[ndarray, "h w"] = table[id_image]
    if grow_px > 0 and mask.any():
        grown: Bool[ndarray, "h w"] = grow_mask(mask, grow_px)
        mask = grown & (mask | (id_image == 0)) if protect_others else grown
    return mask
