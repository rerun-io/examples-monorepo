"""AssemblyHands-X label reader: one SMPL-X fit per labelled Assembly101 sequence, typed at the door.

``frame_ids`` are frame indices of Assembly101's 60 fps EXO videos, every second one (30 Hz labels), and may start odd: the
row number is never a time. The world is Assembly101's, in metres.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from jaxtyping import Float32, Int64
from numpy import ndarray
from serde import field, serde

from dataforge import clocks
from dataforge.records import decode_values

LABEL_REPO: str = "ut-vision/AssemblyHands-X"
LABEL_REVISION: str = "26b67e6621849847392214e48088de98c4d480ba"
LABEL_DIR: str = "annotations/smplx"
"""Folder of ``<sequence>.npz`` in the repo, and under the raw root."""
FRAME_RATE: int = 60
"""Frames per second of the exo videos the label ids index (nominal)."""
FRAME_STEP: int = 2
"""Frames between label rows, without a gap in every release file."""


def frame_indices(ids: ndarray) -> Int64[ndarray, "n"]:
    """The release's zero-padded id strings as integers.

    Raises:
        ValueError: An id is not a string of decimal digits.
    """
    if ids.dtype.kind != "U" or not np.char.isdecimal(ids).all():
        raise ValueError(f"frame_ids must be decimal strings, got dtype {ids.dtype}: {ids[:3].tolist()}")
    return ids.astype(np.int64)


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class SmplxLabels:
    """One sequence's shipped SMPL-X parameters (v1.1 neutral, axis-angle, mean hand not included), one row per label frame."""

    frames: Int64[ndarray, "t"] = field(rename="frame_ids", deserializer=frame_indices)
    """Exo-clock frame index of each row (``frame_index``)."""
    betas: Float32[ndarray, "10"]
    """Shape of the one person."""
    transl: Float32[ndarray, "t 3"]
    """smplx ``transl``, metres in Assembly101's world."""
    global_orient: Float32[ndarray, "t 3"]
    """Root rotation."""
    body_pose: Float32[ndarray, "t 21 3"]
    """The 21 body joints; the legs are mostly regularised, seldom observed."""
    left_hand_pose: Float32[ndarray, "t 15 3"]
    """Left finger joints, relative to SMPL-X's mean hand (``flat_hand_mean=False``)."""
    right_hand_pose: Float32[ndarray, "t 15 3"]
    """Right finger joints, relative to SMPL-X's mean hand."""

    def __post_init__(self) -> None:
        rows: dict[str, ndarray] = {name: getattr(self, name) for name in ("transl", "global_orient", "body_pose", "left_hand_pose", "right_hand_pose")}
        lengths: dict[str, int] = {name: len(values) for name, values in rows.items()}
        if set(lengths.values()) != {len(self.frames)}:
            raise ValueError(f"{len(self.frames)} frame ids for rows {lengths}")
        if len(self.frames) == 0:
            raise ValueError("no label row")
        if not (np.diff(self.frames) == FRAME_STEP).all():
            raise ValueError(f"frame ids must increase by {FRAME_STEP}, got steps {np.unique(np.diff(self.frames))[:6].tolist()}")
        broken: list[str] = [name for name, values in {"betas": self.betas, **rows}.items() if not np.isfinite(values).all()]
        if broken:
            raise ValueError(f"non-finite values in {', '.join(broken)}")

    @property
    def times_ns(self) -> Int64[ndarray, "t"]:
        """``video_time`` of each row: its frame index on the parent's 60 fps clock, in nanoseconds."""
        return clocks.frame_times(self.frames, FRAME_RATE)


def read_labels(path: Path) -> SmplxLabels:
    """Read one release npz.

    Raises:
        ValueError: The file departs from the release's schema (names, dtypes, shapes, ids, finite values); the error names it.
    """
    with np.load(path, allow_pickle=False) as npz:
        arrays: dict[str, ndarray] = {name: npz[name] for name in npz.files}
    # pyserde casts an array to the annotated dtype, so a changed release would pass: check what the file holds.
    wrong: dict[str, str] = {name: str(values.dtype) for name, values in arrays.items() if name != "frame_ids" and values.dtype != np.float32}
    if wrong:
        raise ValueError(f"{path}: expected float32 parameters, got {wrong}")
    return decode_values(SmplxLabels, arrays, source=path)
