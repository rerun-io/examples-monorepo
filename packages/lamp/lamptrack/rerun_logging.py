"""Rerun logging helpers shared by the LAMP replay and catalog tools."""

from collections.abc import Collection
from dataclasses import dataclass, field

import rerun as rr

from lamptrack.third_party.lamp.core.types import SMPL_JOINT_NAMES, SMPL_SKELETON_EDGES


def log_smpl_annotation_context() -> None:
    """Log the static SMPL-24 joint names and connections for all people."""
    rr.log(
        "world/people",
        rr.AnnotationContext(
            [
                rr.ClassDescription(
                    info=rr.AnnotationInfo(id=0, label="Person"),
                    keypoint_annotations=[rr.AnnotationInfo(id=joint_id, label=name) for joint_id, name in enumerate(SMPL_JOINT_NAMES)],
                    keypoint_connections=list(SMPL_SKELETON_EDGES),
                )
            ]
        ),
        static=True,
    )


PERSON_CHILDREN: tuple[str, ...] = ("joints", "pelvis_trail", "mesh")
"""Entities under ``world/people/<track_id>`` that the replay and catalog tools log."""


@dataclass(slots=True)
class LivePeopleLogger:
    """Clear people from latest-at views exactly once when their tracks end."""

    _visible_track_ids: set[int] = field(default_factory=set, init=False)

    def update(self, live_track_ids: Collection[int]) -> None:
        """Record the current live set and clear every entity of the tracks that ended.

        Call this after setting the current Rerun time and before logging the
        current people.

        Args:
            live_track_ids: Track IDs with a renderable smoothed state at the
                current frameset.
        """
        live_ids = set(live_track_ids)
        for track_id in sorted(self._visible_track_ids - live_ids):
            for child in PERSON_CHILDREN:
                rr.log(f"world/people/{track_id}/{child}", rr.Clear(recursive=False))
        self._visible_track_ids = live_ids


__all__ = ("PERSON_CHILDREN", "LivePeopleLogger", "log_smpl_annotation_context")
