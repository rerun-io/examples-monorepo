"""AssemblyHands-X layer writers: the shipped SMPL-X parameters and keypoints, the display mesh, and the exo projections."""

from pathlib import Path

import rerun as rr

from dataforge.datasets.assemblyhands_x_body import PosedBody
from dataforge.datasets.assemblyhands_x_source import SmplxLabels

PERSON: int = 0
"""The one labelled person: ``person_00``."""
SOMA_LAYER: str = "soma"
"""Our SOMA-X conversion, written by the GPU step (``dataforge-assemblyhands-x-soma``)."""
SOMA_PRED: str = "soma_x"
"""``pred`` name of the conversion: it changes the numbers, so it is no label (``schema.person_body_path``)."""
SOMA_LOD: str = "xlo"
"""Mesh level of the ``soma`` layer; the fit runs at ``low``."""


def write_body_pose(recording: rr.RecordingStream, labels: SmplxLabels, posed: PosedBody) -> None:
    """The parameters as shipped and the COCO-133 keypoints of the posed model, at every label row."""
    raise NotImplementedError


def write_body_mesh(recording: rr.RecordingStream, labels: SmplxLabels, posed: PosedBody) -> None:
    """The posed SMPL-X mesh at ``posed.mesh_rows``."""
    raise NotImplementedError


def write_projections(recording: rr.RecordingStream, labels: SmplxLabels, posed: PosedBody, base: Path) -> None:
    """The keypoints through each exo camera's full lens model, read from the parent's ``base`` file."""
    raise NotImplementedError
