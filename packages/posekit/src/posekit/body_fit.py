"""What a caller and a body fitter hand to each other when they live in different environments: a folder with the pictures, the masks,
``request.json`` and, when the fitter is done, ``fits.json``.

Pictures are ``frames/<camera>/<frame index>.png`` and masks ``masks/<camera>/<frame index>.png`` (0 is nobody, ``n + 1`` is person ``n``)."""

from dataclasses import dataclass
from pathlib import Path

from jaxtyping import Float32, Float64, Int64
from numpy import ndarray
from serde import serde
from serde.json import from_json, to_json


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class FitCamera:
    """One calibrated camera that stands still."""

    name: str
    """Its folder under ``frames`` and ``masks``."""
    K: Float64[ndarray, "3 3"]
    """Pinhole lens, pixels; the first pixel's centre is at 0."""
    world_T_cam: Float64[ndarray, "4 4"]
    size_wh: tuple[int, int]


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class BodyRequest:
    """Whose bodies are wanted, and from which pictures."""

    cameras: tuple[FitCamera, ...]
    frame_indices: Int64[ndarray, " frames"]
    """The names of the pictures, in the order of time."""
    people: tuple[int, ...]


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class FittedPerson:
    """One person's body in the frames in which it was found; metres, world axes."""

    person: int
    frames: Int64[ndarray, " found"]
    """Rows of ``BodyRequest.frame_indices``, rising."""
    rest_vertices: Float32[ndarray, "v 3"]
    """The skin of this person's own shape in the zero pose."""
    rest_joints: Float32[ndarray, "bones 3"]
    poses: Float32[ndarray, "found bones 3"]
    """Turn of every bone against its parent, axis times angle; a zero hand is a flat hand."""
    places: Float32[ndarray, "found 3"]
    """Added to the posed skin."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class BodyFits:
    """The fitter's answer. People whom it could not fit are missing."""

    request: BodyRequest
    """What was asked, so that an old answer is known as such."""
    faces: Int64[ndarray, "f 3"]
    weights: Float32[ndarray, "v bones"]
    """How much every bone moves a vertex."""
    parents: Int64[ndarray, " bones"]
    """-1 for the root; a parent comes before its children."""
    people: tuple[FittedPerson, ...]


def write_request(folder: Path, request: BodyRequest) -> None:
    (folder / "request.json").write_text(to_json(request))


def read_request(folder: Path) -> BodyRequest:
    return from_json(BodyRequest, (folder / "request.json").read_text())


def write_fits(folder: Path, fits: BodyFits) -> None:
    """Written beside its place first: a fitter that is stopped leaves no half answer."""
    part: Path = folder / "fits.json.part"
    part.write_text(to_json(fits))
    part.replace(folder / "fits.json")


def read_fits(folder: Path) -> BodyFits:
    return from_json(BodyFits, (folder / "fits.json").read_text())
