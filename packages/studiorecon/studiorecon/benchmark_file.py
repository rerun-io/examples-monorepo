"""The scene files: recordings, input cameras and frames for the pipeline, and the held-out cameras for the scorer only."""

import dataclasses
from dataclasses import dataclass
from pathlib import Path

from serde import SerdeError, coerce, field, serde
from serde.toml import from_toml

from studiorecon.clip import Scene


@serde(type_check=coerce, deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class AuthorsCamera:
    """The held-out camera of the video that StudioRecon's authors publish."""

    name: str
    """The camera, e.g. ``rig_11/cam_00``."""
    field_of_view: tuple[float, float]
    """The centred part of our width and of our height that their picture shows."""

    def __post_init__(self) -> None:
        if not all(0.0 < part <= 1.0 for part in self.field_of_view):
            raise ValueError(f"{self.name}: the field of view {self.field_of_view} is not a part of our picture")


@serde(type_check=coerce, deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class BenchmarkScene(Scene):
    """A scene, and the cameras that only the scorer may read."""

    held_out: tuple[str, ...] = dataclasses.field(kw_only=True)
    """Cameras that get scored; empty when there is nothing to score."""
    authors_camera: AuthorsCamera | None = dataclasses.field(default=None, kw_only=True)
    """Scored by itself, beside the held-out cameras; it may be one of them."""

    def __post_init__(self) -> None:
        Scene.__post_init__(self)  # super() does not work in a dataclass with slots
        hidden: set[str] = {*self.held_out, *([] if self.authors_camera is None else [self.authors_camera.name])}
        if hidden & set(self.cameras):
            raise ValueError(f"{self.name}: {sorted(hidden & set(self.cameras))} are held out and input cameras")


@serde(type_check=coerce, deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Benchmark:
    """A scene file. Scenes of one recording stand together and are averaged: a rig of four cameras holds out each in turn."""

    seed: int
    """Seed of every stage."""
    scenes: tuple[BenchmarkScene, ...] = field(rename="scene")
    """The scenes; in the file, ``rrd`` is relative to the data folder."""


def read_benchmark(path: Path, data: Path) -> Benchmark:
    """Read a scene file whose recordings are in ``data``.

    Raises:
        ValueError: If the file does not fit the schema.
    """
    try:
        benchmark: Benchmark = from_toml(Benchmark, path.read_text())
    except (SerdeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
    return dataclasses.replace(benchmark, scenes=tuple(dataclasses.replace(scene, rrd=data / scene.rrd) for scene in benchmark.scenes))


def read_scene(path: Path, data: Path, name: str) -> tuple[Scene, int]:
    """What the stages may know of one scene of a file, and the seed: the held-out cameras stay behind here.

    Raises:
        ValueError: If the file has no such scene.
    """
    benchmark: Benchmark = read_benchmark(path, data)
    for scene in benchmark.scenes:
        if scene.name == name:
            return Scene(**{item.name: getattr(scene, item.name) for item in dataclasses.fields(Scene)}), benchmark.seed
    raise ValueError(f"{path} has no scene {name!r}; it has {[scene.name for scene in benchmark.scenes]}")
