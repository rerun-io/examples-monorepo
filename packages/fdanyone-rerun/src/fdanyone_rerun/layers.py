"""One catalog layer per stage of a run, written and registered while the run goes.

Each stage logs into its own ``RecordingStream`` whose recording id is the run's segment id: the stream writes the
stage's layer file and feeds the live viewer, which merges every stream of the segment into one recording. When a
stage is done its layer gets its run record (``simplecv.run_record``) and, with a catalog, is registered at once, so the
segment grows on the catalog stage by stage and a failed run keeps the stages it finished. Blueprints go to the viewer
through a stream of their own (:attr:`RunLayers.control`), so no layer file carries one; the dataset gets them by name
(:func:`register_blueprints`).
"""

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TypeAlias

import rerun as rr
import rerun.blueprint as rrb
import rerun.catalog as rrcat
from rerun.chunk import RrdReader
from rerun.sinks import LogSinkLike
from simplecv.catalog_layers import atomic_recording, ensure_dataset, register_layer, register_named_blueprint
from simplecv.run_record import RunStart, write_run_record

LiveSinks: TypeAlias = Callable[[rr.RecordingStream], Sequence[LogSinkLike]]
"""The live sinks of one new stream of the run: a viewer's gRPC sink, the app's byte stream, or none (headless)."""

BASE: str = "base"
"""The source clip, the run's input properties and the first progress lines."""
DETECT: str = "detect"
"""GVHMR's person detection over the source: the YOLOv8x box, the ViTPose crop and keypoints."""
BODY: str = "body"
"""The SMPL-X body over the clip and the source camera."""
SKELETONS: str = "skeletons"
"""The planned camera ring, each view's skeleton video, the source crop and mask."""
DENOISE: str = "denoise"
"""The views' x_0 previews per denoising step."""
VIEWS: str = "views"
"""The generated camera rig and videos, and the generation properties."""
MATTES: str = "mattes"
"""Each generated view's BiRefNet matte (the person half's first step)."""
PRIOR: str = "prior"
"""Each view's MoGe-2 depth and normals, at half size (a viewing layer, not the flow's full-size ``moge2_prior`` cache)."""
TRAIN: str = "train"
"""The 4D person's training curves and previews."""
ASOG: str = "asog"
"""The trained 4D person as Animated SOG, and the person and timing properties."""


@dataclass(frozen=True, slots=True)
class LayerTarget:
    """Where a run's layers go."""

    output_dir: Path
    """Layer files go to ``<output_dir>/<segment>/<layer>.rrd`` (the catalog server must read this path)."""
    dataset: str
    """Catalog dataset, created when missing; also the application id of every stream of the run."""
    catalog_url: str | None
    """Catalog to register each layer on as it closes; None writes the files only."""


class RunLayers:
    """The streams of one run's layers: :meth:`open` one per stage, :meth:`close` it when the stage is done."""

    def __init__(self, segment: str, target: LayerTarget, live: LiveSinks, run: RunStart) -> None:
        self.segment: str = segment
        self.target: LayerTarget = target
        self.run: RunStart = run
        self.directory: Path = target.output_dir.expanduser().resolve() / segment
        self.directory.mkdir(parents=True, exist_ok=False)  # a segment is one run: its files are never written twice
        self._live: LiveSinks = live
        self._open: dict[str, rr.RecordingStream] = {}
        self._closed: set[str] = set()
        """Every layer ever opened: a layer file is written once."""
        self._lock: threading.Lock = threading.Lock()
        """Stages open and close on the run's thread and on its logging thread."""
        self._entry: rrcat.DatasetEntry | None = None
        self.control: rr.RecordingStream = self._stream(send_properties=False)
        """Viewer only: the stage blueprints and the progress of the run's timing."""
        sinks: Sequence[LogSinkLike] = live(self.control)
        if sinks:
            self.control.set_sinks(*sinks)

    def _stream(self, *, send_properties: bool) -> rr.RecordingStream:
        return rr.RecordingStream(self.target.dataset, recording_id=self.segment, send_properties=send_properties)

    def path(self, layer: str) -> Path:
        """The layer's file."""
        return self.directory / f"{layer}.rrd"

    def open(self, layer: str) -> rr.RecordingStream:
        """A new stream for ``layer``: its file and the live viewer. Only the base layer carries the recording's own
        properties (name, start time), so no two layers hold the same property group."""
        with self._lock:  # reserved before any sink exists: a rejected open touches no file and no viewer
            if layer in self._open or layer in self._closed:
                raise ValueError(f"layer {layer!r} of {self.segment} is already open or written")
            self._closed.add(layer)
        stream: rr.RecordingStream = self._stream(send_properties=layer == BASE)
        stream.set_sinks(*self._live(stream), rr.FileSink(str(self.path(layer))))
        with self._lock:
            self._open[layer] = stream
        return stream

    def stream(self, layer: str) -> rr.RecordingStream:
        """The open stream of ``layer``.

        Raises:
            KeyError: If ``layer`` is not open.
        """
        with self._lock:
            return self._open[layer]

    def is_open(self, layer: str) -> bool:
        """Whether ``layer`` is open now."""
        with self._lock:
            return layer in self._open

    def close(self, layer: str) -> Path:
        """Finish ``layer``: its run record, its file, and (with a catalog) its registration. Returns the file."""
        stream: rr.RecordingStream = self.stream(layer)
        try:
            write_run_record(stream, self.run.finish(layer, self.segment))
            stream.flush()
        finally:  # the layer stays owned (abort sees it) until its stream is closed, whatever failed
            stream.disconnect()
            with self._lock:
                del self._open[layer]
        path: Path = self.path(layer)
        path.chmod(0o644)
        if self.target.catalog_url is not None:
            register_layer(self.entry(), [path], layer)
        return path

    def abort(self) -> None:
        """Disconnect the layers still open (a failed or stopped run): their files stay on disk, unregistered."""
        with self._lock:
            streams, self._open = list(self._open.values()), {}
        for stream in streams:
            stream.disconnect()
        self.control.disconnect()

    def entry(self) -> rrcat.DatasetEntry:
        """The catalog dataset (created when missing).

        Raises:
            ValueError: Without a catalog.
        """
        if self.target.catalog_url is None:
            raise ValueError("this run has no catalog")
        with self._lock:
            if self._entry is None:
                self._entry = ensure_dataset(rrcat.CatalogClient(self.target.catalog_url), self.target.dataset)
            return self._entry

    def segment_url(self) -> str:
        """The segment on the catalog, as a URL the viewer opens."""
        return f"{self.target.catalog_url}/dataset/{self.entry().id}?segment_id={self.segment}"


def register_blueprints(layers: RunLayers, blueprints: Sequence[tuple[str, rrb.Blueprint]], default: str) -> None:
    """Register ``blueprints`` by name on the run's dataset, ``default`` as its default; each retires the blueprint that
    held its name. The files are new, stamped ones: the catalog server reads registered files lazily."""
    folder: Path = layers.target.output_dir.expanduser().resolve() / "_blueprints" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    for name, blueprint in blueprints:
        path: Path = folder / f"{name.replace(' ', '-')}.rbl"
        blueprint.save(layers.target.dataset, str(path))
        path.chmod(0o644)
        register_named_blueprint(layers.entry(), path.as_uri(), name, set_default=name == default)


def merge_layers(layers: RunLayers, out: Path, layout: rrb.Blueprint | None) -> Path:
    """Every layer file the run wrote, merged into one optimized recording at ``out`` (one file to download and open
    whole: per-frame logging leaves many small chunks, which the viewer walks every frame), with ``layout`` (the run's
    final one) embedded: a layer file carries none."""
    paths: list[Path] = sorted(layers.directory.glob("*.rrd"), key=lambda path: path.stat().st_mtime)
    # A run stopped before its first layer leaves nothing to optimize (and an empty file the optimizer cannot read).
    with atomic_recording(out, application_id=layers.target.dataset, recording_id=layers.segment, send_properties=False, optimize=bool(paths), default_blueprint=layout) as recording:
        for path in paths:
            recording.send_chunks(RrdReader(path).stream())
    return out
