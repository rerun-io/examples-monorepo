"""Dataset plugin surface: one config dataclass + one dataset class per dataset.

The config/``setup()`` split is simplecv's ``InstantiateConfig`` idiom (see
``simplecv/configs/base_config.py``): tyro parses the config, ``setup()``
instantiates the dataset that owns the ``download`` / ``discover`` /
``convert`` verbs. dataforge keeps its own copy of the idiom so the dataset
surface does not inherit simplecv's sequence-loader machinery.

``discover()`` is the single traversal of the raw tree: it returns identity **and**
the source location it was derived from, so ``convert`` never has to invert an
identity back into a path. ``SourceT`` is whatever a dataset needs to carry from
discovery to conversion (a directory, or a small record of parsed path parts).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import ClassVar, Generic, Self, TypeVar

import rerun as rr
import rerun.blueprint as rrb
from rerun.catalog import DatasetEntry
from serde import serde
from simplecv.catalog_layers import ChunkMap
from simplecv.run_record import RunStart, start_run, write_run_record

from dataforge import paths, video_encoding, writing
from dataforge.identity import SequenceIdentity
from dataforge.layer_validation import LayerSpec
from dataforge.timing import SequenceTimer
from dataforge.transports import RemoteFiles
from dataforge.writing import TableFields

RUN_ENVIRONMENT: tuple[str, ...] = (*paths.ENVIRONMENT, *video_encoding.ENVIRONMENT)
"""The environment variables a conversion reads (output and raw roots, the encoder's ffmpeg and session cap): a layer's
run record keeps them (``simplecv.run_record``)."""


@dataclass
class DataforgeDatasetConfig:
    """Base config for a dataforge dataset; ``setup()`` builds the dataset."""

    command: ClassVar[str]
    """CLI subcommand of the dataset, and its key in the registry."""

    _target: type
    """Dataset class instantiated by ``setup()``."""

    sequences: tuple[str, ...] | None = None
    """Only these sequences (``<dataset> --sequences a b``); None selects every one. An entry names a sequence by its key,
    its recording id or any one part and may match several; an entry that matches nothing is an error. A dataset that
    selects while it discovers or downloads (``DataforgeDataset.selects_in_discover``) takes the keys its docs name instead."""

    def __post_init__(self) -> None:
        """Refuse an empty selection and drop repeated entries, before any discover or download sees them.

        A repeated entry would make a dataset that builds its work list from the entries (umetrack, aria_gen2_pilot)
        schedule one recording twice; a subclass with its own ``__post_init__`` calls this one first.
        """
        if self.sequences is None:
            return
        if not self.sequences:
            raise ValueError("--sequences names no sequence: drop it to select every one")
        self.sequences = tuple(dict.fromkeys(self.sequences))

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        """The 2 segments ``--tier smoke`` runs, pinned by hand per dataset (``dataforge.tiers``): cheap ones from
        different archives that still cover multi-row register, preview and table paths. Empty when there is no fixed corpus."""
        return ()

    def with_sequences(self, sequences: tuple[str, ...]) -> Self:
        """This config narrowed to ``sequences``, the keys a tier selected from ``remote_sequences`` (``dataforge.tiers``)."""
        return replace(self, sequences=sequences)

    @property
    def name(self) -> str:
        """The ``dataset`` part of every ``SequenceIdentity``; ``dataforge-register`` names the catalog dataset ``dataforge.<tier>.<name>``.

        The command itself for a fixed dataset; a dataset that serves many
        corpora from one command (wildcap) derives a per-instance name.
        """
        return self.command

    @property
    def recording_prefix(self) -> str:
        """The dataset part of the recording ids, and so of the layer file names: ``name``, or a sub-dataset's parent."""
        return self.name

    def setup(self) -> DataforgeDataset:
        """Instantiate the dataset this config describes."""
        dataset: DataforgeDataset = self._target(self)
        return dataset


@dataclass
class FrameLimitedConfig(DataforgeDatasetConfig):
    """Config of a dataset that can convert a prefix of each sequence as a preview."""

    frame_limit: int | None = None
    """Convert only the first N frames, into output_root/preview-first<N>/, so a preview never overwrites or skips a full conversion."""


@dataclass
class SubDatasetConfig(DataforgeDatasetConfig):
    """Config of a sub-dataset: labels for some of another dataset's segments, under that parent's recording ids.

    ``dataforge-register`` puts the parent's own files (``SubDataset.parent_layers``) beside the sub-dataset's layers,
    by URI, in a catalog dataset of its own. The parent's tree is only read, and its catalog dataset does not change.
    """

    parent: ClassVar[str]
    """``name`` of the dataset whose segments these are: the prefix of the recording ids."""
    parent_root: Path | None = None
    """The parent's output root; None takes the folder ``<parent>`` beside this dataset's own output root, the same tier's."""

    @property
    def recording_prefix(self) -> str:
        return self.parent

    @property
    def parent_tree(self) -> Path:
        """The parent's output root.

        Raises:
            ValueError: This dataset's output root lies in it.
        """
        output_root: Path = paths.output_root()
        tree: Path = self.parent_root if self.parent_root is not None else output_root.parent / self.parent
        paths.require_outside([output_root], roots=[tree])
        return tree

    def with_parent_base(self, keys: tuple[str, ...], *, every: bool = False) -> tuple[str, ...]:
        """The ``keys`` whose ``base`` the parent's tree holds; the others are counted in one line.

        Raises:
            FileNotFoundError: The parent has none of them, or, with ``every``, lacks one.
        """
        tree: Path = self.parent_tree
        targets: dict[str, Path] = {key: paths.rrd_path(tree, layer=paths.BASE_LAYER, identity=SequenceIdentity(self.parent, (key,))) for key in keys}
        missing: list[str] = [key for key, target in targets.items() if not (base := paths.current_version(target)).is_file() or base.suffix != ".rrd"]
        if missing and (every or len(missing) == len(targets)):
            raise FileNotFoundError(
                f"no {self.parent} base in {tree} for {', '.join(missing[:3])}{' ...' if len(missing) > 3 else ''}: convert {self.parent} first. "
                f"Its tree is the folder {self.parent} beside this dataset's own output root (DATAFORGE_OUTPUT_ROOT), or --parent-root"
            )
        if missing:
            print(f"{self.command}: {len(missing)} of {len(targets)} sequences have no {self.parent} base in {tree}")
        return tuple(key for key in keys if key not in missing)

    def with_sequences(self, sequences: tuple[str, ...]) -> Self:
        """Narrowed to those of ``sequences`` the parent has (``with_parent_base``)."""
        return super().with_sequences(self.with_parent_base(sequences))


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class RemoteSequence:
    """One sequence as the source lists it, before anything is downloaded (``dataforge-download --list-remote``).

    Lets a caller with a small disk fetch, convert and prune in batches: download and convert with
    ``<dataset> --sequences <key> ...`` naming a batch of keys, then delete that batch's ``files``.
    """

    key: str
    """Value the dataset config's ``sequences`` accepts to download or convert just this sequence."""
    size_bytes: int | None
    """Bytes ``download()`` fetches for ``files``; shared files (calibration, models, annotations) are not counted. None when
    the source lists the row without its size: the dataset's ``row_size`` fetches it when a tier reaches the row."""
    files: tuple[str, ...]
    """Raw-root-relative paths only this sequence uses, safe to delete once it is converted; empty when the
    source packs several sequences into one archive."""
    group: str = ""
    """The dataset's natural group the sequence belongs to (task, scene, subject, split); tiers stratify over it."""


ConfigT = TypeVar("ConfigT", bound=DataforgeDatasetConfig)
"""Config type a concrete dataset is parameterized by (simplecv's sequence-loader idiom)."""

SourceT = TypeVar("SourceT")
"""Raw-tree handle ``discover()`` hands to ``convert()`` (an episode dir, a parsed segment record, …)."""


def select_sequences(  # noqa: UP047 — beartype requires legacy generics
    discovered: list[tuple[SequenceIdentity, SourceT]], sequences: tuple[str, ...] | None
) -> list[tuple[SequenceIdentity, SourceT]]:
    """The generic selection rule: keep the pairs whose ``sequence_key``, ``recording_id`` or one part an entry names.

    An entry may match several sequences. The result keeps discovery order (sequences that share a raw archive stay
    together for prefetch) and holds each sequence once, however many entries match it. None keeps every pair.

    Raises:
        ValueError: One or more entries match nothing; the error names every one of them.
    """
    if sequences is None:
        return discovered
    wanted: set[str] = set(sequences)
    matched: set[str] = set()
    selected: list[tuple[SequenceIdentity, SourceT]] = []
    for identity, source in discovered:
        hits: set[str] = wanted & {identity.sequence_key, identity.recording_id, *identity.parts}
        if hits:
            selected.append((identity, source))
            matched |= hits
    unmatched: list[str] = [entry for entry in dict.fromkeys(sequences) if entry not in matched]
    if unmatched:
        raise ValueError(f"No sequence matches {', '.join(map(repr, unmatched))} among {len(discovered)} discovered sequences")
    return selected


def stem_readings(tail: str) -> list[tuple[str, ...]]:
    """Every way to read a recording id after its ``<dataset>__`` prefix as identity parts (non-empty, no ``__``).

    One reading, unless a part ends or starts with an underscore beside a ``__`` joint: ``day___episode`` reads as
    ``("day_", "episode")`` or ``("day", "_episode")``.
    """
    readings: list[tuple[str, ...]] = [(tail,)] if tail and "__" not in tail else []
    for index in range(1, len(tail) - 1):
        if tail.startswith("__", index) and "__" not in tail[:index]:
            readings += [(tail[:index], *rest) for rest in stem_readings(tail[index + 2 :])]
    return readings


def select_recordings(files: list[Path], dataset: str, sequences: tuple[str, ...] | None) -> list[Path]:
    """The layer files (stem = recording id) of ``dataset`` that ``sequences`` names, for the verbs that read files.

    The generic rule, read from file names without decoding them: an entry is the stem itself, a key whose recording id
    is the stem or begins it at a ``__`` joint (a budget tier names a listed row, e.g. a Harmony4D zip of several
    segments), or a part of every reading of the stem (``stem_readings``). A part that only some readings hold is
    ambiguous, and the error asks for the full recording id instead of guessing. None keeps every file.

    Raises:
        ValueError: An entry is ambiguous for some file, or one or more entries match no file.
    """
    if sequences is None:
        return files
    encoded: dict[str, str] = {}
    for entry in sequences:
        try:
            encoded[entry] = SequenceIdentity(dataset, (entry,)).recording_id
        except ValueError:  # not a key (a recording id holds "__"); it can still be the stem itself
            continue
    matched: set[str] = set()
    ambiguous: list[str] = []
    selected: list[Path] = []
    for path in files:
        readings: list[tuple[str, ...]] = stem_readings(path.stem.removeprefix(f"{dataset}__"))
        hits: set[str] = set()
        for entry in sequences:
            prefix: str | None = encoded.get(entry)
            row: bool = prefix is not None and path.stem.startswith(f"{prefix}__")  # a listed row holding several segments
            if path.stem in (entry, prefix) or row or (readings and all(entry in parts for parts in readings)):
                hits.add(entry)
            elif any(entry in parts for parts in readings):
                ambiguous.append(f"{entry!r} in {path.stem}")
        if hits:
            selected.append(path)
            matched |= hits
    if ambiguous:
        raise ValueError(f"A part may belong to either side of a '__' joint ({', '.join(ambiguous)}): name the full recording id")
    unmatched: list[str] = [entry for entry in sequences if entry not in matched]
    if unmatched:
        raise ValueError(f"No sequence matches {', '.join(map(repr, unmatched))} among {len(files)} recordings")
    return selected


class DataforgeDataset(Generic[ConfigT, SourceT], ABC):
    """A dataset dataforge can download, enumerate, and convert to layer rrds."""

    layers: tuple[str, ...] = paths.LAYERS
    """Layers this dataset publishes, in loading order."""

    def __init__(self, config: ConfigT) -> None:
        self.config: ConfigT = config
        self.timer: SequenceTimer = SequenceTimer()
        """Stage clock of the sequence being converted.

        dataforge-convert installs a fresh one before every sequence; converters
        time stages with self.timer.stage(name) and report self.timer.capture_s.
        """
        self.run: RunStart | None = None
        """The convert command's run identity (``simplecv.run_record.start_run``), taken before any sequence and shared by
        its sequences; None outside it, where each layer takes a fresh one when it opens."""

    def targets(self, identity: SequenceIdentity, *, force: bool = False) -> dict[str, Path]:
        """Layer files for one sequence (``paths.write_target``): the current version of each written layer, and under
        ``force`` a new version beside it, never the registered file; a ``FrameLimitedConfig`` preview lands in its own tree."""
        frame_limit: int | None = self.config.frame_limit if isinstance(self.config, FrameLimitedConfig) else None
        return {layer: paths.write_target(target, force=force) for layer, target in paths.layer_targets(identity, self.layers, frame_limit=frame_limit).items()}

    def layer_root(self, layer: str) -> Path:
        """The output root that holds ``layer``'s directory."""
        return paths.output_root()

    def layer_files(self, layers: Iterable[str]) -> dict[str, list[Path]]:
        """The current files of ``layers`` (``paths.layer_files``), as ``dataforge-register`` registers them."""
        return {layer: paths.layer_files(self.layer_root(layer) / layer, self.config.recording_prefix) for layer in layers}

    def pending_layers(self, identity: SequenceIdentity, *, force: bool, roots: Iterable[Path]) -> tuple[dict[str, Path], list[str]]:
        """First half of a conversion: the sequence's targets and, in order, the layers it still has to write.

        Refuses destinations (and the work directory) beneath ``roots``, the dataset's
        protected inputs, before anything is read. A layer already published is pending
        only under ``force``.
        """
        targets: dict[str, Path] = self.targets(identity, force=force)
        paths.require_outside([*targets.values(), paths.work_root()], roots=roots)
        pending: list[str] = [layer for layer, target in targets.items() if not writing.should_skip(target, force=force)]
        return targets, pending

    def write_layers(
        self,
        identity: SequenceIdentity,
        targets: Mapping[str, Path],
        pending: Sequence[str],
        writers: Mapping[str, Callable[[rr.RecordingStream], None]],
        *,
        together: Callable[[dict[str, rr.RecordingStream]], None] | None = None,
        base_blueprint: rrb.Blueprint | None = None,
    ) -> None:
        """Second half of a conversion: open, write and publish every pending layer, timed as ``write:<layer>``.

        A layer with an entry in ``writers`` is written alone, in ``pending`` order. The
        pending layers without one are opened together and handed to ``together``, for
        layers fed by one pass over a shared read (EPFL's pose CSVs); it times its own work.
        ``base_blueprint`` replaces the default blueprint in the base layer (a sequence's own layout).
        """
        for layer in pending:
            if layer in writers:
                with self.timer.stage(f"write:{layer}"), self.layer_recording(identity, layer, targets[layer], base_blueprint) as recording:
                    writers[layer](recording)
        rest: list[str] = [layer for layer in pending if layer not in writers]
        if not rest:
            return
        if together is None:
            raise ValueError(f"no writer for pending layers {rest}")
        with ExitStack() as stack:
            together({layer: stack.enter_context(self.layer_recording(identity, layer, targets[layer])) for layer in rest})

    final_per_raw: ClassVar[float] = 1.0
    """Final layer bytes per raw byte, measured on converted data; tiers estimate a segment's output from its listed raw size."""

    segments_per_row: ClassVar[float] = 1.0
    """Converted segments per listed ``remote_sequences`` row (1.0 when each row is one segment; higher for multi-segment archive listings)."""

    gpu_layers: ClassVar[tuple[str, ...]] = ()
    gpu_reads_raw: ClassVar[bool] = False
    gpu_layer_specs: ClassVar[dict[str, LayerSpec]] = {}
    gpu_step: ClassVar[str] = "dataforge-soma-x"

    def raw_lock(self, key: str) -> AbstractContextManager[None]: return nullcontext()

    def gpu_command(self, sequences: tuple[str, ...] | None) -> list[str]:
        return ["pixi", "run", "--frozen", "-e", "dataforge-soma-x", self.gpu_step, "--dataset", self.config.name, *(("--sequences", *sequences) if sequences else ())]

    trail_rigs: ClassVar[tuple[int, ...]] = ()
    """Moving rigs that get a derived head trail (``dataforge-trail``, layer ``trail``) and whose 3D views show it; empty
    for a dataset whose pose layers write their own trails (rig datasets, GSI) or whose rigs never move."""

    trail_follow: ClassVar[bool] = False
    """The ``trail`` layer also writes each trail rig's level follow frame (``schema.follow_path``), for a layout whose
    chase is a ``blueprints.FollowChase``; the base layer must state the world's axes at the root."""

    path_sources: ClassVar[tuple[str, ...]] = ()
    """Run sources whose whole path a pose layer writes (``/world/runs/<source>/trajectory``) from the trail rigs' own poses.
    The card excludes them, and the segment layout then drops the derived whole path, which would draw the same line twice."""

    optimized_layers: ClassVar[tuple[str, ...]] = ()
    """Small columnar layers compacted before publication; mesh layers must keep their boundaries."""

    @contextmanager
    def layer_recording(self, identity: SequenceIdentity, layer: str, target: Path, blueprint: rrb.Blueprint | None = None, *, started_at: str | None = None, exclusive: bool = False) -> Iterator[rr.RecordingStream]:
        """Open one layer's atomic recording (``writing.atomic_recording``); on a clean exit it gets its run record
        (:mod:`simplecv.run_record`), timed from the sequence's start: ``started_at`` (ISO 8601) for a caller that times
        each segment itself (``dataforge-soma-x``), else the dataset's own timer.

        Only the base layer embeds a blueprint (``blueprint``, else the dataset's default) and Rerun's own
        ``RecordingInfo``; a derived layer stacks onto it under the same recording id.

        TODO(dataforge): decide whether to keep embedding. A catalog registers only the first recording of an rrd
        (Rerun 0.41 ``DatasetEntry.register``), so it never sees this blueprint; ``apis/register.py`` publishes the
        layouts it does use. The embedded copy serves only a base opened as a local file, and some datasets embed a
        per-sequence layout that differs from the registered one (SelfCap: base-only vs. all layers; MAMMA: one
        sequence's rig). The alternative: stop embedding and save an ``.rbl`` beside local files.
        """
        base: bool = layer == paths.BASE_LAYER
        run: RunStart = self.run if self.run is not None else start_run(self.config, source=Path(__file__), environment=RUN_ENVIRONMENT)
        sequence: RunStart = replace(run, started=datetime.fromisoformat(self.timer.started_at if started_at is None else started_at))
        with writing.atomic_recording(
            target,
            recording_id=identity.recording_id,
            default_blueprint=(self.default_blueprint() if blueprint is None else blueprint) if base else None,
            send_properties=base,
            optimize=layer in self.optimized_layers,
            exclusive=exclusive,
            chunks=self.layer_chunks(identity),
        ) as recording:
            yield recording
            write_run_record(recording, sequence.finish(layer, identity.recording_id))

    def layer_chunks(self, identity: SequenceIdentity) -> ChunkMap | None:
        """A map every chunk of the sequence's layers passes through before publication; None (most datasets) writes them as logged."""
        return None

    @property
    def keeps_raw(self) -> bool:
        """Whether converting leaves the raw files: the GPU step reads them later, or they are the dataset's ``source_layer``."""
        return self.gpu_reads_raw or self.source_layer is not None

    source_layer: ClassVar[str | None] = None
    """A layer registered from the source's own file instead of a converted one (``source_uri``); None for most datasets."""

    def source_uri(self, recording_id: str) -> str:
        """Where the catalog reads the ``source_layer`` of one segment.

        Raises:
            NotImplementedError: The dataset registers no source file.
        """
        raise NotImplementedError(f"{self.config.name} registers no {self.source_layer} layer")

    @abstractmethod
    def download(self) -> None:
        """Fetch (or verify) the raw corpus this dataset converts from."""

    def remote_files(self) -> RemoteFiles | None:
        """The selected rows' files, for ``dataforge-tier``'s streaming engine (``apis.tier.stream``), after fetching the files
        the rows share (models, calibration). None (the default): ``dataforge-tier`` downloads batch by batch through ``download()``."""
        return None

    def remote_sequences(self) -> list[RemoteSequence]:
        """Every sequence the source offers, without downloading it; see ``RemoteSequence``."""
        raise NotImplementedError(f"{type(self).__name__} cannot list its source")

    def row_size(self, row: RemoteSequence) -> int:
        """``row``'s bytes as listed; a source that lists rows without sizes fetches one row's here (``tiers.select`` calls it
        only for the rows it reaches)."""
        if row.size_bytes is None:
            raise ValueError(f"{type(self).__name__} listed {row.key} without a size and fetches none")
        return row.size_bytes

    def raw_present(self, row: RemoteSequence) -> bool: return bool(row.files) and all((self.raw_root / name).exists() for name in row.files)

    @abstractmethod
    def discover(self) -> list[tuple[SequenceIdentity, SourceT]]:
        """Walk the raw tree once, pairing every convertible sequence with its source."""

    def sequences(self) -> list[SequenceIdentity]:
        """Identities of the selected sequences, the ones ``dataforge-convert`` converts (``selected``)."""
        return [identity for identity, _ in self.selected()]

    def selected(self) -> list[tuple[SequenceIdentity, SourceT]]:
        """The discovered ``(identity, source)`` pairs ``config.sequences`` selects; ``discover()`` stays the raw inventory."""
        return self.select(self.discover())

    selects_in_discover: ClassVar[bool] = False
    """True when ``discover()`` already narrows to ``config.sequences`` by the dataset's own rule (archive prefixes, exact
    release names, ...); ``select`` then keeps every pair instead of filtering again by the generic rule."""

    download_selects: ClassVar[bool] = False
    """True when ``download()`` honours ``config.sequences``; ``dataforge-download`` refuses a selection otherwise."""

    def select(self, discovered: list[tuple[SequenceIdentity, SourceT]]) -> list[tuple[SequenceIdentity, SourceT]]:
        """The discovered pairs ``config.sequences`` selects, by ``select_sequences`` unless ``selects_in_discover``."""
        if self.selects_in_discover:
            return discovered
        return select_sequences(discovered, self.config.sequences)

    def prefetch(self, identity: SequenceIdentity, source: SourceT, *, force: bool) -> None:
        """Optionally fetch raw inputs on a background thread.

        Must not touch self.timer, recordings, or print per-sequence progress.
        """

    def prefetch_next(self, identity: SequenceIdentity, source: SourceT, *, current_source: SourceT, force: bool) -> None:
        """Prefetch with the current source available for shared scratch budgets."""
        self.prefetch(identity, source, force=force)

    def raw_files(self, identity: SequenceIdentity, source: SourceT) -> tuple[Path, ...]:
        """The raw files ``download`` fetched for this sequence, its share of files other sequences also use included, all under
        ``raw_root``. ``dataforge-convert`` deletes them once the sequence's layers are written, a shared one after its last
        selected user, unless ``--keep-raw``.

        Empty, the default, keeps every raw file: our own captures (RoboCap, SelfCap, WildCap, Insta360) and raw data that
        cannot be fetched again stay. Files a dataset's doc promises a rebuild without the network reads stay too (LaMAria's
        ground truth, MSD's calibration, the ASL datasets' csv and yaml files); other derived-layer rebuilds download again.
        """
        return ()

    @property
    def raw_root(self) -> Path:
        """The directory raw deletion never leaves: the config's ``root``."""
        root: object = getattr(self.config, "root", None)
        if not isinstance(root, Path):
            raise TypeError(f"{type(self.config).__name__} has no root to delete raw files under")
        return root

    @abstractmethod
    def convert(self, identity: SequenceIdentity, source: SourceT, *, force: bool) -> Path:
        """Write the base (and derived) layer rrds of one sequence; return the base path."""

    @abstractmethod
    def default_blueprint(self) -> rrb.Blueprint:
        """Dataset-wide default blueprint, registered on the catalog dataset.

        Per-recording blueprints are embedded at convert; this is the "dataset
        default at register" half of the design. A dataset that cannot produce
        one (e.g. a corpus-derived layout with no readable captures) raises
        rather than degrading to viewer heuristics.
        """

    @abstractmethod
    def table_blueprint(self) -> rrb.Blueprint:
        """Lightweight segment-table preview card, registered with ``DatasetEntry.register_table_blueprint``.

        The viewer renders every visible dataset row through this blueprint at
        once ("Table cards and blueprints" experimental setting), so it must
        stay cheap — cards decode exactly one stream (the front-stereo pane);
        everything else is excluded rather than hidden. Mandatory for the same
        reason: without it, table cards fall back to viewer heuristics that
        decode every stream of every visible row.
        """

    def catalog_blueprints(self, entry: DatasetEntry) -> tuple[rrb.Blueprint, rrb.Blueprint | rrb.table.TableBlueprint]:
        """The segment and segment-table layouts ``dataforge-register`` publishes for ``entry``, its layers registered.

        A dataset whose layout depends on what the catalog holds reads ``entry``; by default the layouts are fixed.
        """
        return self.default_blueprint(), self.table_blueprint()

    def extra_blueprints(self) -> list[tuple[str, rrb.Blueprint]]:
        """Further named segment layouts ``dataforge-register`` publishes beside the default: ``(suffix, layout)`` pairs,
        registered under ``suffix`` itself (names are per dataset; the ``.rbl`` file name starts with the catalog name, so the
        retiring sweep finds it) and never as the default (e.g. a layout that adds a derived layer's views).

        Every run republishes them with the defaults, so the sweep that retires older blueprints keeps them. Most datasets
        have none.
        """
        return []

    def register_assets(self, entry: DatasetEntry, output_root: Path) -> None:
        """Register the dataset's shared static models as catalog assets, after its layers are registered.

        ``dataforge-register`` calls this on every run, so assets follow the current code and the registered
        segments. Most datasets have none.

        Args:
            entry: The catalog dataset, with every layer registered.
            output_root: Where the asset files are written; the server must be able to read them.
        """

    def table_fields(self) -> TableFields:
        """Segment-table columns the card and table layouts show by default.

        The segment table carries every property a layer writes, far more than a card
        can show legibly. Empty keeps the viewer default (every property column).
        """
        return TableFields()


SubConfigT = TypeVar("SubConfigT", bound=SubDatasetConfig)


class SubDataset(DataforgeDataset[SubConfigT, SourceT]):
    """A dataset of labels for some of another dataset's segments (``SubDatasetConfig``)."""

    parent_layers: ClassVar[tuple[str, ...]]
    """The ones of ``layers`` whose files are the parent's: registered from its output root and never written here. A segment the
    parent has no such file for goes without that layer."""

    def with_parent_base(self, pairs: list[tuple[SequenceIdentity, SourceT]]) -> list[tuple[SequenceIdentity, SourceT]]:
        """What ``discover()`` returns of the selected ``pairs``: those whose base the parent has; a sequence named in
        ``--sequences`` must have one (``SubDatasetConfig.with_parent_base``)."""
        kept: tuple[str, ...] = self.config.with_parent_base(tuple(identity.sequence_key for identity, _ in pairs), every=self.config.sequences is not None)
        return [pair for pair in pairs if pair[0].sequence_key in kept]

    def layer_root(self, layer: str) -> Path:
        return self.config.parent_tree if layer in self.parent_layers else super().layer_root(layer)

    def targets(self, identity: SequenceIdentity, *, force: bool = False) -> dict[str, Path]:
        """A parent layer's target is the parent's current file, to read."""
        current: dict[str, Path] = {
            layer: paths.current_version(paths.rrd_path(self.layer_root(layer), layer=layer, identity=identity)) for layer in self.parent_layers
        }
        return super().targets(identity, force=force) | current

    def layer_files(self, layers: Iterable[str]) -> dict[str, list[Path]]:
        """Only the segments this dataset has a layer of its own for.

        Raises:
            FileNotFoundError: It has a layer for a segment whose base the parent lacks.
        """
        found: dict[str, list[Path]] = super().layer_files(layers)
        own: set[str] = {path.stem for layer, files in found.items() if layer not in self.parent_layers for path in files}
        orphans: list[str] = sorted(own - {path.stem for path in found.get(paths.BASE_LAYER, [])})
        if orphans:
            raise FileNotFoundError(f"{self.config.name}: no parent {paths.BASE_LAYER} under {self.layer_root(paths.BASE_LAYER)} for {', '.join(orphans)}")
        return {layer: [path for path in files if path.stem in own] for layer, files in found.items()}

    def pending_layers(self, identity: SequenceIdentity, *, force: bool, roots: Iterable[Path]) -> tuple[dict[str, Path], list[str]]:
        """The parent's files are only read: they are never pending, and may lie beneath ``roots`` (its full tree is on a raw share)."""
        targets: dict[str, Path] = self.targets(identity, force=force)
        own: dict[str, Path] = {layer: target for layer, target in targets.items() if layer not in self.parent_layers}
        paths.require_outside([*own.values(), paths.work_root()], roots=roots)
        return targets, [layer for layer, target in own.items() if not writing.should_skip(target, force=force)]
