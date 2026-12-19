"""Atomic publication of layer artifacts: tmp file → ``os.replace``.

Half-written files poison batch runs and the catalog server, so a target either
exists complete or not at all ("exists = done"). Never save over an rrd (or an
``.rbl``) that a catalog server has registered — truncation poisons the server;
re-runs write a fresh tmp and atomically replace, and the catalog re-registers.
A writer that must never replace a file publishes with a hard link instead (``atomic_write(exclusive=True)``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import rerun as rr
import rerun.blueprint as rrb
from rerun import bindings
from rerun.catalog import DatasetEntry
from rerun.recording_stream import RecordingStream
from simplecv import catalog_layers
from simplecv.catalog_layers import atomic_write

from dataforge import paths, schema
from dataforge.identity import SequenceIdentity

APPLICATION_ID: str = "dataforge"
"""Rerun application id of every recording this package writes; one package, one app."""

CONVERT_SCHEMA_VERSION: str = "2"
"""Schema version shared by recording properties and conversion timing records."""

SEGMENT_LINK_COLUMN: str = "recording link"
"""The segment table's generated URI column; the one the table blueprint turns into a preview."""


@dataclass(frozen=True, slots=True)
class TableField:
    """One segment-table column a layout shows by default, under a readable header."""

    column: str
    """Physical column name, e.g. ``property:episode:action``."""
    name: str
    """Header the card or table shows instead of the physical name."""


@dataclass(frozen=True, slots=True)
class TableFields:
    """The columns each segment-table layout shows by default, in display order.

    A layout with no fields keeps the viewer's default (every property column); a layout
    with fields shows exactly those and hides every other non-system column, which the
    viewer's column menu can still bring back.
    """

    cards: tuple[TableField, ...] = ()
    """Card body fields, below the title and the preview."""
    table: tuple[TableField, ...] = ()
    """Table columns after the recording link."""
    sort_by: str | None = None
    """Column that orders the rows, ascending; ignored when the table does not have it. None keeps the data order."""


@dataclass(frozen=True, slots=True)
class PublishedColumns:
    """``TableFields`` applied to the columns a segment table has at publish time: a blueprint names no other column, since
    the viewer refuses to load a table whose blueprint projects a missing one ("Unable to project columns")."""

    table_shown: tuple[TableField, ...]
    """Fields the table layout shows, those the table has."""
    cards_shown: tuple[TableField, ...]
    """Fields the card layout shows, those the table has."""
    table_hidden: tuple[str, ...]
    """Columns the table layout hides."""
    cards_hidden: tuple[str, ...]
    """Columns the card layout hides."""
    sort_by: str | None
    """Column that orders the rows, when the table has it."""


def published_columns(fields: TableFields, columns: Sequence[str]) -> PublishedColumns:
    """Resolve what each segment-table layout shows, hides and sorts by, among the columns the table has.

    A layout with fields hides every column it does not declare, the system columns too, except the recording link. A layout with no fields hides nothing. A declared field, hidden column or sort column
    the table does not have is left out; the next publish after a layer adds it names it.

    Args:
        fields: Columns each layout shows by default.
        columns: Every column of the segment table at publish time.
    """

    def hidden(shown: tuple[TableField, ...]) -> tuple[str, ...]:
        declared: set[str] = {field.column for field in shown}
        return tuple(column for column in dict.fromkeys(columns) if shown and column not in declared and column != SEGMENT_LINK_COLUMN)

    present: set[str] = set(columns)
    return PublishedColumns(
        table_shown=tuple(field for field in fields.table if field.column in present),
        cards_shown=tuple(field for field in fields.cards if field.column in present),
        table_hidden=hidden(fields.table),
        cards_hidden=hidden(fields.cards),
        sort_by=fields.sort_by if fields.sort_by in present else None,
    )


def unknown_table_columns(published: PublishedColumns, columns: Sequence[str]) -> list[str]:
    """Columns a published table blueprint names that the segment table does not have, in naming order.

    The viewer refuses a table whose blueprint projects a missing column ("Unable to project columns"), which is what a
    layer dropped after the last publish leaves behind (its ``property:run_<layer>:*`` columns go with it).
    """
    shown: tuple[TableField, ...] = (*published.table_shown, *published.cards_shown)
    sort: tuple[str, ...] = () if published.sort_by is None else (published.sort_by,)
    named: dict[str, None] = dict.fromkeys((*(field.column for field in shown), *published.table_hidden, *published.cards_hidden, *sort))
    present: set[str] = set(columns)
    return [column for column in named if column not in present and column != SEGMENT_LINK_COLUMN]


def episode_table_fields(*names: str) -> TableFields:
    """Cards and table both show ``property:episode:<name>`` for each of ``names``, then the frame count."""
    fields: tuple[TableField, ...] = (*(TableField(f"property:episode:{name}", name) for name in names), TableField("property:capture:num_frames", "frames"))
    return TableFields(cards=fields, table=fields)


def view_rules(view: rrb.View) -> list[str]:
    """A view's content rules with ``$origin`` filled in (no contents: the viewer's default, ``$origin/**``)."""
    raw: object = view.contents
    contents: list[str] = [raw] if isinstance(raw, str) else [str(rule) for rule in raw] if isinstance(raw, list) and raw else ["$origin/**"]
    return [rule.replace("$origin", str(view.origin)) for rule in contents]


def blueprint_views(blueprint: rrb.Blueprint) -> list[rrb.View]:
    """Every view in the blueprint's container tree, in layout order."""
    views: list[rrb.View] = []

    def walk(node: rrb.View | rrb.Container) -> None:
        if isinstance(node, rrb.View):
            views.append(node)
        else:
            for child in node.contents:
                walk(child)

    walk(blueprint.root_container)
    return views


def save_table_blueprint(
    blueprint: rrb.Blueprint,
    target: Path,
    *,
    timeline: str,
    fields: TableFields,
    columns: Sequence[str],
    loop: bool = False,
    application_id: str = APPLICATION_ID,
) -> PublishedColumns:
    """Write a Rerun 0.41 segment-table blueprint: the views plus the ``/table`` entities.

    The card and table layouts each name the preview column; ``TableColumnPreview`` marks it as
    a preview column and lists the views a preview renders.
    Every view is embedded as in a plain ``.rbl``; the extra entities are logged on the
    blueprint timeline through the low-level archetypes, as the SDK's ``table_blueprints``
    example does until a Python API exists. The recording link column comes first in the
    table layout and is the card's link; the card title is the recording name property.

    Args:
        blueprint: The preview views, laid out as the card shows them.
        target: ``.rbl`` to write; replaced atomically.
        timeline: Timeline the previews play on.
        fields: Columns each layout shows by default; see ``TableFields``.
        columns: Every column of the segment table at publish time; see ``published_columns``.
        loop: Previews play from the start of ``timeline`` on their own (a short preview layer), instead of waiting paused.
        application_id: The blueprint's application id (a published dataset's name).

    Returns:
        The columns the blueprint names, for a check against the table after publication (``unknown_table_columns``).
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    with atomic_write(target) as temp_path, RecordingStream._from_native(
        bindings.new_blueprint(application_id=application_id, make_default=False, make_thread_default=False, default_enabled=True)
    ) as stream:
        stream.save(str(temp_path))
        stream.set_time("blueprint", sequence=0)
        blueprint._log_to_stream(stream)
        link: str = rr.escape_entity_path_part(SEGMENT_LINK_COLUMN)
        view_paths: list[str] = [view.blueprint_path() for view in blueprint_views(blueprint)]
        published: PublishedColumns = published_columns(fields, columns)
        layouts: tuple[tuple[str, tuple[TableField, ...], tuple[str, ...]], ...] = (
            ("/table/layouts/table/columns", published.table_shown, published.table_hidden),
            ("/table/layouts/cards/fields", published.cards_shown, published.cards_hidden),
        )
        for prefix, shown, hidden in layouts:
            stream.log(f"{prefix}/{link}", rrb.experimental.TableColumnPreview(views=view_paths))
            for field in shown:
                stream.log(f"{prefix}/{rr.escape_entity_path_part(field.column)}", rrb.experimental.TableColumn(visible=True, name=field.name))
            for column in hidden:
                stream.log(f"{prefix}/{rr.escape_entity_path_part(column)}", rrb.experimental.TableColumn(visible=False))
        stream.log(
            "/table",
            rrb.experimental.PreviewsConfig(timeline=timeline, play_state="Playing", start_point=0.0)
            if loop
            else rrb.experimental.PreviewsConfig(timeline=timeline),
        )
        if published.sort_by is not None:
            stream.log("/table", rrb.experimental.TableBlueprint(sort_by=rrb.table.SortBy(published.sort_by, direction="Ascending")))
        stream.log("/table/layouts/table", rrb.experimental.TableLayout(column_order=[SEGMENT_LINK_COLUMN, *(f.column for f in published.table_shown)]))
        stream.log(
            "/table/layouts/cards",
            rrb.experimental.CardLayout(
                field_order=[SEGMENT_LINK_COLUMN, *(f.column for f in published.cards_shown)], title="property:RecordingInfo:name", link=SEGMENT_LINK_COLUMN
            ),
        )
    return published


def should_skip(target: Path, *, force: bool) -> bool:
    """Idempotency check: an existing target is done unless ``--force``."""
    return target.exists() and not force


@contextmanager
def recording_to(
    path: Path,
    *,
    application_id: str = APPLICATION_ID,
    recording_id: str,
    default_blueprint: rrb.Blueprint | None = None,
    send_properties: bool = True,
) -> Iterator[rr.RecordingStream]:
    """Yield a recording saved to exactly ``path``; the caller owns publication.

    The lower half of ``atomic_recording``, for a converter writing **several**
    layers that must be published together: it stages each one under its own
    ``atomic_write`` and writes into the temp paths, which ``atomic_recording``'s
    single-target contract cannot express. The recording is flushed and closed on
    exit, so ``path`` is complete and readable by the time the caller returns —
    which is what lets a derived layer read the staged base rrd it was just
    handed.

    Args:
        path: Exact file to save into; nothing is replaced or cleaned up here.
        application_id: Rerun application id; one per package.
        recording_id: Shared across a sequence's layers — it is what stacks them.
        default_blueprint: Layout embedded in the file, if any.
        send_properties: Whether Rerun adds its own ``RecordingInfo`` (the name
            and the wall-clock start time). See ``atomic_recording``.
    """
    with rr.RecordingStream(application_id=application_id, recording_id=recording_id, send_properties=send_properties) as recording:
        # The footer lets the catalog serve each chunk whole (meshes.log_mesh_batch relies on it).
        recording.save(path, default_blueprint=default_blueprint, write_footer=True)
        yield recording


atomic_recording = partial(catalog_layers.atomic_recording, application_id=APPLICATION_ID)
"""``simplecv.catalog_layers.atomic_recording`` with this package's application id (a caller may still pass another)."""


def select_segments(entry: DatasetEntry, requested: Sequence[str]) -> list[str]:
    """Registered segment IDs to work on: the requested ones, or every segment when none are named.

    Raises:
        ValueError: If a requested ID is absent from the dataset or is not a plain file stem.
    """
    registered: set[str] = set(entry.segment_ids())
    selected: list[str] = sorted(requested or registered)
    missing: set[str] = set(selected) - registered
    if missing:
        raise ValueError(f"segments absent from {entry.name}: {sorted(missing)}")
    for segment in selected:
        if Path(segment).name != segment:
            raise ValueError(f"invalid segment ID: {segment}")
    return selected


def registered_paths(entry: DatasetEntry) -> set[Path]:
    """Every file the catalog dataset has registered, any layer, resolved (one segment-table query)."""
    table = entry.segment_table().select("rerun_storage_urls").to_arrow_table()
    return {Path(unquote(urlparse(url).path)).resolve() for urls in table.column("rerun_storage_urls").to_pylist() for url in urls or []}


def write_segment_layer(
    entry: DatasetEntry,
    layer: str,
    output_dir: Path,
    segments: Sequence[str],
    log: Callable[[str, rr.RecordingStream], None],
    *,
    application_id: str = "dataforge",
    register: bool = True,
    replace: bool = True,
) -> list[str]:
    """Write one ``<segment>.rrd`` per segment under ``output_dir`` and register them as ``layer``.

    Use ``dataforge-swap-layer`` for gated replacement on the shared server.

    Each file is written atomically with the segment's own recording id, so it
    joins that segment. An existing copy is never rewritten (``paths.rebuild_target``):
    ``replace`` writes a new version ``<output_dir>/v<stamp>/<segment>.rrd`` and
    registers it in the old one's place, and a path the catalog lists is refused. A
    layer never restates recording properties: a second ``/__properties`` chunk
    collides with the base segment's when the catalog merges layers. Returns the
    written file URIs (``register=False`` only prepares the files). ``replace=False``
    never writes beside an existing file nor replaces a registered layer: either is an error.
    """
    registered: set[Path] = registered_paths(entry) if register else set()
    written: list[Path] = []
    for segment in segments:
        output: Path | None = paths.rebuild_target(output_dir.resolve(), segment, force=replace, registered=registered)
        if output is None:
            raise FileExistsError(f"{output_dir / segment}.rrd exists; replace=False never writes another version")
        with atomic_recording(output, application_id=application_id, recording_id=segment, send_properties=False, exclusive=True) as recording:
            log(segment, recording)
        written.append(output)
    if register:
        catalog_layers.register_layer(entry, written, layer, replace=replace)
    return [output.as_uri() for output in written]


def send_capture_properties(
    recording: rr.RecordingStream,
    identity: SequenceIdentity,
    convert_version: str = CONVERT_SCHEMA_VERSION,
    /,
    *,
    num_cameras: int,
    num_frames: int,
    **extra: Any,
) -> None:
    """Name the recording and stamp it with the dataforge capture/convert properties.

    Args:
        recording: Destination recording stream.
        identity: Sequence identity; its ``recording_id`` becomes the recording name.
        convert_version: ``property:convert:version``; a dataset whose base changed meaning on its own raises it alone.
            Positional-only, so a dataset's unpacked capture keys can never set it.
        num_cameras: Cameras actually logged in this recording.
        num_frames: Longest per-camera video sample count.
        **extra: Dataset-specific capture keys (``start_time_ns``, ``task``, …);
            ``None`` values are dropped rather than written as empty values.
    """
    recording.send_recording_name(identity.recording_id)
    present: dict[str, Any] = {key: value for key, value in extra.items() if value is not None}
    recording.send_property(
        "capture",
        rr.AnyValues(schema=schema.DATAFORGE_SCHEMA_VERSION, num_frames=num_frames, num_cameras=num_cameras, **present),
    )
    recording.send_property("convert", rr.AnyValues(version=convert_version))
