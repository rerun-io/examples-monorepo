"""Mount + refresh per-sequence layer ``.rrd`` directories as Rerun catalog datasets.

Each sequence on disk is laid out as one directory per ``<DATASET>/<seq>/``
containing 3-7 ``.rrd`` files (one per source data stream). All layer files
share the sequence's ``recording_id``, so registering each one under its
filename stem as ``layer_name`` collapses them into a single segment per
sequence at query/view time. See ``docs/schema.md`` for the schema.

The catalog exposes one Rerun ``Dataset`` per source benchmark — the
lowercased first-level directory name (``euroc``, ``kitti``, ``7scenes``,
…). This matches Rerun's idiomatic shape: a Dataset is "a collection of
recorded runs of a given task", semantically related and schema-consistent.
VSLAM-LAB benchmarks are different tasks with different sensor rigs, world
frames, and layer sets, so each becomes its own Dataset. Cross-source
analytics is a client-side concat across per-Dataset ``segment_table()``
calls.

Two entry points share the same per-layer-group registration helper:

* ``mount_catalog`` starts a new in-process gRPC server, discovers source
  directories under ``rrd_dir``, creates one catalog Dataset per source,
  and registers each source's layer files into its Dataset.

* ``refresh_catalog`` connects to an already-running catalog server via
  ``CatalogClient`` and re-registers a subset of files using
  ``OnDuplicateSegmentLayer.REPLACE``. Used to push edits without
  restarting the server (avoids the 30-40 s parse cost of the full
  corpus on every dev-loop iteration).
"""

from __future__ import annotations

import atexit
import tempfile
import weakref
from collections import defaultdict
from collections.abc import Sequence
from os import PathLike
from pathlib import Path

import rerun as rr
import rerun.blueprint as rrb
from rerun.catalog import CatalogClient, OnDuplicateSegmentLayer
from tqdm import tqdm


def _filter_layer_files(
    rrd_dir: Path,
    *,
    datasets: tuple[str, ...] = (),
    layers: tuple[str, ...] = (),
    only: tuple[str, ...] = (),
) -> list[Path]:
    """Apply ingest-style filters to the recursive ``*.rrd`` glob.

    Files live at ``<rrd_dir>/<dataset>/<seq>/<layer>.rrd``, so:

    * ``datasets``: keep only files whose grandparent directory matches.
    * ``layers``: keep only files whose stem (= layer name) matches.
    * ``only``: keep only files whose ``<dataset>/<seq>`` slug matches.

    Empty filter tuples mean "no restriction" for that axis, mirroring
    ``tools/ingest.py``'s ``IngestConfig`` semantics.
    """
    files = sorted(rrd_dir.rglob("*.rrd"))
    if datasets:
        ds_set = set(datasets)
        files = [f for f in files if f.parent.parent.name in ds_set]
    if layers:
        layer_set = set(layers)
        files = [f for f in files if f.stem in layer_set]
    if only:
        only_set = set(only)
        files = [f for f in files if f"{f.parent.parent.name}/{f.parent.name}" in only_set]
    return files


def _register_layer_groups(
    dataset: object,
    layer_files: list[Path],
    *,
    on_duplicate: OnDuplicateSegmentLayer,
    show_progress: bool,
    position: int = 0,
    leave: bool = True,
) -> None:
    """Register ``layer_files`` against ``dataset``, batched per layer name.

    The server has a fast path when ``register`` is called with a
    single ``layer_name`` and many URIs — it processes the URIs as one
    bulk operation instead of one (uri, layer_name) pair at a time.
    Group files by their filename stem (which is also their layer
    name) and issue one register call per group; for ~500 files this
    drops the round-trip overhead from ~10 s to under 1 s. Server-side
    .rrd parsing dominates the rest, and grouping doesn't speed that
    up.

    ``position`` and ``leave`` are forwarded to the inner tqdm so callers
    can nest this bar under an outer "sources" bar (use ``position=1,
    leave=False`` for the inner bar to redraw cleanly per source).
    """
    layers_by_stem: dict[str, list[Path]] = defaultdict(list)
    for f in layer_files:
        layers_by_stem[f.stem].append(f)

    iterator = tqdm(
        sorted(layers_by_stem.items()),
        desc="register",
        unit="layer-group",
        disable=not show_progress,
        position=position,
        leave=leave,
    )
    for stem, files in iterator:
        iterator.set_postfix_str(f"{stem} ({len(files)} files)")
        uris = [f.resolve().as_uri() for f in files]
        # pyrefly can't see ``register`` because we accept ``dataset`` as
        # ``object`` (DatasetEntry vs the catalog-client variant — both
        # quack the same on this method).
        dataset.register(uris, layer_name=stem, on_duplicate=on_duplicate).wait()  # type: ignore[attr-defined]


def _group_files_by_source(layer_files: list[Path]) -> dict[str, list[Path]]:
    """Group ``<rrd_dir>/<DATASET>/<seq>/<layer>.rrd`` files by source dir name."""
    groups: dict[str, list[Path]] = defaultdict(list)
    for f in layer_files:
        groups[f.parent.parent.name].append(f)
    return dict(groups)


def mount_catalog(
    rrd_dir: Path,
    *,
    port: int | None = None,
    blueprint: rrb.Blueprint | None = None,
    application_id: str = "slam-evals",
    show_progress: bool = True,
) -> rr.server.Server:
    """Spin up a local catalog server with one Dataset per source benchmark.

    Source benchmarks are discovered as the first-level subdirs of ``rrd_dir``
    that contain ≥1 ``.rrd``. Each becomes a catalog Dataset named after the
    lowercased dir name (``EUROC`` → ``euroc``). All sequences from that
    source register into that Dataset; segment IDs stay
    ``f"{DATASET}__{seq}"`` (e.g. ``EUROC__MH_01_easy``).

    Use as a context manager::

        with mount_catalog(Path("data/slam-evals/rrd"), port=9987,
                           blueprint=build_blueprint()) as server:
            print(server.url())  # rerun+http://127.0.0.1:9987
            ds = server.client().get_dataset("euroc")
            df = ds.segment_table().to_pandas()

    Parameters
    ----------
    rrd_dir:
        Directory containing layer files at
        ``<rrd_dir>/<DATASET>/<seq>/<layer_name>.rrd``. Globbed recursively;
        each ``.rrd`` becomes a layer named after its filename stem.
    port:
        Pin a stable, viewer-connectable port; default picks a free random one.
    blueprint:
        Optional default blueprint to register on every Dataset. Saved once
        per Dataset to a ``.rbl`` tempfile and pointed at via
        ``DatasetEntry.register_blueprint``. The viewer picks this up for
        every segment in the Dataset. The current blueprint is source-agnostic
        (entity paths like ``/world/rig_0/cam_0/pinhole`` are universal), so
        the same one applies cleanly across all sources.
    application_id:
        Application id stamped into the saved ``.rbl``. Must match the
        ``application_id`` used at ingest time (``"slam-evals"`` by default);
        otherwise rerun won't apply the blueprint.
    show_progress:
        Render a tqdm bar over the per-layer-group ``dataset.register(...)``
        loop. Default on; turn off for non-interactive callers (tests).
    """
    rrd_dir = rrd_dir.expanduser().resolve()
    layer_files = sorted(rrd_dir.rglob("*.rrd"))
    if not layer_files:
        raise FileNotFoundError(f"no RRDs found under {rrd_dir}")

    by_source = _group_files_by_source(layer_files)
    sources = sorted(by_source)

    print(
        f"Mounting catalog from {rrd_dir} "
        f"({len(layer_files)} layer files across {len(sources)} sources: {', '.join(s.lower() for s in sources)})…",
        flush=True,
    )
    datasets: dict[str, str | PathLike[str] | Sequence[str | PathLike[str]]] = {src.lower(): [] for src in sources}
    server = rr.server.Server(datasets=datasets, port=port)
    client = server.client()

    outer = tqdm(
        sources,
        desc="sources",
        unit="source",
        disable=not show_progress,
        position=0,
    )
    for src in outer:
        outer.set_postfix_str(src.lower())
        dataset = client.get_dataset(src.lower())
        _register_layer_groups(
            dataset,
            by_source[src],
            on_duplicate=OnDuplicateSegmentLayer.ERROR,
            show_progress=show_progress,
            position=1,
            leave=False,
        )

        if blueprint is not None:
            # ``register_blueprint`` is implemented internally as
            # ``blueprint_dataset.register(uri, …)`` and needs a real URL with
            # a scheme — passing a bare ``str(rbl_path)`` raises
            # ``ValueError: Could not parse URL: relative URL without a base``.
            # ``Path.as_uri()`` gives the right ``file://…`` form.
            #
            # We use ``TemporaryDirectory`` (kept alive for the server's
            # lifetime via ``weakref.finalize``) plus an ``atexit``
            # belt-and-suspenders so the rbl tempdir is removed when the
            # server is GCed *or* when the process exits.
            tmp_dir = tempfile.TemporaryDirectory(prefix=f"{src.lower()}-")
            weakref.finalize(server, tmp_dir.cleanup)
            atexit.register(tmp_dir.cleanup)
            rbl_path = Path(tmp_dir.name) / f"{src.lower()}.rbl"
            blueprint.save(application_id, path=str(rbl_path))
            dataset.register_blueprint(rbl_path.resolve().as_uri(), src.lower(), set_default=True)

    return server


def refresh_catalog(
    rrd_dir: Path,
    *,
    catalog_url: str,
    datasets: tuple[str, ...] = (),
    layers: tuple[str, ...] = (),
    only: tuple[str, ...] = (),
    show_progress: bool = True,
) -> int:
    """Push a subset of layer files into an already-running catalog server.

    Connects to ``catalog_url`` (typically ``rerun+http://127.0.0.1:9987``)
    via ``CatalogClient`` and re-registers the matching layer files into
    each source's Dataset (one per first-level dir under ``rrd_dir``,
    lowercased) with ``OnDuplicateSegmentLayer.REPLACE`` so existing
    entries are swapped in-place. Use this to apply edits to the running
    catalog without paying the ~30-40 s cold-mount cost.

    Parameters mirror ``tools/ingest.py``'s filter flags so the same
    invocation pattern works (``--datasets``, ``--layers``, ``--only``).

    Returns the number of files registered. Zero means no files matched
    the filters; the caller should treat that as a no-op rather than an
    error so ``--datasets X --layers Y`` is safe to script.
    """
    rrd_dir = rrd_dir.expanduser().resolve()
    layer_files = _filter_layer_files(rrd_dir, datasets=datasets, layers=layers, only=only)
    if not layer_files:
        print(f"No layer files matched filters under {rrd_dir}; nothing to refresh.")
        return 0

    by_source = _group_files_by_source(layer_files)
    print(
        f"Refreshing catalog at {catalog_url} "
        f"({len(layer_files)} layer files across {len(by_source)} sources: {', '.join(s.lower() for s in sorted(by_source))})…",
        flush=True,
    )
    client = CatalogClient(catalog_url)

    outer = tqdm(
        sorted(by_source),
        desc="sources",
        unit="source",
        disable=not show_progress,
        position=0,
    )
    for src in outer:
        outer.set_postfix_str(src.lower())
        dataset = client.get_dataset(src.lower())
        _register_layer_groups(
            dataset,
            by_source[src],
            on_duplicate=OnDuplicateSegmentLayer.REPLACE,
            show_progress=show_progress,
            position=1,
            leave=False,
        )
    return len(layer_files)
