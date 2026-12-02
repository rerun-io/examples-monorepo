"""On-disk layout: layer-major rrd tree plus raw-download tree. Layout only, stdlib-only.

Layout (relative to the overridable roots; defaults are package-local because
pixi tasks run with ``cwd = packages/dataforge``):

    data/raw/<dataset>/...            upstream layout, untouched
    data/dataforge/rrd/<layer>/<recording_id>.rrd   layer declared by the dataset
    data/dataforge/rrd/blueprints/<name>[-table]-<stamp>.rbl   rewritten by every register run
    data/dataforge/rrd/sidecars/<recording_id>/<name>   small inputs a derived layer rebuilds from
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence, Set
from pathlib import Path

from dataforge.identity import SequenceIdentity

BASE_LAYER: str = "base"
"""Sensor layer: the recording every dataset emits; the first path component under ``output_root()``."""

GT_LAYER: str = "gt"
"""Ground-truth trajectory layer; sibling of base (same recording ids, own directory)."""

SENSOR_METADATA_LAYER: str = "sensor_metadata"
"""Static calibration backfill; sibling of base, separate from original measurements."""

HAND_POSE_LAYER: str = "hand_pose"
"""Measured hand annotations."""
CAPTIONS_LAYER: str = "captions"
"""Scene instructions and captions."""

OBJECT_POSE_LAYER: str = "object_pose"
"""Tracked rigid object poses and geometric census."""
OBJECT_MESH_LAYER: str = "object_mesh"
"""Static object-frame geometry of the tracked objects."""
HAND_MESH_LAYER: str = "hand_mesh"
"""Derived skinned world-frame hand geometry."""
BODY_POSE_LAYER: str = "body_pose"
"""Shipped body-model fits and their joints."""
BODY_MESH_LAYER: str = "body_mesh"
"""Derived skinned world-frame body geometry."""

ACTIONS_LAYER: str = "actions"
"""Action labels active at each boundary, one track per annotation granularity."""

PROJECTIONS_LAYER: str = "projections"
"""Derived 2D: 3D keypoints projected through each camera's full lens model."""
MASKS_LAYER: str = "masks"
"""Shipped per-person segmentation masks, one image per camera and frame."""
MARKERS_LAYER: str = "markers"
"""Shipped motion-capture marker positions."""
CONTACTS_LAYER: str = "contacts"
"""Shipped per-vertex contact of each person: with the floor and with the other person."""
VISIBILITY_LAYER: str = "visibility"
"""Shipped per-vertex visibility of each person in each camera."""

LAYERS: tuple[str, ...] = (BASE_LAYER, GT_LAYER, SENSOR_METADATA_LAYER)
"""Common layers; register and view use each dataset's own layer declaration."""


ENVIRONMENT: tuple[str, ...] = ("DATAFORGE_OUTPUT_ROOT", "DATAFORGE_RAW_ROOT")
"""The environment variables these paths read."""


def output_root() -> Path:
    """Root of the converted rrd tree; override with ``DATAFORGE_OUTPUT_ROOT``."""
    return Path(os.environ.get("DATAFORGE_OUTPUT_ROOT", "data/dataforge/rrd"))


def work_root() -> Path:
    """Scratch space for intermediate clips, beside the rrd tree so it shares its disk."""
    return output_root() / "work"


def raw_root() -> Path:
    """Root of raw dataset downloads; override with ``DATAFORGE_RAW_ROOT``."""
    return Path(os.environ.get("DATAFORGE_RAW_ROOT", "data/raw"))


NAS_ROOT: Path = Path("/mnt/nas")
"""Shared network storage: raw corpora may live there, conversion output and scratch never do."""

NAS_RAW_ROOTS: tuple[Path, ...] = (Path("/mnt/nas/datasets"), Path("/mnt/nas/personal"))
"""Raw NAS shares protected from conversion output and scratch writes."""


def rrd_path(root: Path, *, layer: str, identity: SequenceIdentity) -> Path:
    """Layer-major rrd location: ``<root>/<layer>/<recording_id>.rrd``."""
    return root / layer / f"{identity.recording_id}.rrd"


def layer_targets(identity: SequenceIdentity, layers: Sequence[str], *, frame_limit: int | None) -> dict[str, Path]:
    """Destinations of ``layers`` for one sequence, in ``layers`` order.

    A conversion limited to the first ``frame_limit`` frames lands in its own tree,
    ``output_root()/preview-first<N>/``, so a preview never overwrites or skips a
    full conversion. This is the one place ``frame_limit`` is validated.
    """
    if frame_limit is not None and frame_limit < 1:
        raise ValueError(f"frame_limit must be positive, got {frame_limit}")
    root: Path = output_root() if frame_limit is None else output_root() / f"preview-first{frame_limit}"
    return {layer: rrd_path(root, layer=layer, identity=identity) for layer in layers}


def layer_files(layer_dir: Path, name: str) -> list[Path]:
    """Dataset ``name``'s rrds in one layer directory (``*``: every dataset's), one per segment (by stem), in segment order.

    A registered rrd is never rewritten in place (a live server holds it open, and over NFS a rewrite leaves it a stale
    handle), so a rebuild writes ``<layer_dir>/v<stamp>/<segment>.rrd`` beside it; the newest version wins.
    """
    newest: dict[str, Path] = {path.stem: path for path in sorted(layer_dir.glob(f"{name}__*.rrd"))}
    for path in sorted(layer_dir.glob(f"v*/{name}__*.rrd"), key=lambda path: path.parent.name):
        newest[path.stem] = path
    return [newest[stem] for stem in sorted(newest)]


def rebuild_target(layer_dir: Path, segment: str, *, force: bool, stamp: str, registered: Set[Path] = frozenset()) -> Path | None:
    """Where a derived layer's file for ``segment`` goes: the plain ``<layer_dir>/<segment>.rrd`` the first time, ``None``
    once one exists, and with ``force`` a new version ``<layer_dir>/v<stamp>/<segment>.rrd`` (``layer_files`` takes it).

    Raises:
        ValueError: If that path is one a catalog has registered (``registered``; a registered file deleted by hand, say).
    """
    current: bool = any(path.stem == segment for path in layer_files(layer_dir, segment.split("__")[0]))
    if current and not force:
        return None
    target: Path = layer_dir / f"v{stamp}" / f"{segment}.rrd" if current else layer_dir / f"{segment}.rrd"
    if target.resolve() in {path.resolve() for path in registered}:
        raise ValueError(f"refusing to write {target}: a catalog has registered it, and a registered rrd is never rewritten")
    return target


def require_outside(destinations: Iterable[Path], *, roots: Iterable[Path]) -> None:
    """Refuse writes that resolve beneath a protected root, including symlinks."""
    protected: list[Path] = [root.resolve() for root in roots]
    for destination in destinations:
        target: Path = destination.resolve()
        for root in protected:
            if target.is_relative_to(root):
                raise ValueError(f"refusing to write beneath protected input {root}: {destination}")


def blueprint_path(root: Path, name: str, *, stamp: str, segment_table: bool = False) -> Path:
    """Blueprint location: ``<root>/blueprints/<name>[-table]-<stamp>.rbl``; every register run stamps new files."""
    return root / "blueprints" / f"{name}{'-table' if segment_table else ''}-{stamp}.rbl"


def asset_path(root: Path, asset_id: str, *, stamp: str) -> Path:
    """Catalog asset location: ``<root>/assets/<asset_id>-<stamp>.rrd``; a registered file is never rewritten in place."""
    return root / "assets" / f"{asset_id}-{stamp}.rrd"


SIDECAR_DIR: str = "sidecars"
"""Directory holding the small per-sequence inputs a derived layer rebuilds from.

Not a layer: nothing here is registered, and a viewer never opens it. It is what
lets the layer rule hold — the bulk source is deleted once base is published, so
whatever a derived layer still needs (a ground-truth csv, a calibration) has to
be small enough to keep and has to survive beside the rrds rather than in a
scratch directory the next run may wipe.
"""


def sidecar_path(root: Path, identity: SequenceIdentity, name: str) -> Path:
    """Sidecar location: ``<root>/sidecars/<recording_id>/<name>``.

    Keyed by recording id, not layer, because one sequence's sidecars serve every
    derived layer of it; a per-sequence directory then keeps a corpus's worth of
    them out of one flat listing.
    """
    return root / SIDECAR_DIR / identity.recording_id / name


def remove_raw(path: Path, *, root: Path) -> None:
    """Delete one raw file below ``root`` and every directory that leaves empty, up to but never ``root`` itself.

    Raises:
        ValueError: ``path`` is not below ``root``.
    """
    base: Path = root.resolve()
    real: Path = path.resolve()  # unlink and prune the resolved file only, so no symlink leads the deletion outside
    if not real.is_relative_to(base) or real == base:
        raise ValueError(f"raw file {path} is outside the raw root {root}")
    real.unlink(missing_ok=True)
    parent: Path = real.parent
    while parent != base and parent.is_dir() and not any(parent.iterdir()):
        parent.rmdir()
        parent = parent.parent
