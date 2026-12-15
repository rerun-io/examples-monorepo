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
import shutil
from collections.abc import Iterable, Sequence, Set
from datetime import datetime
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
DEPTH_LAYER: str = "depth"
"""Shipped depth registered to a camera, under its pinhole (``DepthVideoStream`` or ``DepthImage``)."""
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


RUN_STAMP: str = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
"""This process's version stamp: every layer file one forced run rebuilds lands in the same ``v<stamp>/`` directory."""


DROPPED: str = ".dropped"
"""Suffix of a layer's tombstone, ``<dir>/v<stamp>/<segment>.dropped``: a rebuild that no longer has the layer (``drop_layer``)."""


def current_version(target: Path) -> Path:
    """The newest version of a layer file: ``target``, its latest ``<dir>/v<stamp>/<name>`` copy, or a newer tombstone
    (``DROPPED``); ``target`` itself (which need not exist) when there is none."""
    versions: list[Path] = sorted(
        [*target.parent.glob(f"v*/{target.name}"), *target.parent.glob(f"v*/{target.stem}{DROPPED}")], key=lambda path: path.parent.name
    )
    return versions[-1] if versions else target


def write_target(target: Path, *, force: bool, stamp: str = RUN_STAMP) -> Path:
    """Where a converter writes the layer file ``target``. A registered rrd is never rewritten in place (a live server holds
    it open, and over NFS a rewrite or a rename over it leaves the server a stale handle), so:

    * nothing written yet: ``target``;
    * written, no ``force``: its current version, which exists, so the caller skips it (``writing.should_skip``);
    * written, ``force``, or dropped since (``drop_layer``): a new version ``<dir>/v<stamp>/<name>`` beside it, which
      registration takes (``layer_files``).
    """
    current: Path = current_version(target)
    if current.suffix == DROPPED or (current.exists() and force):
        return target.parent / f"v{stamp}" / target.name
    return current if current.exists() else target


def drop_layer(target: Path, *, stamp: str = RUN_STAMP) -> None:
    """Mark the layer file ``target`` dropped by this run, if it has a written version: a tombstone in ``v<stamp>/``, so
    registration stops taking it. The registered file stays; the catalog keeps serving it until the layer is removed there."""
    current: Path = current_version(target)
    if current.suffix == ".rrd" and current.exists():
        tombstone: Path = target.parent / f"v{stamp}" / f"{target.stem}{DROPPED}"
        tombstone.parent.mkdir(parents=True, exist_ok=True)
        tombstone.touch()


UNSCOPED_STEMS: dict[str, str] = {"gsi-robocap": "ep_*"}
"""Datasets whose files carry the source's own recording ids (``SequenceIdentity(scoped=False)``, no ``<dataset>__``
prefix), and the glob of their stems: GSI RoboCap-10k's ``ep_<id>`` (``gsi_robocap.episode_identity``)."""


def layer_files(layer_dir: Path, name: str) -> list[Path]:
    """Dataset ``name``'s rrds in one layer directory (``*``: every dataset's), one per segment (by stem), in segment order.

    A registered rrd is never rewritten in place (a live server holds it open, and over NFS a rewrite leaves it a stale
    handle), so a rebuild writes ``<layer_dir>/v<stamp>/<segment>.rrd`` beside it; the newest version wins, and a newer
    tombstone (``drop_layer``) leaves the segment out.
    """
    # One listing for the whole directory, not one per segment (``current_version``): a large layer has thousands of files.
    # A version beats the plain file; within one version directory the tombstone, listed last, beats the rrd.
    stems: list[str] = ["*__*", *UNSCOPED_STEMS.values()] if name == "*" else [UNSCOPED_STEMS.get(name, f"{name}__*")]
    newest: dict[str, tuple[str, Path]] = {path.stem: ("", path) for stem in stems for path in layer_dir.glob(f"{stem}.rrd")}
    for stem in stems:
        for pattern in (f"v*/{stem}.rrd", f"v*/{stem}{DROPPED}"):
            for path in layer_dir.glob(pattern):
                if path.stem not in newest or path.parent.name >= newest[path.stem][0]:
                    newest[path.stem] = (path.parent.name, path)
    return [path for _, (_, path) in sorted(newest.items()) if path.suffix == ".rrd"]


def rebuild_target(layer_dir: Path, segment: str, *, force: bool, stamp: str = RUN_STAMP, registered: Set[Path] = frozenset()) -> Path | None:
    """Where a derived layer's file for ``segment`` goes: the plain ``<layer_dir>/<segment>.rrd`` the first time, ``None``
    once one exists, and with ``force`` a new version ``<layer_dir>/v<stamp>/<segment>.rrd`` (``layer_files`` takes it).
    ``registered`` holds resolved paths (``writing.registered_paths``).

    Raises:
        ValueError: If that path is one a catalog has registered (``registered``; a registered file deleted by hand, say).
    """
    target: Path = write_target(layer_dir / f"{segment}.rrd", force=force, stamp=stamp)
    if target.exists():
        return None
    if target.resolve() in registered:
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


def unlink_raw(path: Path, *, root: Path) -> Path:
    """Delete one raw file below ``root`` without pruning parent directories; return its resolved path.

    Raises:
        ValueError: ``path`` is not below ``root``.
    """
    base: Path = root.resolve()
    real: Path = path.resolve()  # unlink the resolved file only, so no symlink leads the deletion outside
    if not real.is_relative_to(base) or real == base:
        raise ValueError(f"raw file {path} is outside the raw root {root}")
    real.unlink(missing_ok=True)
    return real


def check_confined(path: Path, *, root: Path) -> None:
    """Reject symlinks along ``root``..``path`` or a path escaping/equal to ``root``."""
    if root.is_symlink():
        raise ValueError(f"refusing symlink root {root}")
    cur: Path = path
    while cur != root and cur != cur.parent:
        if cur.is_symlink():
            raise ValueError(f"refusing symlink {cur}")
        cur = cur.parent
    base, real = root.resolve(), path.resolve()
    if not real.is_relative_to(base) or real == base:
        raise ValueError(f"path {path} is outside {root}")


def prune_raw_parents(path: Path, *, root: Path) -> None:
    base, parent = root.resolve(), path.parent.resolve()
    while parent != base and parent.is_relative_to(base) and parent.is_dir() and not any(parent.iterdir()):
        parent.rmdir()
        parent = parent.parent


def remove_raw_tree(directory: Path, *, root: Path) -> Path:
    """Delete one raw directory below ``root`` and everything in it in one call; return it.

    Raises:
        ValueError: ``directory`` is ``root``, outside it, or reached through a symlink (``check_confined``).
    """
    check_confined(directory, root=root)
    shutil.rmtree(directory)
    return directory


def remove_raw(path: Path, *, root: Path) -> None:
    """Delete one raw file below ``root`` and every directory that leaves empty up to ``root``.

    Raises:
        ValueError: ``path`` is not below ``root``.
    """
    prune_raw_parents(unlink_raw(path, root=root), root=root)
