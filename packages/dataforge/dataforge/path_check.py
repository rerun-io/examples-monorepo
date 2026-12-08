"""Entity-path check: a segment's layer files against the exoego:v2 rules (``packages/simplecv/docs/exoego_schema.md``).

Reads only the ``.rrd`` files (their schemas), never a catalog, so it can run over a whole smoke tree.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

import rerun.chunk as rc

from dataforge import paths
from dataforge.paths import BASE_LAYER

Rule: TypeAlias = Literal["top", "world", "pad", "writer", "root", "props", "cam", "pinhole", "video", "rig"]

TOP_LEVEL: re.Pattern[str] = re.compile(r"^/($|task($|/)|frames($|/)|world($|/)|preview($|/))")
"""§3: everything sits under /, /task, /frames, /world, or /preview (the §16 preview layer)."""
WORLD_CHILD: re.Pattern[str] = re.compile(r"^/world/(rig_\d+|gt|pred|runs)(/|$)")
"""§3: /world holds the rigs, ground truth, predictions and run paths."""
INDEXED: re.Pattern[str] = re.compile(r"(?:^|/)(?:rig|cam|imu|mag|audio|person)_(\d+)(?=/|$)")
PINHOLE: re.Pattern[str] = re.compile(r"^/world/rig_\d+/cam_\d+/pinhole(?=/|$)")
"""A camera's pinhole node; anything under it (video, keypoints, depth) needs the node's static Pinhole, unless the camera states its calibration source.
Any static Pinhole component counts (a focus-breathing camera logs only ``image_plane_distance`` static and K with the resolution per frame, §6.2)."""
CALIBRATION_SOURCE: str = "calibration_source"
"""Camera-node AnyValue naming where its calibration came from; its presence excuses a missing Pinhole (§6.2: calibrated cameras only)."""
RIG_PREFIX: re.Pattern[str] = re.compile(r"^/world/rig_\d+(?=/|$)")
"""Any entity under a rig (a camera, a sensor) makes the rig exist, so it needs its schema_version."""
VIDEO: re.Pattern[str] = re.compile(r"^(/world/rig_\d+/cam_\d+/pinhole/video|/preview/.*)$")
PROPERTIES: str = "/__properties"
NOT_LAYERS: frozenset[str] = frozenset({"work", "blueprints", "sidecars", "timing"})
"""Directories of an output root that hold no layer files."""


@dataclass(frozen=True, slots=True)
class Violation:
    """One broken rule in one segment."""

    rule: Rule
    """Which rule (see ``Rule``)."""
    detail: str
    """The entity, layer or column that breaks it."""


@dataclass(frozen=True, slots=True)
class Column:
    """One component column of one layer file."""

    layer: str
    """Layer that wrote it."""
    entity: str
    """Entity path."""
    archetype: str
    """Archetype name without the ``rerun.archetypes.`` prefix; empty for a bare component (AnyValues)."""
    component: str
    """Component name (``Transform3D:translation``, ``schema_version``)."""
    static: bool
    """Logged static."""


def layer_columns(layer: str, path: Path) -> list[Column]:
    """Every component column of one layer file, properties included."""
    return [
        Column(layer, c.entity_path, (c.archetype or "").rsplit(".", 1)[-1], c.component, bool(c.is_static))
        for c in rc.RrdReader(path).store().schema().component_columns()
    ]


def check_segment(layers: Mapping[str, Path]) -> list[Violation]:
    """Check one segment, given its layer files (layer name -> ``.rrd``), against the exoego:v2 rules."""
    columns: list[Column] = [column for layer, path in layers.items() for column in layer_columns(layer, path)]
    violations: list[Violation] = []
    entities: dict[str, list[Column]] = defaultdict(list)
    writers: dict[tuple[str, str], set[str]] = defaultdict(set)
    groups: dict[str, set[str]] = {layer: set() for layer in layers}
    for column in columns:
        if column.entity.startswith(PROPERTIES):
            group: str = column.entity.removeprefix(PROPERTIES).strip("/")
            if group:
                groups[column.layer].add(group)
            continue
        entities[column.entity].append(column)
        writers[column.entity, column.component].add(column.layer)
    for pinhole in sorted({m.group(0) for e in entities if (m := PINHOLE.match(e))}):
        camera: str = pinhole.removesuffix("/pinhole")
        if not any(c.archetype == "Transform3D" and c.static for c in entities.get(camera, [])):
            violations.append(Violation("cam", f"{camera} has no static Transform3D (rig_T_cam)"))
        stated: bool = any(c.component == CALIBRATION_SOURCE for c in entities.get(camera, []))
        if not stated and not any(c.archetype == "Pinhole" and c.static for c in entities.get(pinhole, [])):
            violations.append(Violation("pinhole", f"{pinhole} has no static Pinhole"))
        # A calibrated camera projects: it needs K as well as a size, static or per frame (§6.2).
        logged: set[str] = {c.component for c in entities.get(pinhole, []) if c.archetype == "Pinhole"}
        if not stated and logged and (missing := sorted({"Pinhole:image_from_camera", "Pinhole:resolution"} - logged)):
            violations.append(Violation("pinhole", f"{pinhole} has no {', '.join(missing)}"))
    for entity, entity_columns in sorted(entities.items()):
        if not TOP_LEVEL.match(entity):
            violations.append(Violation("top", entity))
        elif entity.startswith("/world/") and not WORLD_CHILD.match(entity):
            violations.append(Violation("world", entity))
        if any(len(index) != 2 for index in INDEXED.findall(entity)):
            violations.append(Violation("pad", entity))
        if entity == "/" and {c.layer for c in entity_columns} - {BASE_LAYER}:
            violations.append(Violation("root", f"/ written by {sorted({c.layer for c in entity_columns} - {BASE_LAYER})}"))
        if any(c.archetype == "VideoStream" for c in entity_columns) and not VIDEO.match(entity):
            violations.append(Violation("video", entity))
    for entity in sorted({m.group(0) for e in entities if (m := RIG_PREFIX.match(e))}):
        if not any(c.component == "schema_version" and c.static for c in entities.get(entity, [])):
            violations.append(Violation("rig", f"{entity} has no static schema_version"))
    for (entity, component), layer_names in sorted(writers.items()):
        if len(layer_names) > 1:
            violations.append(Violation("writer", f"{entity}:{component} written by {sorted(layer_names)}"))
    for layer, layer_groups in sorted(groups.items()):
        if layer != BASE_LAYER and (not layer_groups or layer_groups - {layer, f"run_{layer}"}):
            violations.append(Violation("props", f"{layer} carries {sorted(layer_groups)}, expected {layer} and/or run_{layer}"))
    return violations


def segment_layers(root: Path) -> dict[str, dict[str, Path]]:
    """Group a dataset output root's layer files by segment: ``<root>/<layer>/<segment>.rrd`` -> {segment: {layer: path}};
    a rebuilt layer's newest ``<layer>/v<stamp>/`` version, the file ``dataforge-register`` registers (``paths.layer_files``)."""
    segments: dict[str, dict[str, Path]] = defaultdict(dict)
    for layer_dir in sorted(path for path in root.iterdir() if path.is_dir() and path.name not in NOT_LAYERS):
        for path in paths.layer_files(layer_dir, "*"):
            segments[path.stem][layer_dir.name] = path
    return dict(segments)
