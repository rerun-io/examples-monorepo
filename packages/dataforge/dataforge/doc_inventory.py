"""The "Raw inventory" table of a dataset doc, and the checks that it lists every raw file type the source ships.

A raw file type is a shipped path reduced to its parent directory and file name, with
numbers and hashes masked: ``subject_1/<seq>/105322251564/color_000123.jpg`` becomes
``*/color_*.jpg``. ``collect_raw_types`` reads them from a raw tree, including the members
of its zip and tar archives; the dev tool pins the result under ``tests/fixtures/raw_types``,
and a test checks that each doc's inventory names every pinned type.

The check works on file types, not on streams: one doc pattern such as ``<serial>/color_*.jpg``
covers every raw type it matches, so a pattern that is too wide can cover a stream the table
does not describe. Name each stream's own directory where two streams share a file name.
"""

import re
import tarfile
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from typing import Literal, TypeAlias, cast
from zipfile import ZipFile, is_zipfile

Status: TypeAlias = Literal["✅", "⚠️", "❌"]
STATUSES: tuple[Status, ...] = ("✅", "⚠️", "❌")
HEADER: tuple[str, ...] = ("", "Shipped file or stream", "Rate", "Layer", "Archetype", "Logged as, or why not")
TAR_SUFFIXES: tuple[str, ...] = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")
NOT_DATASET_DOCS: frozenset[str] = frozenset({"dataset-doc-template.md", "datasets.md", "gsi-six-view.md"})
"""Docs without a dataset inventory: the template, the overview, and the GSI six-view doc, which its own PR removes."""
IGNORED_NAMES: frozenset[str] = frozenset({"__MACOSX", ".DS_Store"})
"""Archive tool residue, not shipped data."""


@dataclass(frozen=True, slots=True)
class InventoryRow:
    """One shipped file or stream, as the doc's inventory table states it."""

    status: Status
    """✅ logged, ⚠️ partly logged, ❌ shipped but not logged."""
    shipped: str
    """The shipped file or stream, with its paths in backticks."""
    rate: str
    """Native rate, or ``static``."""
    layer: str
    """The layer that logs it, or ``—``."""
    archetype: str
    """The Rerun archetype, with its view icon; for ❌ rows the one it would use, in italics, or ``—``."""
    logged_as: str
    """The entity path, or why it is not logged."""


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def read_inventory(markdown: str) -> list[InventoryRow]:
    """Rows of every inventory table in the doc's ``## Raw inventory`` section.

    Raises:
        ValueError: the section, a table, a header, a status or a logged row's archetype is missing or malformed.
    """
    match: re.Match[str] | None = re.search(r"^## Raw inventory\n(.*?)(?=^## |\Z)", markdown, flags=re.MULTILINE | re.DOTALL)
    if match is None:
        raise ValueError("no '## Raw inventory' section")
    lines: list[str] = match.group(1).splitlines()
    rows: list[InventoryRow] = []
    tables: int = 0
    for index, line in enumerate(lines):
        if not line.startswith("|") or (index > 0 and lines[index - 1].startswith("|")):
            continue
        tables += 1
        header: list[str] = _cells(line)
        if tuple(header) != HEADER:
            raise ValueError(f"inventory table header {header}, expected {list(HEADER)}")
        for row_line in lines[index + 2 :]:
            if not row_line.startswith("|"):
                break
            cells: list[str] = _cells(row_line)
            if len(cells) != len(HEADER):
                raise ValueError(f"inventory row has {len(cells)} cells, expected {len(HEADER)}: {row_line}")
            if cells[0] not in STATUSES:
                raise ValueError(f"inventory row status {cells[0]!r} is not one of {STATUSES}: {row_line}")
            if cells[0] != "❌" and "`" not in cells[4]:
                raise ValueError(f"logged inventory row has no archetype: {row_line}")
            rows.append(InventoryRow(cast(Status, cells[0]), *cells[1:]))
    if tables == 0:
        raise ValueError("the '## Raw inventory' section has no table")
    return rows


def _mask(name: str) -> str:
    hashed: str = re.sub(r"[0-9a-fA-F][0-9a-fA-F-]{7,}[0-9a-fA-F]", lambda m: "*" if re.search(r"\d", m.group()) else m.group(), name)
    return re.sub(r"\*+", "*", re.sub(r"\d+", "*", hashed))


def raw_type(path: str) -> str:
    """``<parent>/<name>`` of a shipped path, numbers and hashes masked to ``*``; just ``<name>`` at the root."""
    parts: tuple[str, ...] = PurePosixPath(path).parts[-2:]
    return "/".join(_mask(part) for part in parts)


def _patterns(row: InventoryRow) -> list[str]:
    """Glob patterns of the paths in backticks in a row's shipped cell: ``{a,b}`` lists expanded, ``<...>`` placeholders, numbers and hashes masked like ``raw_type``."""
    patterns: list[str] = []
    for span in re.findall(r"`([^`]+)`", row.shipped):
        for token in re.split(r"[\s,+:]+(?![^{]*\})", span):
            braced: re.Match[str] | None = re.search(r"\{([^}]*)\}", token)
            variants: list[str] = (
                [token[: braced.start()] + option + token[braced.end() :] for option in braced.group(1).split(",")] if braced else [token]
            )
            for variant in variants:
                parts: tuple[str, ...] = PurePosixPath(re.sub(r"<[^>]*>", "*", variant)).parts[-2:]
                if parts:
                    patterns.append("/".join(_mask(part) for part in parts))
    return patterns


def uncovered(types: Iterable[str], rows: Iterable[InventoryRow]) -> list[str]:
    """Raw file types that no shipped pattern matches, sorted.

    A pattern with a directory matches the whole ``<parent>/<name>`` type; a bare file
    name matches the type's name alone.
    """
    patterns: list[str] = [pattern for row in rows for pattern in _patterns(row)]
    return sorted(
        kind for kind in set(types) if not any(fnmatchcase(kind if "/" in pattern else kind.rsplit("/", 1)[-1], pattern) for pattern in patterns)
    )


def _shipped(name: str) -> bool:
    """False for archive residue (``__MACOSX``, ``.DS_Store``, AppleDouble ``._*``), for download bookkeeping in hidden directories (huggingface_hub's ``.cache``, dataforge's
    staging) and for licence files, which the inventories leave out."""
    parts: tuple[str, ...] = PurePosixPath(name).parts
    hidden: bool = any(part.startswith(".") for part in parts[:-1])
    return not hidden and not parts[-1].startswith("._") and IGNORED_NAMES.isdisjoint(parts) and PurePosixPath(name).stem.lower() not in ("license", "licence")


def collect_raw_types(roots: Iterable[Path]) -> set[str]:
    """Raw file types under each root (a directory or one file), plus the members of every zip and tar archive.

    Raises:
        ValueError: a root does not exist, or the roots hold no raw files.
    """
    types: set[str] = set()
    for root in roots:
        if not root.exists():
            raise ValueError(f"{root} does not exist")
        files: Iterable[Path] = [root] if root.is_file() else (path for path in root.rglob("*") if path.is_file())
        for file in files:
            names: list[str] = [file.relative_to(root.parent if root.is_file() else root).as_posix()]
            if file.suffix == ".zip" and is_zipfile(file):
                with ZipFile(file) as archive:
                    names.extend(name for name in archive.namelist() if not name.endswith("/"))
            elif file.name.endswith(TAR_SUFFIXES) and tarfile.is_tarfile(file):
                with tarfile.open(file) as archive:
                    names.extend(member.name for member in archive if member.isfile())
            types.update(raw_type(name) for name in names if _shipped(name))
    if not types:
        raise ValueError("no raw files under the roots")
    return types


def logged_count(rows: Iterable[InventoryRow]) -> tuple[int, int]:
    """(rows logged in full or in part, all rows)."""
    statuses: list[Status] = [row.status for row in rows]
    return sum(status != "❌" for status in statuses), len(statuses)


def overview_counts(markdown: str) -> dict[str, str]:
    """The overview table's "Shipped streams logged" cell, keyed by the dataset doc its first cell links to."""
    counts: dict[str, str] = {}
    for line in markdown.splitlines():
        link: re.Match[str] | None = re.match(r"\| \[[^\]]+\]\(([\w.-]+\.md)#raw-inventory\) \|", line)
        if link is not None:
            counts[link.group(1)] = _cells(line)[-1]
    return counts
