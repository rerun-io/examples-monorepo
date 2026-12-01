"""Pin a dataset's raw file types for the doc inventory test, or print the overview counts of every doc."""

from dataclasses import dataclass
from pathlib import Path

from dataforge.doc_inventory import collect_raw_types, logged_count, read_inventory

DOCS: Path = Path(__file__).parents[2] / "docs"
RAW_TYPES: Path = Path(__file__).parents[2] / "tests" / "fixtures" / "raw_types"


@dataclass(frozen=True, slots=True)
class Pin:
    """Write ``tests/fixtures/raw_types/<doc>.txt`` from a raw tree, and print the types the doc does not name."""

    doc: str
    """Dataset doc stem, e.g. ``hocap``."""
    roots: tuple[Path, ...]
    """Raw directories or archives; zip and tar members are read too."""
    source: str
    """One line on what was read, without machine paths, e.g. ``the 13 release zips``."""


@dataclass(frozen=True, slots=True)
class Counts:
    """Print each doc's "N of M" shipped streams logged, for the datasets.md overview."""


def main(config: Pin | Counts) -> None:
    if isinstance(config, Counts):
        for doc in sorted(DOCS.glob("*.md")):
            if doc.name not in ("dataset-doc-template.md", "datasets.md"):
                logged, total = logged_count(read_inventory(doc.read_text()))
                print(f"{doc.name}: {logged} of {total}")
        return
    types: list[str] = sorted(collect_raw_types(config.roots))
    out: Path = RAW_TYPES / f"{config.doc}.txt"
    out.write_text(f"# Raw file types of {config.doc}, read from {config.source} (tools/dev/doc_inventory.py pin).\n" + "\n".join(types) + "\n")
    print(f"{out}: {len(types)} types")
