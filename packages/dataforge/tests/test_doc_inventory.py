"""Every dataset doc's raw inventory: its table, its coverage of the pinned raw file types, and the overview counts."""

import re
from pathlib import Path
from zipfile import ZipFile

import pytest

from dataforge.doc_inventory import (
    NOT_DATASET_DOCS,
    InventoryRow,
    collect_raw_types,
    logged_count,
    overview_counts,
    raw_type,
    read_inventory,
    uncovered,
)

DOCS: Path = Path(__file__).parent.parent / "docs"
RAW_TYPES: Path = Path(__file__).parent / "fixtures" / "raw_types"
DATASET_DOCS: list[Path] = sorted(path for path in DOCS.glob("*.md") if path.name not in NOT_DATASET_DOCS)

ICON: str = '<img src="media/icons/view_2d.svg" width="14" alt="">'
SAMPLE: str = f"""# Sample

## Raw inventory

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `<serial>/color_*.jpg` | 30 Hz | base | {ICON} `VideoStream` | `/world/rig_00/cam_00/pinhole/video` |
| ⚠️ | `calibration/extrinsics/*.yaml` | static | base | {ICON} `Transform3D` | `tag_1` only |
| ❌ | `models/<id>/cleaned_mesh_{{10000,2000}}.obj` | static | — | — | Untextured copies |

## Clocks
"""


def test_read_inventory_parses_rows() -> None:
    rows: list[InventoryRow] = read_inventory(SAMPLE)
    assert [row.status for row in rows] == ["✅", "⚠️", "❌"]
    assert rows[0].shipped == "`<serial>/color_*.jpg`"
    assert rows[0].archetype == f"{ICON} `VideoStream`"
    assert rows[2].logged_as == "Untextured copies"


def test_read_inventory_rejects_missing_section_and_old_header() -> None:
    with pytest.raises(ValueError, match="Raw inventory"):
        read_inventory("# Doc\n\n## Clocks\n")
    old: str = "## Raw inventory\n\n| Shipped file or stream | Rate / clock | Layer | Entity |\n| --- | --- | --- | --- |\n| `a` | b | c | d |\n"
    with pytest.raises(ValueError, match="header"):
        read_inventory(old)


def test_read_inventory_rejects_unknown_status_and_bare_logged_archetype() -> None:
    with pytest.raises(ValueError, match="status"):
        read_inventory(SAMPLE.replace("| ✅ |", "| yes |"))
    with pytest.raises(ValueError, match="archetype"):
        read_inventory(SAMPLE.replace(f"{ICON} `VideoStream`", "—"))


def test_raw_type_keeps_the_parent_and_masks_numbers_and_hashes() -> None:
    assert raw_type("subject_1/20231025_165502/105322251564/color_000123.jpg") == "*/color_*.jpg"
    assert raw_type("cam0/data.csv") == "cam*/data.csv"
    assert raw_type("takes/3f1c9e2a-7b44-4c1e-9a0b-1234567890ab/take.json") == "*/take.json"
    assert raw_type("subject_1.zip") == "subject_*.zip"


def test_uncovered_matches_shipped_patterns() -> None:
    rows: list[InventoryRow] = read_inventory(SAMPLE)
    types: set[str] = {"*/color_*.jpg", "extrinsics/*.yaml", "*/cleaned_mesh_*.obj", "*/depth_*.png"}
    assert uncovered(types, rows) == ["*/depth_*.png"]


def test_collect_raw_types_reads_zip_members(tmp_path: Path) -> None:
    (tmp_path / "seq_0001").mkdir()
    (tmp_path / "seq_0001" / "meta.yaml").write_text("a: 1\n")
    with ZipFile(tmp_path / "labels.zip", "w") as archive:
        archive.writestr("labels/seq/cam0/label_000001.npz", b"")
        archive.writestr("__MACOSX/labels/._x", b"")
    assert collect_raw_types([tmp_path]) == {"seq_*/meta.yaml", "labels.zip", "cam*/label_*.npz"}


def test_collect_raw_types_skips_licence_files(tmp_path: Path) -> None:
    for name in ("LICENSE", "license.txt", "data.csv"):
        (tmp_path / name).write_text("x")
    assert collect_raw_types([tmp_path]) == {"data.csv"}


def test_collect_raw_types_skips_download_bookkeeping_in_hidden_directories(tmp_path: Path) -> None:
    """huggingface_hub keeps .cache/huggingface/**/*.lock and *.metadata beside a local_dir download; dataforge stages in dot-dirs."""
    (tmp_path / ".cache/huggingface/download").mkdir(parents=True)
    (tmp_path / ".cache/huggingface/download/labels.zip.lock").write_text("")
    (tmp_path / ".dataforge-staging").mkdir()
    (tmp_path / ".dataforge-staging/subject_1.zip.part").write_text("")
    (tmp_path / "data.csv").write_text("x")
    (tmp_path / "._.DS_Store").write_text("")  # macOS AppleDouble residue, as EuRoC's room zips ship it
    assert collect_raw_types([tmp_path]) == {"data.csv"}


def test_collect_raw_types_rejects_a_missing_root_or_an_empty_tree(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        collect_raw_types([tmp_path / "missing"])
    with pytest.raises(ValueError, match="no raw files"):
        collect_raw_types([tmp_path])


def test_logged_count_counts_every_row_that_is_not_missing() -> None:
    assert logged_count(read_inventory(SAMPLE)) == (2, 3)


@pytest.mark.parametrize("doc", DATASET_DOCS, ids=lambda path: path.stem)
def test_dataset_doc_has_an_inventory_with_archetypes(doc: Path) -> None:
    rows: list[InventoryRow] = read_inventory(doc.read_text())
    assert rows, f"{doc.name}: the raw inventory is empty"
    assert "**Archetype check:**" in doc.read_text(), f"{doc.name}: no Archetype check line"


@pytest.mark.parametrize("doc", DATASET_DOCS, ids=lambda path: path.stem)
def test_dataset_doc_shows_its_still_above_the_first_section(doc: Path) -> None:
    top: str = doc.read_text().split("\n## ", 1)[0]
    still: re.Match[str] | None = re.search(r"!\[[^\]]+\]\((media/datasets/[\w-]+\.webp)\)", top)
    assert still is not None, f"{doc.name}: no still above the first section"
    assert (DOCS / still.group(1)).is_file(), f"{doc.name}: {still.group(1)} is missing"


def test_overview_shows_a_still_per_dataset() -> None:
    overview: str = (DOCS / "datasets.md").read_text()
    stills: list[str] = re.findall(r"!\[[^\]]+\]\((media/datasets/[\w-]+\.webp)\)", overview)
    assert len(stills) == len(DATASET_DOCS)
    assert all((DOCS / still).is_file() for still in stills)


@pytest.mark.parametrize("pinned", sorted(RAW_TYPES.glob("*.txt")), ids=lambda path: path.stem)
def test_doc_inventory_covers_every_pinned_raw_type(pinned: Path) -> None:
    types: set[str] = {line for line in pinned.read_text().splitlines() if line and not line.startswith("#")}
    assert types, f"{pinned.name}: no pinned types"
    rows: list[InventoryRow] = read_inventory((DOCS / f"{pinned.stem}.md").read_text())
    assert uncovered(types, rows) == [], f"{pinned.stem}.md: raw file types missing from the inventory"


def test_overview_counts_match_the_docs() -> None:
    counts: dict[str, str] = overview_counts((DOCS / "datasets.md").read_text())
    assert sorted(counts) == [path.name for path in DATASET_DOCS]
    for name, cell in counts.items():
        logged, total = logged_count(read_inventory((DOCS / name).read_text()))
        assert cell == f"{logged} of {total}", f"datasets.md row for {name}"
