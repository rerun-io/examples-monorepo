"""Size tiers: the one selection rule every dataset's smoke, small and budget tiers go through."""

from __future__ import annotations

import random
from pathlib import Path

import pytest


def listing() -> list:
    from dataforge.datasets.base import RemoteSequence

    return [
        *(RemoteSequence(f"a{i}", 1_000_000_000 + i, (), group="a") for i in range(40)),
        *(RemoteSequence(f"b{i}", 2_000_000_000 + i, (), group="b") for i in range(40)),
        *(RemoteSequence(f"long{i}", 60_000_000_000 - i, (), group="long") for i in range(5)),
    ]


def test_selection_ignores_listing_order() -> None:
    """download and convert each list the source; a listing that comes back reordered must pick the same segments, or convert
    misses what download fetched."""
    from dataforge.tiers import select

    rows = listing()
    shuffled = random.Random(0).sample(rows, len(rows))
    for tier in ("small", "500gb"):
        assert [row.key for row in select(rows, tier, 1.0)] == [row.key for row in select(shuffled, tier, 1.0)]


def test_small_contains_the_smoke_segments() -> None:
    """small must hold the pinned smoke ids, even one inside a listed archive (``<key>/...``) or past the budget."""
    from dataforge.tiers import select

    keys = {row.key for row in select(listing(), "small", 1.0, smoke=("long4", "a7", "b3/inside"))}
    assert {"long4", "a7", "b3"} <= keys


def test_budget_counts_final_bytes_not_raw() -> None:
    """Raw is deleted after convert; a dataset whose rrds are a tenth of its raw fits ten times the raw in the budget."""
    from dataforge.tiers import select

    rows = [row for row in listing() if row.group != "long"]
    raw_10gb = sum(row.size_bytes for row in select(rows, "10gb", 1.0))
    raw_10gb_at_tenth = sum(row.size_bytes for row in select(rows, "10gb", 0.1))
    assert raw_10gb <= 10e9 < raw_10gb_at_tenth <= 100e9


def test_a_tier_refuses_another_tiers_output_root(tmp_path: Path) -> None:
    from dataforge.tiers import catalog_name, require_tier_root

    require_tier_root("smoke", tmp_path / "dataforge-smoke" / "hocap")
    require_tier_root("full", tmp_path / "local")  # a root outside the NAS tier folders is the caller's choice
    with pytest.raises(ValueError, match="dataforge-rrd"):
        require_tier_root("smoke", tmp_path / "dataforge-rrd" / "hocap")
    with pytest.raises(ValueError, match="dataforge-smoke"):
        require_tier_root("full", tmp_path / "dataforge-smoke" / "hocap")
    assert (catalog_name("gsi-robocap", "full"), catalog_name("gsi-robocap", "small"), catalog_name("gsi-robocap", "1000gb")) == (
        "dataforge-gsi-robocap", "dataforge-gsi-robocap-small", "dataforge-gsi-robocap-1000gb"
    )


def test_a_budget_tier_row_selects_every_segment_it_holds() -> None:
    """A budget tier names listed rows; a Harmony4D row (one zip) holds several segments, and register / preview found none of
    them (``No sequence matches 'test/01_hugging'``), so ``dataforge-tier --tier small`` stopped at register."""
    from dataforge.datasets.base import select_recordings

    files: list[Path] = [Path(f"harmony4d__test__{stem}.rrd") for stem in ("01_hugging__002_hugging", "05_sword2__009_sword2", "05_sword2__010_sword2")]
    assert select_recordings(files, "harmony4d", ("test/05_sword2",)) == files[1:]
    assert select_recordings(files, "harmony4d", ("harmony4d__test__01_hugging__002_hugging",)) == files[:1]


def test_a_batch_deletes_only_its_rows_files_and_shared_raw_waits_for_the_last_batch(tmp_path: Path) -> None:
    """HO-Cap: every segment's raw files include the shared poses.zip; batch 1's cleanup deleted it while batch 2 downloaded,
    and batches 2-4 failed (FileNotFoundError: .../poses.zip)."""
    from dataforge.apis.convert import RawCleanup
    from dataforge.apis.tier import defer_shared
    from dataforge.datasets.base import RemoteSequence
    from dataforge.datasets.hocap import SHARED_ARCHIVES, HocapConfig
    from dataforge.identity import SequenceIdentity

    dataset = HocapConfig(root=tmp_path).setup()
    pairs: list[tuple[SequenceIdentity, object]] = [(SequenceIdentity("hocap", ("subject_1", "20231024_154810")), "subject_1/20231024_154810")]
    cleanup = RawCleanup(dataset, pairs, keep=False)
    shared = defer_shared(cleanup, [RemoteSequence("subject_1", 1, ("subject_1.zip",))])
    assert shared == {tmp_path / name for name in SHARED_ARCHIVES}
    assert cleanup.files == {pairs[0][0].recording_id: {tmp_path / "subject_1.zip"}}


def test_rows_without_files_of_their_own_keep_their_group_in_one_batch() -> None:
    """EuRoC lists each sequence as a row with no files: the room archive is shared, so a room never spans two batches."""
    from dataforge.apis.tier import batches
    from dataforge.datasets.base import RemoteSequence

    rows = [RemoteSequence(f"MH_0{i}", 3, (), group="machine_hall") for i in range(5)] + [RemoteSequence("V1_01", 3, (), group="vicon_room1")]
    assert [[row.key for row in batch] for batch in batches(rows, 7.0)] == [[f"MH_0{i}" for i in range(5)], ["V1_01"]]
    own = [RemoteSequence(f"s{i}", 3, (f"s{i}.zip",), group="g") for i in range(3)]
    assert [len(batch) for batch in batches(own, 7.0)] == [2, 1]
