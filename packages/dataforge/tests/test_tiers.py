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


def test_every_dataset_pins_three_distinct_smoke_segments() -> None:
    """--tier smoke runs a dataset's pinned ids; a missing, short or repeated pin would make a smoke loop run fewer segments."""
    from dataforge.datasets.registry import dataset_defaults

    no_corpus: set[str] = {"wildcap"}  # your own footage, one corpus per --corpus: nothing to pin
    wrong: dict[str, tuple[str, ...]] = {
        command: config.smoke_segments for command, config in dataset_defaults.items() if command not in no_corpus and len(set(config.smoke_segments)) != 3
    }
    assert not wrong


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
