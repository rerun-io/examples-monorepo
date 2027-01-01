"""Size tiers: which segments of a dataset a verb works on, by one rule for every dataset.

A tier is a budget on the *final* output (the layer rrds), never on the raw download: raw is fetched per segment and
deleted after convert. ``smoke`` is the dataset's 2 pinned ``smoke_segments``, ``bench`` is a fixed slice of
up to 25 GB of listed raw and 32 segments (whole archives), ``small`` is a 100 GB budget, ``full``
has no cap, and ``<N>gb`` is the budget mechanism with another number (``1000gb``: a 1 TB training set).

smoke needs no listing: the same 2 hand-picked segments every run, so loops compare like for like. A budget reads the
source's listing (``DataforgeDataset.remote_sequences``) before anything is downloaded, and estimates each segment's
final bytes as its raw bytes times the dataset's measured ``final_per_raw``. It is deterministic and stratified
(``stratified_order``), and contains the smoke segments: it starts with them and fills by the stratified order until
the next segment would pass the budget.

Each tier has its own output root and catalog dataset, so tiers never mix:

    output root   /mnt/nas/ssd-8tb/datasets/dataforge-<tier>/<name>   (full: dataforge-rrd/<name>)
    catalog       dataforge.<tier>.<name>                              (full: dataforge.full.<name>)

The viewer groups dotted catalog names as folders, so the catalog shows one folder per tier, like the NAS.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

from dataforge import paths
from dataforge.datasets.base import DataforgeDatasetConfig, RemoteSequence

SMOKE_SEGMENTS: int = 2
"""Segments in a smoke run: each dataset pins that many (``DataforgeDatasetConfig.smoke_segments``)."""
BENCH_RAW_BYTES: float = 25e9
"""Listed raw bytes a bench run downloads at most (unless the smallest archive alone is larger)."""
BENCH_SEGMENTS: int = 32
"""Segments a bench run takes at most (rows times the dataset's ``segments_per_row``)."""
SMALL_GB: float = 100.0
"""Final-output budget of the small tier."""
CONFIRM_GB: float = 1000.0
"""A selection whose estimated final output passes this needs ``--confirm-over-1tb``."""

TIER_PATTERN: re.Pattern[str] = re.compile(r"smoke|bench|small|full|[1-9][0-9]*gb")
"""Valid ``--tier`` values."""
TIER_DIR_PATTERN: re.Pattern[str] = re.compile(r"dataforge-(rrd|smoke|bench|small|[1-9][0-9]*gb)")
"""Top-level NAS folders of the tiers; an output root inside another tier's folder is refused."""


def check_tier(tier: str) -> str:
    """``tier`` itself, if it is a valid tier.

    Raises:
        ValueError: Not smoke, bench, small, full or ``<N>gb``.
    """
    if not TIER_PATTERN.fullmatch(tier):
        raise ValueError(f"--tier {tier!r}: expected smoke, bench, small, full or <N>gb (a final-output budget, e.g. 1000gb)")
    return tier


def tier_dir(tier: str) -> str:
    """The tier's top-level output folder: ``dataforge-rrd`` for full, else ``dataforge-<tier>``."""
    return "dataforge-rrd" if check_tier(tier) == "full" else f"dataforge-{tier}"


def catalog_name(name: str, tier: str) -> str:
    """The tier's catalog dataset: ``dataforge.<tier>.<name>`` (full too: ``dataforge.full.<name>``)."""
    return f"dataforge.{check_tier(tier)}.{name}"


def require_tier_root(tier: str, output_root: Path) -> None:
    """Refuse an output root inside another tier's folder (``dataforge-rrd``, ``dataforge-smoke``, ...).

    Raises:
        ValueError: ``output_root`` lies in another tier's folder.
    """
    for part in output_root.resolve().parts:
        if TIER_DIR_PATTERN.fullmatch(part) and part != tier_dir(tier):
            raise ValueError(f"--tier {tier} writes under {tier_dir(tier)}/<name>, but DATAFORGE_OUTPUT_ROOT={output_root} is in {part}/")


def stratified_order(rows: Sequence[RemoteSequence]) -> list[RemoteSequence]:
    """Every row, every group once before any group twice (generalised from Gen-HumanEgo's task-stratified budget).

    Groups go in the order of a hash of their name, so none is favoured by its name; within a group, rows go in the order
    of a hash of their key, a random draw that does not change when the listing does.
    """
    rank: dict[str, int] = defaultdict(int)  # a row's place within its group
    keyed: list[tuple[int, str, RemoteSequence]] = []
    for row in sorted(rows, key=lambda row: _hash(row.key)):
        keyed.append((rank[row.group], _hash(row.group), row))
        rank[row.group] += 1
    return [row for _, _, row in sorted(keyed, key=lambda item: item[:2])]


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def listed_size(row: RemoteSequence) -> int:
    """``row``'s listed bytes (``DataforgeDataset.row_size`` without a dataset)."""
    if row.size_bytes is None:
        raise ValueError(f"{row.key} is listed without a size")
    return row.size_bytes


def select(
    rows: Sequence[RemoteSequence],
    tier: str,
    final_per_raw: float,
    smoke: Sequence[str] = (),
    *,
    segments_per_row: float = 1.0,
    size: Callable[[RemoteSequence], int] = listed_size,
) -> list[RemoteSequence]:
    """The rows a tier takes: ``bench`` takes the stratified order up to the first row that would pass ``BENCH_RAW_BYTES`` of
    listed raw or ``BENCH_SEGMENTS`` segments (a row is a whole archive), or the smallest row when the first already does; a budget tier takes the rows holding ``smoke``, then the stratified order up
    to the first row that would pass the budget; ``full`` takes every row.

    A smoke id is a row's key, or names a segment inside one (``<key>/...``, a listed archive of several segments).
    ``size`` gives a row's bytes and is asked only for the rows the walk reaches (a lazily sized source pays for those
    alone); each row returned carries its size. ``full`` sizes nothing.
    """
    if check_tier(tier) == "full":
        return list(rows)
    if tier == "smoke":
        raise ValueError("smoke is the pinned smoke_segments, not a selection")
    if tier == "bench":
        picked: list[RemoteSequence] = []
        for row in stratified_order(rows):
            row = replace(row, size_bytes=size(row))
            if sum(listed_size(kept) for kept in picked) + listed_size(row) > BENCH_RAW_BYTES or (len(picked) + 1) * segments_per_row > BENCH_SEGMENTS:
                break
            picked.append(row)
        return picked or sorted((replace(row, size_bytes=size(row)) for row in rows), key=lambda row: (listed_size(row), row.key))[:1]
    budget: float = (SMALL_GB if tier == "small" else float(tier.removesuffix("gb"))) * 1e9
    chosen: list[RemoteSequence] = [replace(row, size_bytes=size(row)) for row in rows if any(segment == row.key or segment.startswith(f"{row.key}/") for segment in smoke)]
    total: float = sum(listed_size(row) for row in chosen) * final_per_raw
    keys: set[str] = {row.key for row in chosen}
    for row in stratified_order(rows):
        if row.key in keys:
            continue
        row = replace(row, size_bytes=size(row))
        if total + listed_size(row) * final_per_raw > budget:
            break
        chosen.append(row)
        total += listed_size(row) * final_per_raw
    return chosen


def narrow(config: DataforgeDatasetConfig, tier: str, *, confirm: bool = False) -> DataforgeDatasetConfig:
    """``config`` narrowed to the segments ``tier`` takes (``pick``)."""
    return pick(config, tier, confirm=confirm)[0]


def pick(config: DataforgeDatasetConfig, tier: str, *, confirm: bool = False) -> tuple[DataforgeDatasetConfig, list[RemoteSequence]]:
    """``config`` narrowed to the segments ``tier`` takes, after the output-root and size checks, and the listed rows it took
    (empty when nothing was listed: smoke, an explicit ``--sequences``, a dataset that cannot list its source).

    An explicit ``--sequences`` is kept as given (only with ``--tier full``). A dataset that cannot list its source has a
    full tier only, with no size estimate.

    Raises:
        ValueError: A selection besides a smaller tier, a dataset that cannot list its source asked for a smaller tier,
            a source that lists no segment, or an output root in another tier's folder.
        SystemExit: The estimated final output passes ``CONFIRM_GB`` without ``confirm``.
    """
    require_tier_root(tier, paths.output_root())
    if config.sequences is not None:
        if tier != "full":
            raise ValueError(f"--tier {tier} selects the segments itself: drop --sequences")
        return config, []
    if tier == "smoke":
        if len(config.smoke_segments) != SMOKE_SEGMENTS:
            raise ValueError(f"{config.command} pins no smoke segments: its raw data has no fixed corpus")
        print(f"{config.command} --tier smoke: {', '.join(config.smoke_segments)}")
        return config.with_sequences(config.smoke_segments), []
    dataset = config.setup()
    try:
        rows: list[RemoteSequence] = dataset.remote_sequences()
    except NotImplementedError:
        if tier != "full":
            raise ValueError(f"{config.command} cannot list its source before downloading, so it has only --tier smoke and full") from None
        print(f"{config.command}: cannot list its source; no size estimate for --tier full")
        return config, []
    if not rows:
        raise ValueError(f"{config.command}: its source lists no segment (raw root {dataset.raw_root}; a local source takes --root)")
    picked: list[RemoteSequence] = select(rows, tier, dataset.final_per_raw, config.smoke_segments, segments_per_row=dataset.segments_per_row, size=dataset.row_size)
    raw: int = sum(row.size_bytes or 0 for row in picked)  # full of a lazily sized source: unknown, so no estimate
    final: float = raw * dataset.final_per_raw
    print(f"{config.command} --tier {tier}: {len(picked)} of {len(rows)} listed segments, {raw / 1e9:.1f} GB raw, ~{final / 1e9:.1f} GB final (x{dataset.final_per_raw:g})")
    if final > CONFIRM_GB * 1e9 and not confirm:
        raise SystemExit(f"{config.command} --tier {tier} would write ~{final / 1e12:.1f} TB: pass --confirm-over-1tb to start it")
    narrowed: DataforgeDatasetConfig = config.with_sequences(tuple(row.key for row in picked))  # a config may refuse some of the keys
    taken: set[str] = set(narrowed.sequences or ())
    return (config if tier == "full" else narrowed), [row for row in picked if row.key in taken]
