"""The RoboCap-10k release run's bookkeeping: the frozen units and each unit's manifest, both in the bucket's ``_run/``.

* ``units.parquet`` is cut once from GSI's manifest (``cut_units``): consecutive episodes in (shard, index) order, about
  ``unit_bytes`` of shipped rrd per unit, an episode larger than that alone. It is written once with a conditional put, and
  every later launch reads it back, so a unit names the same episodes for the whole run.
* ``units/unit_<n>.parquet`` is a unit's manifest: one ``EpisodeOutcome`` row per episode, written last and only once (the
  only commit of a unit). Every reader of the release (verification, the public index, Hub registration) lists episodes from
  these, never from a bucket listing, so a unit that stopped halfway stays invisible.
"""

import io
import math
import re
from dataclasses import dataclass
from typing import Literal, TypeAlias

import pyarrow as pa
import pyarrow.parquet as pq
from serde import field as serde_field
from serde import from_dict, serde, to_dict

from dataforge.datasets.gsi_robocap_source import MANIFEST_COLUMNS, ManifestRow
from dataforge.gsi.bucket import RUN

UNITS_KEY: str = f"{RUN}/units.parquet"
"""The frozen units, under the release root."""
UNIT_MANIFESTS: str = f"{RUN}/units/"
"""Each unit's manifest, under the release root."""
HUB_REGISTERED_KEY: str = f"{RUN}/hub-registered"
"""Written by the step that registers the release on Hub: once it is there, no layer is replaced (``--overwrite`` refuses),
because a registered file is never rewritten (``paths.write_target``) and the public domain may serve a cached copy."""
UNIT_BYTES: int = 93_000_000_000
"""Shipped bytes per unit: ~1,000 episodes at the manifest's mean of 92.9 MB, ~1 minute on one worker at 15 episodes/s."""

LAYER_BYTES: dict[str, int] = {
    "base": 520_000,
    "pose": 1_800_000,
    "projections": 1_240_000,
    "actions": 20_000,
    "hand_mesh": 5_120_000,
    "preview": 2_580_000,
}
"""Mean bytes per episode of each layer, measured on the final small tier (999 episodes, 2727b38ad, 2026-12-14): 11.28 MB in
all (preview: the 20k browse subset only, card meshes included)."""

Status: TypeAlias = Literal["ok", "quarantined"]


MANIFEST_NAME_RE: re.Pattern[str] = re.compile(r"unit_(\d{5})(?:\.retry(\d+))?\.parquet")
"""A unit manifest's file name: ``unit_<n>.parquet``, or ``unit_<n>.retry<k>.parquet`` for its k-th rerun of quarantined episodes."""


def unit_manifest_key(unit: int, retry: int = 0) -> str:
    """A unit's manifest under the release root; ``retry`` > 0 names a rerun of its quarantined episodes (a supplementary
    manifest: readers take an episode's latest ``ok`` row over all of its unit's manifests)."""
    return f"{UNIT_MANIFESTS}unit_{unit:05d}{'' if retry == 0 else f'.retry{retry}'}.parquet"


def manifest_unit_and_retry(key: str) -> tuple[int, int] | None:
    """The unit and retry a manifest key names; None for any other key."""
    found: re.Match[str] | None = MANIFEST_NAME_RE.fullmatch(key.rsplit("/", 1)[-1])
    return None if found is None else (int(found.group(1)), int(found.group(2) or 0))


@dataclass(frozen=True, slots=True)
class Unit:
    """One worker call: its episodes' manifest rows, and the manifest version they come from."""

    number: int
    rows: tuple[ManifestRow, ...]
    manifest_etag: str
    retry: int = 0
    """0: the unit itself; k > 0: its k-th rerun of quarantined episodes, committed as ``unit_<n>.retry<k>.parquet``."""

    @property
    def rrd_bytes(self) -> int:
        return sum(row.rrd_bytes for row in self.rows)


def cut_units(rows: list[ManifestRow], unit_bytes: int = UNIT_BYTES) -> list[list[ManifestRow]]:
    """``rows`` in (shard, index) order, cut into consecutive units of at most ``unit_bytes``; an episode larger than that alone."""
    units: list[list[ManifestRow]] = []
    held: int = 0
    for row in sorted(rows, key=lambda row: (row.hf_shard, row.hf_episode_index, row.episode_id)):
        if not units or held + row.rrd_bytes > unit_bytes:
            units.append([])
            held = 0
        units[-1].append(row)
        held += row.rrd_bytes
    return units


def units_table(units: list[list[ManifestRow]], manifest_etag: str) -> pa.Table:
    """``units.parquet``: every manifest column of each episode, its unit, and the manifest's ETag."""
    records: list[dict[str, object]] = [
        {"unit": number, **to_dict(row), "manifest_etag": manifest_etag} for number, rows in enumerate(units) for row in rows
    ]
    return pa.Table.from_pylist(records)


def read_units(table: pa.Table) -> list[Unit]:
    """The units of a ``units.parquet`` table, in unit order.

    Raises:
        ValueError: The table is not one ``units_table`` writes (columns, unit numbers 0..n-1, one manifest ETag).
    """
    expected: set[str] = {"unit", *MANIFEST_COLUMNS, "manifest_etag"}
    if set(table.column_names) != expected:
        raise ValueError(f"units.parquet has columns {sorted(table.column_names)}, not {sorted(expected)}")
    etags: list[str] = table.column("manifest_etag").unique().to_pylist()
    if len(etags) != 1:
        raise ValueError(f"units.parquet mixes manifest versions {etags}")
    grouped: dict[int, list[ManifestRow]] = {}
    for record in table.select(["unit", *MANIFEST_COLUMNS]).to_pylist():
        grouped.setdefault(record.pop("unit"), []).append(from_dict(ManifestRow, record))
    if sorted(grouped) != list(range(len(grouped))):
        raise ValueError("units.parquet does not number its units 0..n-1")
    return [Unit(number, tuple(grouped[number]), etags[0]) for number in range(len(grouped))]


def parquet_bytes(table: pa.Table) -> bytes:
    """A table as one parquet file in memory."""
    sink: io.BytesIO = io.BytesIO()
    pq.write_table(table, sink)
    return sink.getvalue()


def read_parquet(data: bytes) -> pa.Table:
    return pq.read_table(io.BytesIO(data))


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class LayerObject:
    """One layer file of an episode as it is in the bucket."""

    layer: str
    """The converter's layer name (``base`` is the ``rig/`` folder)."""
    key: str
    size: int
    sha256: str
    created: bool
    """False: the object was already there; ``size`` and ``sha256`` are the bucket's (an earlier attempt's)."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class FitError:
    """One hand's SOMA-X fit error over the episode's frames (``property:hand_mesh:<side>_fit_error_mm_*``)."""

    side: str
    median_mm: float | None
    p95_mm: float | None
    max_mm: float | None
    """None: no frame of this hand was fitted."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class EpisodeOutcome:
    """One episode's row of its unit's manifest."""

    unit: int
    episode_id: str
    status: Status
    """``ok``: every requested layer is in the bucket as ``objects`` says. ``quarantined``: the episode failed alone, its unit
    still committed; ``objects`` lists what an earlier step of it left in the bucket, which no reader takes."""
    source_etag: str | None
    """The ETag every range of GSI's file was read under; None when the fetch failed first."""
    source_fetched_bytes: int
    requests: int
    retries: int
    throttled: int
    objects: list[LayerObject] = serde_field(default_factory=list)
    fit_errors: list[FitError] = serde_field(default_factory=list)
    failed_stage: str | None = None
    """``download``, ``convert``, ``fit``, ``publish`` or ``upload``."""
    error: str | None = None

    def __post_init__(self) -> None:
        if (self.status == "ok") != (self.error is None):
            raise ValueError(f"{self.episode_id}: status {self.status} with error {self.error!r}")


def outcomes_table(outcomes: list[EpisodeOutcome]) -> pa.Table:
    """A unit manifest: one row per episode."""
    return pa.Table.from_pylist([to_dict(outcome) for outcome in outcomes])


def read_outcomes(table: pa.Table) -> list[EpisodeOutcome]:
    """The rows of a unit manifest, typed."""
    return [from_dict(EpisodeOutcome, record) for record in table.to_pylist()]


def finite_or_none(value: float) -> float | None:
    """A statistic as written in a manifest: None instead of NaN."""
    return None if math.isnan(value) else value
