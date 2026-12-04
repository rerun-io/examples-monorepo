"""Stock against patched `rerun server`: identical query results, heap after registration, registration time, latency.

The proof for a Rerun patch whose surface is `server` or `both` (README "Rerun patches"). Each run starts a fresh
server on a free loopback port, registers the inputs, reads the server's heap (`Anonymous` in Linux
`/proc/<pid>/smaps_rollup`), runs a fixed query battery and the latency loops, then stops the server. Runs alternate
A B A B; every run's battery digests must equal the first A run's: A against A shows that the battery is
deterministic, A against B that the patches keep every result.

Inputs are a TOML file (`Inputs`): per dataset, its layers' .rrd files and its battery parameters. Without one, the
A/B writes synthetic recordings (`write_synthetic`): no private data needed. Linux only (smaps). Run it at
`nice -n 19` on a shared machine; the servers inherit it.
"""

from __future__ import annotations

import hashlib
import statistics
import subprocess
import time
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun_cli
from datafusion import col, lit
from jaxtyping import Float64, Int64
from rerun.catalog import CatalogClient, ContentFilter, DatasetEntry
from serde import SerdeError, coerce, serde
from serde.json import to_json
from serde.toml import from_toml

from canonical_viewer.pixels import free_port

STOCK_SERVER: Path = Path(rerun_cli.__file__).parent / "rerun"
"""This environment's stock `rerun` executable (conda rerun-sdk), not the `bin/rerun` Python wrapper: smaps must read
the server's own process."""
VOLATILE_COLUMNS: tuple[str, ...] = ("rerun_registration_time", "rerun_last_updated_at")
"""Registration wall-clock times: they differ between any two servers, so digests leave them out."""
LATENCY_SEGMENTS: int = 20
"""Segments per latency loop (one call each, after one warm-up call)."""

Side: TypeAlias = Literal["A", "B"]
Comparison: TypeAlias = Literal["set", "ordered"]


@serde(type_check=coerce, deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Battery:
    """The fixed query parameters for one dataset."""

    index: str
    """Timeline of the reader queries."""
    contents: list[str]
    """Entity filter of the latest-at and range queries."""
    latest_at: list[int]
    """Latest-at times on `index`."""
    window: list[int]
    """Inclusive [start, end] of the range-window query on `index`."""
    entity_filter: list[str]
    """A narrow entity filter (one subtree)."""
    entity_index: str
    """Timeline of the entity-filtered query."""
    component_column: str
    """One `<entity>:<archetype>:<component>` column for the component-filtered query."""
    fetch_include: list[str]
    """Entity filters of the chunks fetched per sampled segment (FetchChunks)."""
    fetch_exclude: list[str] = field(default_factory=list)
    """Entity filters removed from `fetch_include` (large video streams)."""
    sample_step: int = 1
    """Sample every n-th of the sorted segment ids."""
    sample_size: int = 40
    """Number of sampled segments."""

    def __post_init__(self) -> None:
        if len(self.window) != 2 or self.window[0] > self.window[1]:
            raise ValueError(f"window must be [start, end] with start <= end, got {self.window}")
        if not self.latest_at or not self.contents or not self.fetch_include:
            raise ValueError("latest_at, contents and fetch_include must not be empty")
        if self.sample_step < 1 or self.sample_size < 1:
            raise ValueError(f"sample_step and sample_size must be 1 or more, got {self.sample_step} and {self.sample_size}")


@serde(type_check=coerce, deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Layer:
    """One layer of a dataset: one `register` call."""

    name: str
    files: list[Path]
    """.rrd files, one per segment."""

    def __post_init__(self) -> None:
        if not self.files:
            raise ValueError(f"layer {self.name} has no files")


@serde(type_check=coerce, deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Dataset:
    """One catalog dataset: its layers and its battery."""

    name: str
    """Catalog dataset name."""
    layers: list[Layer]
    battery: Battery


@serde(type_check=coerce, deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Inputs:
    """What the A/B registers and queries (a hand-written TOML file, or `write_synthetic`)."""

    datasets: list[Dataset]

    def __post_init__(self) -> None:
        names: list[str] = [dataset.name for dataset in self.datasets]
        if not names or len(set(names)) != len(names) or any(not dataset.layers for dataset in self.datasets):
            raise ValueError(f"inputs need one or more datasets with unique names, each with layers: {names}")


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class QueryResult:
    """The digest of one battery query."""

    comparison: Comparison
    """`set`: row order ignored (the API does not specify it); `ordered`: order included."""
    digest: str
    """What two servers must agree on: rows, schema and values."""
    rows: int
    server_order: str | None
    """For a `set` query, the digest in server order: shown, not compared."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Run:
    """One fresh server: registration, memory, latency and the battery."""

    side: Side
    binary: str
    files: int
    chunks: int
    registration_s: float
    anonymous_mb_idle: float
    anonymous_mb_registered: float
    anonymous_mb_after_battery: float
    latency_ms: dict[str, float]
    """Median per call kind."""
    queries: dict[str, QueryResult]


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Report:
    """The A/B's JSON output."""

    runs: list[Run]
    stock_differences: list[str]
    """`<run>: <query>` for each query of a later A run that differs from the first A run: the battery is not
    deterministic, and the A/B proves nothing."""
    patched_differences: list[str]
    """`<run>: <query>` for each query of a B run that differs from the first A run: the patches change a result."""
    summary: list[str]
    """Markdown table: metric, A and B as median [min..max], change of the medians."""


@dataclass(frozen=True, slots=True)
class Server:
    """A `<binary> server` process that this module started."""

    process: subprocess.Popen[bytes]
    url: str


def load_inputs(path: Path) -> Inputs:
    """Read and check an inputs TOML file."""
    try:
        return from_toml(Inputs, path.read_text())
    except (SerdeError, tomllib.TOMLDecodeError) as error:
        raise ValueError(f"{path}: {error}") from error


def write_synthetic(directory: Path, files: int = 200, chunks_per_file: int = 1000, rows_per_chunk: int = 10, variety: bool = False) -> Inputs:
    """Write `files` recordings of scalar chunks (4 entities, 2 timelines) and return their inputs.

    Each `send_columns` call is one chunk, so the heap per chunk dominates the server's memory, as on a large catalog.
    With `variety` (the parity test; needs 3 files or more), file 0 gets two more chunks at times that already have one
    (more than one chunk id per time in the index), file 1 an entity with another archetype (a different schema), and
    file 2 a static entity.
    """
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i in range(files):
        path: Path = directory / f"segment_{i:04d}.rrd"
        rec = rr.RecordingStream("server_ab_synthetic", recording_id=f"segment_{i:04d}")
        rec.save(path)
        for c in range(chunks_per_file):
            frames: Int64[np.ndarray, "rows"] = np.arange(c * rows_per_chunk, (c + 1) * rows_per_chunk, dtype=np.int64)
            values: Float64[np.ndarray, "rows"] = np.random.default_rng(c).standard_normal(rows_per_chunk)
            rec.send_columns(
                f"/sensor_{c % 4}",
                indexes=[rr.TimeColumn("frame", sequence=frames), rr.TimeColumn("time", duration=frames * 0.01)],
                columns=rr.Scalars.columns(scalars=values),
            )
        if variety and i == 0:
            for _ in range(2):
                rec.send_columns(
                    "/sensor_0",
                    indexes=[rr.TimeColumn("frame", sequence=np.arange(rows_per_chunk))],
                    columns=rr.Scalars.columns(scalars=np.ones(rows_per_chunk)),
                )
        if variety and i == 1:
            rec.set_time("frame", sequence=0)
            rec.log("/extra", rr.Points3D(np.zeros((3, 3), dtype=np.float32)))
        if variety and i == 2:
            rec.log("/info", rr.TextDocument("static"), static=True)
        rec.flush()
        rec.disconnect()
        paths.append(path)
    last: int = chunks_per_file * rows_per_chunk - 1
    battery = Battery(
        index="frame",
        contents=["/sensor_0", "/sensor_1"],
        latest_at=[0, last // 2, last],
        window=[last * 4 // 10, last // 2],
        entity_filter=["/sensor_2"],
        entity_index="time",
        component_column="/sensor_3:Scalars:scalars",
        fetch_include=["/**"],
        sample_step=max(1, files // 40),
    )
    return Inputs(datasets=[Dataset(name="synthetic", layers=[Layer(name="base", files=paths)], battery=battery)])


def start_server(binary: Path, log: Path) -> Server:
    """Start `<binary> server` on a free loopback port and wait until it answers; its log on failure."""
    port: int = free_port()
    url: str = f"rerun+http://127.0.0.1:{port}"
    with log.open("wb") as out:
        process = subprocess.Popen([binary, "server", "--host", "127.0.0.1", "--port", str(port)], stdout=out, stderr=out)
    server = Server(process=process, url=url)
    deadline: float = time.monotonic() + 60.0
    try:
        while True:
            try:
                CatalogClient(url).datasets()
                return server
            except ConnectionError as error:
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"{binary} server did not answer:\n{log.read_text()[-2000:]}") from error
                time.sleep(0.2)
    except BaseException:  # also Ctrl-C: the caller never gets the server, so stop it here
        stop_server(server)
        raise


def stop_server(server: Server) -> None:
    """Stop a server this module started, by its process (never by name)."""
    server.process.terminate()
    try:
        server.process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        server.process.kill()
        server.process.wait()


def register(url: str, inputs: Inputs) -> float:
    """Register every layer (one `register` call each); wall seconds."""
    client = CatalogClient(url)
    start: float = time.perf_counter()
    for dataset in inputs.datasets:
        entry: DatasetEntry = client.create_dataset(dataset.name, exist_ok=True)
        for layer in dataset.layers:
            entry.register([path.resolve().as_uri() for path in layer.files], layer_name=layer.name).wait()
    return time.perf_counter() - start


def anonymous_mb(pid: int) -> float:
    """`Anonymous` of the process, read until it moves less than 1 MB over 4 polls 0.5 s apart (allocator purge)."""

    def read() -> float:
        line: str = next(line for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines() if line.startswith("Anonymous:"))
        return int(line.split()[1]) / 1024.0

    window: list[float] = [read()]
    deadline: float = time.monotonic() + 60.0
    while time.monotonic() < deadline and (len(window) < 4 or max(window[-4:]) - min(window[-4:]) >= 1.0):
        time.sleep(0.5)
        window.append(read())
    return window[-1]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _field_repr(field: pa.Field) -> str:
    """Name, type, nullability and metadata (as sorted pairs: Rust hash maps order it per process), nested fields too."""
    children: list[str] = [_field_repr(field.type.field(i)) for i in range(field.type.num_fields)]
    return repr((field.name, str(field.type), field.nullable, sorted((field.metadata or {}).items()), children))


def _schema_digest(schema: pa.Schema) -> str:
    """Every field in order, and the schema metadata as sorted pairs."""
    return _sha256(repr(([_field_repr(f) for f in schema], sorted((schema.metadata or {}).items()))))


def _row_hashes(table: pa.Table) -> list[str]:
    """One hash per row, from its Python values by column position (float repr is exact), in server order."""
    hashes: list[str] = []
    for batch in table.to_batches(max_chunksize=4096):
        hashes.extend(_sha256(repr(row)) for row in zip(*(column.to_pylist() for column in batch.columns), strict=True))
    return hashes


def _set_result(table: pa.Table) -> QueryResult:
    table = table.drop_columns([name for name in table.column_names if name in VOLATILE_COLUMNS])
    rows: list[str] = _row_hashes(table)
    digest: str = _sha256(f"{_schema_digest(table.schema)} {table.num_columns} {_sha256(chr(10).join(sorted(rows)))}")
    return QueryResult(comparison="set", digest=digest, rows=table.num_rows, server_order=_sha256("\n".join(rows)))


def _canonical_chunk_keys(manifest: pa.Table) -> pa.Table:
    """Replace the server-generated half of each `chunk_key` (bytes 16-31, new per process) by its first-appearance
    ordinal; the chunk id half (bytes 0-15) stays."""
    if "chunk_key" not in manifest.column_names:
        return manifest
    ordinals: dict[bytes, int] = {}
    keys: list[bytes] = [
        key[:16] + ordinals.setdefault(key[16:], len(ordinals)).to_bytes(4, "little") for key in manifest.column("chunk_key").to_pylist()
    ]
    return manifest.set_column(manifest.column_names.index("chunk_key"), "chunk_key", pa.array(keys, pa.binary()))


def _dataset_battery(dataset: DatasetEntry, name: str, battery: Battery) -> dict[str, QueryResult]:
    """Every battery query of one dataset."""
    out: dict[str, QueryResult] = {}
    ids: list[str] = sorted(dataset.segment_ids())
    out[f"{name}/segment_ids"] = QueryResult(comparison="ordered", digest=_sha256("\n".join(ids)), rows=len(ids), server_order=None)
    out[f"{name}/segment_table"] = _set_result(dataset.segment_table().to_arrow_table())
    schema: pa.Schema = dataset.schema().to_arrow()
    out[f"{name}/dataset_schema"] = QueryResult(comparison="ordered", digest=_schema_digest(schema), rows=len(schema), server_order=None)
    out[f"{name}/index_ranges"] = _set_result(dataset.get_index_ranges().to_arrow_table())

    sample: list[str] = ids[:: battery.sample_step][: battery.sample_size]
    selection = dataset.filter_segments(sample)
    timed = selection.filter_contents(battery.contents)
    for t in battery.latest_at:
        out[f"{name}/latest_at@{t}"] = _set_result(timed.reader(index=battery.index, using_index_values=[t], fill_latest_at=True).to_arrow_table())
    out[f"{name}/range_full"] = _set_result(timed.reader(index=battery.index).to_arrow_table())
    lo, hi = battery.window
    window = timed.reader(index=battery.index).filter(col(battery.index) >= lit(lo)).filter(col(battery.index) <= lit(hi))
    out[f"{name}/range_window"] = _set_result(window.to_arrow_table())
    entity = selection.filter_contents(battery.entity_filter).reader(index=battery.entity_index)
    out[f"{name}/entity_filter"] = _set_result(entity.to_arrow_table())
    component = (
        selection.filter_contents([battery.component_column.split(":")[0]])
        .reader(index=battery.index)
        .select("rerun_segment_id", battery.index, battery.component_column)
        .filter(col(battery.component_column).is_not_null())
    )
    out[f"{name}/component_filter"] = _set_result(component.to_arrow_table())
    properties = selection.filter_contents(ContentFilter.nothing().include_properties()).reader(index=None)
    out[f"{name}/static_properties"] = _set_result(properties.to_arrow_table())
    static_all = selection.filter_contents(ContentFilter.everything().include_properties()).reader(index=None)
    out[f"{name}/static_all"] = _set_result(static_all.to_arrow_table())

    fetch: ContentFilter = ContentFilter.nothing()
    for pattern in battery.fetch_include:
        fetch = fetch.include(pattern)
    for pattern in battery.fetch_exclude:
        fetch = fetch.exclude(pattern)
    for segment in sample:
        store = dataset.segment_store(segment, include_assets=False)
        index = store._chunk_index()  # GetRrdManifest, as the SDK decodes it
        manifest: pa.Table = _canonical_chunk_keys(pa.Table.from_batches([index.to_arrow()]))
        rows: list[str] = _row_hashes(manifest)
        out[f"{name}/rrd_manifest/{segment}"] = QueryResult(
            comparison="ordered",
            digest=_sha256(f"{index.store_id} {_schema_digest(manifest.schema)} {chr(10).join(rows)}"),
            rows=len(rows),
            server_order=None,
        )
        chunks: list[str] = []
        for chunk in store.stream().filter(content=fetch):  # FetchChunks
            table: pa.Table = pa.Table.from_batches([chunk.to_record_batch()])
            chunks.append(f"{chunk.id} {_schema_digest(table.schema)} {_sha256(chr(10).join(_row_hashes(table)))}")
        out[f"{name}/fetch_chunks/{segment}"] = QueryResult(
            comparison="set", digest=_sha256("\n".join(sorted(chunks))), rows=len(chunks), server_order=None
        )
    return out


def battery(url: str, inputs: Inputs) -> dict[str, QueryResult]:
    """The battery of every dataset: segments, segment table, schema, index ranges, latest-at, range, entity and
    component filters, properties and all statics, and per sampled segment GetRrdManifest and FetchChunks."""
    client = CatalogClient(url)
    out: dict[str, QueryResult] = {}
    for dataset in inputs.datasets:
        out.update(_dataset_battery(client.get_dataset(name=dataset.name), dataset.name, dataset.battery))
    return out


def compare(reference: dict[str, QueryResult], other: dict[str, QueryResult]) -> list[str]:
    """The queries whose results differ (a query missing on one side differs)."""
    return sorted(
        name
        for name in reference.keys() | other.keys()
        if name not in reference or name not in other or reference[name].digest != other[name].digest or reference[name].rows != other[name].rows
    )


def _median_ms(calls: list[Callable[[], object]]) -> float:
    """Median wall time of the calls, after one untimed warm-up of the first."""
    calls[0]()
    samples: list[float] = []
    for call in calls:
        start: float = time.perf_counter()
        call()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def _latency_ms(url: str, inputs: Inputs) -> dict[str, float]:
    """Single-segment latest-at and range-window reader queries, segment table, GetRrdManifest and FetchChunks, on the
    first dataset."""
    first: Dataset = inputs.datasets[0]
    dataset: DatasetEntry = CatalogClient(url).get_dataset(name=first.name)
    spec: Battery = first.battery
    segments: list[str] = sorted(dataset.segment_ids())[:LATENCY_SEGMENTS]
    lo, hi = spec.window
    middle: int = spec.latest_at[len(spec.latest_at) // 2]

    def latest_at(segment: str) -> object:
        reader = (
            dataset.filter_segments([segment])
            .filter_contents(spec.contents)
            .reader(index=spec.index, using_index_values=[middle], fill_latest_at=True)
        )
        return reader.to_arrow_table()

    def range_window(segment: str) -> object:
        reader = dataset.filter_segments([segment]).filter_contents(spec.contents).reader(index=spec.index)
        return reader.filter(col(spec.index) >= lit(lo)).filter(col(spec.index) <= lit(hi)).to_arrow_table()

    return {
        "find_chunks_latest_at": _median_ms([lambda s=s: latest_at(s) for s in segments]),
        "find_chunks_range_window": _median_ms([lambda s=s: range_window(s) for s in segments]),
        "segment_table": _median_ms([lambda: dataset.segment_table().to_arrow_table() for _ in segments]),
        "get_rrd_manifest": _median_ms([lambda s=s: dataset.segment_store(s, include_assets=False) for s in segments]),
        "fetch_chunks_segment": _median_ms([lambda s=s: dataset.segment_store(s, include_assets=False).stream().to_chunks() for s in segments]),
    }


def measure(side: Side, binary: Path, inputs: Inputs, log: Path) -> Run:
    """One fresh server: idle heap, registration, heap after it, latency, battery, heap after them."""
    server: Server = start_server(binary, log)
    try:
        idle: float = anonymous_mb(server.process.pid)
        registration_s: float = register(server.url, inputs)
        registered: float = anonymous_mb(server.process.pid)
        client = CatalogClient(server.url)
        chunks: int = sum(
            sum(client.get_dataset(name=d.name).segment_table().to_arrow_table().column("rerun_num_chunks").to_pylist()) for d in inputs.datasets
        )
        latency: dict[str, float] = _latency_ms(server.url, inputs)
        queries: dict[str, QueryResult] = battery(server.url, inputs)
        after_battery: float = anonymous_mb(server.process.pid)
    finally:
        stop_server(server)
    return Run(
        side=side,
        binary=str(binary),
        files=sum(len(layer.files) for d in inputs.datasets for layer in d.layers),
        chunks=chunks,
        registration_s=registration_s,
        anonymous_mb_idle=idle,
        anonymous_mb_registered=registered,
        anonymous_mb_after_battery=after_battery,
        latency_ms=latency,
        queries=queries,
    )


def _metrics(run: Run) -> dict[str, float]:
    heap_mb: float = run.anonymous_mb_registered - run.anonymous_mb_idle
    return {
        "heap per chunk after registration (B)": heap_mb * 2**20 / run.chunks,
        "heap per file after registration (KiB)": heap_mb * 1024.0 / run.files,
        "Anonymous after registration (MiB)": run.anonymous_mb_registered,
        "Anonymous after battery (MiB)": run.anonymous_mb_after_battery,
        "registration (s)": run.registration_s,
        **{f"{name} (ms)": value for name, value in run.latency_ms.items()},
    }


def summarize(runs: list[Run]) -> list[str]:
    """Markdown rows: metric | A median [min..max] | B median [min..max] | change of the medians."""
    per_side: dict[Side, list[dict[str, float]]] = {
        "A": [_metrics(r) for r in runs if r.side == "A"],
        "B": [_metrics(r) for r in runs if r.side == "B"],
    }
    lines: list[str] = ["| metric | A median [min..max] | B median [min..max] | change |", "|---|---|---|---|"]
    for metric in per_side["A"][0]:
        a: list[float] = [m[metric] for m in per_side["A"]]
        b: list[float] = [m[metric] for m in per_side["B"]]
        change: str = f"{(statistics.median(b) / statistics.median(a) - 1.0) * 100.0:+.1f} %" if statistics.median(a) else "n/a"
        lines.append(
            f"| {metric} | {statistics.median(a):,.2f} [{min(a):,.2f}..{max(a):,.2f}] | {statistics.median(b):,.2f} [{min(b):,.2f}..{max(b):,.2f}] | {change} |"
        )
    return lines


@dataclass
class Config:
    """Stock against patched `rerun server` on the same files."""

    patched: Path
    """B: the patched executable, e.g. target/release/rerun-canonical."""
    out_dir: Path
    """Gets report.json, summary.md and the server logs (and the synthetic recordings without --inputs)."""
    stock: Path = STOCK_SERVER
    """A: the stock `rerun` executable; by default this environment's (conda rerun-sdk)."""
    inputs: Path | None = None
    """Inputs TOML (`Inputs`); default: synthetic recordings written to out_dir/synthetic."""
    repeats: int = 2
    """Runs per side, interleaved A B A B; two or more, so A is compared with A."""
    synthetic_files: int = 200
    synthetic_chunks_per_file: int = 1000


def main(config: Config) -> None:
    """Run the A/B, write the report and the summary, and exit 1 when any query differs."""
    if config.repeats < 2:
        raise ValueError("repeats must be 2 or more: the A/B compares A with A first")
    config.out_dir.mkdir(parents=True, exist_ok=True)
    inputs: Inputs = (
        load_inputs(config.inputs)
        if config.inputs is not None
        else write_synthetic(config.out_dir / "synthetic", files=config.synthetic_files, chunks_per_file=config.synthetic_chunks_per_file)
    )
    runs: list[Run] = []
    for i in range(config.repeats):
        for side, binary in (("A", config.stock), ("B", config.patched)):
            print(f"run {side}{i}: {binary}", flush=True)
            runs.append(measure(side, binary, inputs, config.out_dir / f"server-{side}{i}.log"))
    labelled: list[tuple[str, Run]] = [(f"{run.side}{i // 2}", run) for i, run in enumerate(runs)]
    stock: list[str] = [f"{label}: {name}" for label, run in labelled[1:] if run.side == "A" for name in compare(runs[0].queries, run.queries)]
    patched: list[str] = [f"{label}: {name}" for label, run in labelled if run.side == "B" for name in compare(runs[0].queries, run.queries)]
    report = Report(runs=runs, stock_differences=stock, patched_differences=patched, summary=summarize(runs))
    (config.out_dir / "report.json").write_text(to_json(report) + "\n")
    (config.out_dir / "summary.md").write_text("\n".join(report.summary) + "\n")
    print("\n".join(report.summary))
    print(f"{len(runs[0].queries)} queries per run, {len(runs)} runs")
    print(f"stock against stock: {len(stock)} differences" + "".join(f"\n  {d}" for d in stock))
    print(f"patched against stock: {len(patched)} differences" + "".join(f"\n  {d}" for d in patched))
    if stock or patched:
        raise SystemExit(1)
