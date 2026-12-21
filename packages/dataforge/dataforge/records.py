"""Typed record boundaries shared by dataset readers: one decode door that names the source on failure.

Records go through pyserde. A release pickle goes through ``NumpyOnlyUnpickler`` first, so it cannot run code. A numeric CSV table (an MPS trajectory, a timesync file) is a stream of rows, so
``read_csv_columns`` parses only the named columns into typed Arrow arrays instead (CSV has no pyserde codec, and
``DictReader`` + ``from_dict`` per row is ~80x slower on a 250k-row trajectory)."""

import io
import pickle
from pathlib import Path
from types import GenericAlias
from typing import Any, Literal, TypeVar
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
from jaxtyping import Float64
from numpy import ndarray
from serde import SerdeError, from_dict
from serde.json import from_json
from serde.yaml import from_yaml
from yaml import YAMLError

SourceT = TypeVar("SourceT")
PICKLE_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {(module, name) for module in ("numpy.core.multiarray", "numpy._core.multiarray") for name in ("_reconstruct", "scalar")}
    | {(module, "_frombuffer") for module in ("numpy.core.numeric", "numpy._core.numeric")}
    | {("numpy", "dtype"), ("numpy", "ndarray")}
)
"""Everything a release pickle may build besides plain containers: numpy arrays and scalars (numpy 1 wrote ``numpy.core``,
numpy 2 writes ``numpy._core``)."""


class NumpyOnlyUnpickler(pickle.Unpickler):
    """Unpickles plain containers and numpy arrays only: a pickle naming any other global is refused, not run."""

    def find_class(self, module: str, name: str) -> object:
        if (module, name) not in PICKLE_GLOBALS:
            raise pickle.UnpicklingError(f"the pickle refers to {module}.{name}, which is not a numpy type")
        return super().find_class(module, name)


def decode(  # noqa: UP047 — beartype requires legacy generics
    cls: type[SourceT] | GenericAlias, text: str, *, source: str, fmt: Literal["json", "yaml"] = "json", redact: str | None = None
) -> SourceT:
    """Decode one record, naming ``source`` on parser, schema and ``__post_init__`` (``ValueError``) errors.

    With ``redact`` set the error names only that description and the error type: pyserde's message quotes the
    rejected value, which must not leak when the document holds secrets (signed URLs).
    """
    try:
        return from_json(cls, text) if fmt == "json" else from_yaml(cls, text)
    except (SerdeError, ValueError, YAMLError) as error:  # ValueError covers json.JSONDecodeError
        if redact is not None:
            raise ValueError(f"{source}: {redact} ({type(error).__name__})") from None
        raise ValueError(f"{source}: {error}") from error


def decode_values(cls: type[SourceT], values: dict[str, Any], *, source: Path | str) -> SourceT:  # noqa: UP047 — beartype requires legacy generics
    """One record from already-parsed values (an npz, a pickle, a CSV row, a message; ``from_dict``'s own ``dict[str, Any]``),
    naming ``source`` on schema and ``__post_init__`` (``ValueError``) errors."""
    try:
        return from_dict(cls, values)
    except (SerdeError, ValueError) as error:
        raise ValueError(f"{source}: {error}") from error


def unpickle(payload: bytes, origin: str) -> object:
    """A release pickle through ``NumpyOnlyUnpickler``, naming ``origin`` when it is malformed or refers to a non-numpy global."""
    try:
        return NumpyOnlyUnpickler(io.BytesIO(payload)).load()
    except (pickle.UnpicklingError, EOFError, ValueError) as error:
        raise ValueError(f"{origin}: {error}") from error


def read_json(path: Path, cls: type[SourceT] | GenericAlias, *, text: str | None = None) -> SourceT:  # noqa: UP047 — beartype requires legacy generics
    """Decode a JSON record file (or its already-read ``text``), naming the file on errors."""
    return decode(cls, path.read_text() if text is None else text, source=str(path))


def read_member(archive: ZipFile, member: str, cls: type[SourceT], *, fmt: Literal["json", "yaml"] = "yaml") -> SourceT:  # noqa: UP047 — beartype requires legacy generics
    """Decode one archive member, naming ``<archive>:<member>`` on errors."""
    return decode(cls, archive.read(member).decode(), source=f"{archive.filename}:{member}", fmt=fmt)


def read_csv_columns(path: Path, columns: dict[str, pa.DataType]) -> pa.Table:
    """Only ``columns`` of a headed CSV, each parsed to its Arrow type, in the order of ``columns``.

    Empty and ``nan`` float cells read as NaN. A missing column, a cell that does not parse as its type (``0.5`` in an
    int64 column) and an empty integer cell raise ``ValueError`` naming ``path``.
    """
    try:
        table: pa.Table = pacsv.read_csv(path, convert_options=pacsv.ConvertOptions(include_columns=list(columns), column_types=columns))
    except (pa.ArrowInvalid, pa.ArrowKeyError) as error:
        raise ValueError(f"{path}: {error}") from error
    for name, kind in columns.items():
        if pa.types.is_integer(kind) and table.column(name).null_count:
            raise ValueError(f"{path}: {name} has empty cells")
    return table


_FLAT_CSV_READ_OPTS: pacsv.ReadOptions = pacsv.ReadOptions(
    autogenerate_column_names=True,
    block_size=64 * 1024 * 1024,
    use_threads=False,
)


def read_csv_float_matrix(
    csv_bytes: bytes,
    *,
    n_cols: int,
    expected_rows: int,
    null_values: list[str] | None = None,
    allow_nulls: bool = False,
    context: str = "CSV float matrix",
) -> Float64[ndarray, "r c"]:
    """Parse headerless numeric CSV bytes into a contiguous ``Float64[ndarray, "r c"]`` via Arrow C++.

    Always parses as IEEE-754 float64 so downstream float32 casts match Python ``json.loads`` bit-for-bit.
    """
    if expected_rows == 0:
        return np.empty((0, n_cols), dtype=np.float64)
    if not csv_bytes:
        raise ValueError(f"{context}: expected {expected_rows} x {n_cols}, got empty buffer")
    if not csv_bytes.endswith(b"\n"):
        csv_bytes = csv_bytes + b"\n"
    conv: pacsv.ConvertOptions = pacsv.ConvertOptions(
        column_types={f"f{i}": pa.float64() for i in range(n_cols)},
        null_values=null_values,
        strings_can_be_null=allow_nulls,
    )
    try:
        table: pa.Table = pacsv.read_csv(pa.py_buffer(csv_bytes), read_options=_FLAT_CSV_READ_OPTS, convert_options=conv)
    except pa.ArrowInvalid as error:
        raise ValueError(f"{context}: {error}") from error
    if table.num_rows != expected_rows or table.num_columns != n_cols:
        raise ValueError(f"{context}: expected {expected_rows} x {n_cols}, got {table.num_rows} x {table.num_columns}")
    if table.column(0).num_chunks > 1:
        table = table.combine_chunks()
    out: Float64[ndarray, "r c"] = np.empty((expected_rows, n_cols), dtype=np.float64)
    for col_idx in range(n_cols):
        arr: pa.Array = table.column(col_idx).chunk(0)
        if arr.null_count == 0:
            out[:, col_idx] = np.frombuffer(arr.buffers()[1], dtype=np.float64, count=len(arr), offset=arr.offset * 8)
        elif not allow_nulls:
            raise ValueError(f"{context}: found null")
        else:
            out[:, col_idx] = arr.to_numpy(zero_copy_only=False)
    return out
