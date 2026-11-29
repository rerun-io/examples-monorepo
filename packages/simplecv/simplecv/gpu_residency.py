"""Count the host <-> device copies a block of code makes: CUPTI's memcpy activity records, read through ctypes.

A GPU-native pipeline proves its frames stay on the GPU by counting copies, not by reading code: every ``cudaMemcpy*``
of any library in the process (torch, torchcodec, TensorRT, ultralytics) lands in CUPTI's activity buffer with its
direction and size. ``CopyCounter`` turns that buffer into :class:`CopyRecord` rows; ``mark`` labels the rows that
follow it, so one counter splits a run by stage.

    with CopyCounter() as copies:
        run_stage()
    assert copies.count("DtoH", min_bytes=1 << 20) == 0  # no frame-sized copy to the host

Records are complete only after the block exits (CUPTI flushes its buffers then); a count is never a silent zero:
any CUPTI error or dropped record makes the exit raise ``OSError``. The counter loads the CUPTI library that ships with
the CUDA toolkit in the environment (``libcupti.so``); without it, ``CopyCounter`` raises ``OSError``. One counter can
be active per process (CUPTI has one set of buffer callbacks, and ``torch.profiler`` uses it too): a second raises.
"""

import ctypes
import sys
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self

CopyKind = Literal["HtoD", "DtoH", "DtoD", "HtoH", "PtoP", "other"]

_ACTIVITY_KIND_MEMCPY: int = 1
"""``CUPTI_ACTIVITY_KIND_MEMCPY``."""
_COPY_KINDS: dict[int, CopyKind] = {1: "HtoD", 2: "DtoH", 8: "DtoD", 9: "HtoH", 10: "PtoP"}
"""``CUpti_ActivityMemcpyKind`` values that matter here; arrays (3-7) count as ``other``."""
_MEMORY_PINNED: int = 2
"""``CUPTI_ACTIVITY_MEMORY_KIND_PINNED``."""
_BUFFER_BYTES: int = 8 << 20
_SUCCESS: int = 0
_MAX_LIMIT_REACHED: int = 12
"""``CUPTI_ERROR_MAX_LIMIT_REACHED``: the buffer has no more records (the normal end of a buffer)."""
_ACTIVE: threading.Lock = threading.Lock()
"""Held by the active counter: CUPTI's activity callbacks are per process."""


class _MemcpyRecord(ctypes.Structure):
    """The leading fields of ``CUpti_ActivityMemcpy*``; they have the same layout in every CUPTI version since 2015."""

    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("copy_kind", ctypes.c_uint8),
        ("src_kind", ctypes.c_uint8),
        ("dst_kind", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("bytes", ctypes.c_uint64),
        ("start", ctypes.c_uint64),
        ("end", ctypes.c_uint64),
        ("device_id", ctypes.c_uint32),
        ("context_id", ctypes.c_uint32),
        ("stream_id", ctypes.c_uint32),
    ]


_REQUESTED = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t))
_COMPLETED = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)


@dataclass(frozen=True, slots=True)
class CopyRecord:
    """One memcpy the GPU executed."""

    kind: CopyKind
    nbytes: int
    pinned: bool
    """The host side of an HtoD/DtoH copy is page-locked (a copy that can overlap compute)."""
    start_ns: int
    """CUPTI timestamp (``cuptiGetTimestamp`` clock)."""
    label: str
    """The last :meth:`CopyCounter.mark` before the copy started ("" before the first)."""
    stream_id: int
    """CUPTI's id of the CUDA stream that ran the copy: a side stream's copies (logging) are off the pipeline's."""


def _load_cupti() -> ctypes.CDLL:
    """The environment's CUPTI (``$PREFIX/lib/libcupti.so*``), else the loader's search path."""
    for candidate in sorted(Path(sys.prefix, "lib").glob("libcupti.so*")):
        return ctypes.CDLL(str(candidate))
    return ctypes.CDLL("libcupti.so")


@dataclass
class CopyCounter:
    """CUPTI memcpy records of everything the process runs while the counter is active (a context manager)."""

    records: list[CopyRecord] = field(default_factory=list)
    """Every copy, in completion-buffer order, once the block has exited."""
    _marks: list[tuple[int, str]] = field(default_factory=list)
    _raw: list[tuple[int, int, int, int, int]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _buffers: dict[int, ctypes.Array[ctypes.c_char]] = field(default_factory=dict)
    _callbacks: tuple[object, ...] = ()
    _cupti: Any = None
    _errors: list[str] = field(default_factory=list)
    """CUPTI failures seen in the callbacks (raised at exit: a callback cannot raise through ctypes)."""

    def __enter__(self) -> Self:
        if not _ACTIVE.acquire(blocking=False):
            raise OSError("another CopyCounter is active in this process (CUPTI has one set of activity callbacks)")
        try:
            self._start()
        except BaseException:
            _ACTIVE.release()
            raise
        return self

    def _start(self) -> None:
        cupti: Any = _load_cupti()  # the CUPTI library (a stand-in in tests)
        cupti.cuptiGetTimestamp.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        cupti.cuptiActivityGetNextRecord.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]

        def requested(buffer, size, max_records) -> None:  # noqa: ANN001 (ctypes pointers)
            block: ctypes.Array[ctypes.c_char] = ctypes.create_string_buffer(_BUFFER_BYTES)
            address: int = ctypes.addressof(block)
            with self._lock:
                self._buffers[address] = block
            buffer[0] = address
            size[0] = _BUFFER_BYTES
            max_records[0] = 0

        def completed(_context, _stream, buffer, _size, valid) -> None:  # noqa: ANN001
            record = ctypes.c_void_p(None)
            rows: list[tuple[int, int, int, int, int]] = []
            status: int = _SUCCESS
            while valid and (status := cupti.cuptiActivityGetNextRecord(buffer, valid, ctypes.byref(record))) == _SUCCESS:
                memcpy: _MemcpyRecord = ctypes.cast(record, ctypes.POINTER(_MemcpyRecord)).contents
                if memcpy.kind == _ACTIVITY_KIND_MEMCPY:
                    pinned: int = int(_MEMORY_PINNED in (memcpy.src_kind, memcpy.dst_kind))
                    rows.append((memcpy.copy_kind, memcpy.bytes, pinned, memcpy.start, memcpy.stream_id))
            dropped = ctypes.c_size_t(0)
            dropped_status: int = cupti.cuptiActivityGetNumDroppedRecords(_context, _stream, ctypes.byref(dropped))
            with self._lock:
                self._raw.extend(rows)
                self._buffers.pop(buffer, None)
                if valid and status not in (_SUCCESS, _MAX_LIMIT_REACHED):
                    self._errors.append(f"cuptiActivityGetNextRecord returned {status}")
                if dropped_status != _SUCCESS or dropped.value:
                    self._errors.append(f"CUPTI dropped {dropped.value} records (status {dropped_status})")

        cupti.cuptiActivityGetNumDroppedRecords.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_size_t)]
        self._callbacks = (_REQUESTED(requested), _COMPLETED(completed))
        if cupti.cuptiActivityRegisterCallbacks(*self._callbacks) != _SUCCESS:
            raise OSError("CUPTI refused the activity callbacks (is torch.profiler active?)")
        if cupti.cuptiActivityEnable(_ACTIVITY_KIND_MEMCPY) != _SUCCESS:
            raise OSError("CUPTI cannot record memcpy activity in this process")
        self._cupti = cupti

    def mark(self, label: str) -> None:
        """Copies that start from now on carry ``label`` (a stage name)."""
        if self._cupti is None:
            raise RuntimeError("mark() needs an active counter")
        now = ctypes.c_uint64(0)
        if self._cupti.cuptiGetTimestamp(ctypes.byref(now)) != _SUCCESS:
            raise OSError("cuptiGetTimestamp failed")
        self._marks.append((now.value, label))

    def __exit__(self, _type: type[BaseException] | None, _value: BaseException | None, _traceback: TracebackType | None) -> None:
        cupti: Any = self._cupti
        if cupti is None:
            return
        try:
            # CUPTI_ACTIVITY_FLAG_FLUSH_FORCED: also the records of the buffer in use.
            for name, status in (("flush", cupti.cuptiActivityFlushAll(1)), ("disable", cupti.cuptiActivityDisable(_ACTIVITY_KIND_MEMCPY))):
                if status != _SUCCESS:
                    self._errors.append(f"cuptiActivity {name} returned {status}")
        finally:
            self._cupti = None
            _ACTIVE.release()
        if self._errors:
            raise OSError(f"the copy count is incomplete: {'; '.join(self._errors)}")
        marks: list[tuple[int, str]] = sorted(self._marks)
        with self._lock:
            raw = sorted(self._raw, key=lambda row: row[3])
        index: int = 0
        label: str = ""
        for copy_kind, nbytes, pinned, start, stream_id in raw:
            while index < len(marks) and marks[index][0] <= start:
                label = marks[index][1]
                index += 1
            self.records.append(CopyRecord(_COPY_KINDS.get(copy_kind, "other"), int(nbytes), bool(pinned), int(start), label, int(stream_id)))

    def count(self, kind: CopyKind, *, min_bytes: int = 0, label: str | None = None) -> int:
        """Copies of ``kind`` of at least ``min_bytes``, in stage ``label`` (None: any)."""
        return sum(1 for r in self.records if r.kind == kind and r.nbytes >= min_bytes and (label is None or r.label == label))

    def summary(self, min_bytes: int = 1 << 20) -> dict[str, dict[str, tuple[int, int]]]:
        """Per stage label, per kind: (copies, bytes) of the copies of at least ``min_bytes`` (frame-sized by default)."""
        counts: Counter[tuple[str, str]] = Counter()
        sizes: Counter[tuple[str, str]] = Counter()
        for record in self.records:
            if record.nbytes >= min_bytes:
                counts[(record.label, record.kind)] += 1
                sizes[(record.label, record.kind)] += record.nbytes
        result: dict[str, dict[str, tuple[int, int]]] = {}
        for (label, kind), number in counts.items():
            result.setdefault(label, {})[kind] = (number, sizes[(label, kind)])
        return result
