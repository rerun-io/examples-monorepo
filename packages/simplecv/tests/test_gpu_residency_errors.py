"""A copy count is never a silent zero: CUPTI errors raise at exit, and one counter is active at a time (a fake CUPTI)."""

import ctypes
from collections.abc import Callable
from types import SimpleNamespace

import pytest

from simplecv import gpu_residency
from simplecv.gpu_residency import CopyCounter


def _fake_cupti(next_record_status: int) -> SimpleNamespace:
    """CUPTI's activity API with one completed buffer at flush, whose record read returns ``next_record_status``."""
    callbacks: list[Callable[..., None]] = []

    def register(requested: Callable[..., None], completed: Callable[..., None]) -> int:
        callbacks.extend((requested, completed))
        return 0

    def flush(_flags: int) -> int:
        buffer, size, records = ctypes.c_void_p(), ctypes.c_size_t(), ctypes.c_size_t()
        callbacks[0](ctypes.byref(buffer), ctypes.byref(size), ctypes.byref(records))
        callbacks[1](None, 0, buffer.value, size.value, 64)
        return 0

    def function(result: int) -> Callable[..., int]:
        def call(*_args: object) -> int:
            return result

        return call  # a plain function: the counter sets its ctypes argtypes

    return SimpleNamespace(
        cuptiActivityRegisterCallbacks=register,
        cuptiActivityEnable=function(0),
        cuptiActivityDisable=function(0),
        cuptiActivityFlushAll=flush,
        cuptiGetTimestamp=function(0),
        cuptiActivityGetNextRecord=function(next_record_status),
        cuptiActivityGetNumDroppedRecords=function(0),
    )


def test_a_failed_record_read_raises_instead_of_counting_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_residency, "_load_cupti", lambda: _fake_cupti(7))
    with pytest.raises(OSError, match="incomplete"), CopyCounter():
        pass
    monkeypatch.setattr(gpu_residency, "_load_cupti", lambda: _fake_cupti(12))
    with CopyCounter():  # the failed counter released the process-wide slot
        pass


def test_the_end_of_a_buffer_is_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_residency, "_load_cupti", lambda: _fake_cupti(12))  # CUPTI_ERROR_MAX_LIMIT_REACHED
    with CopyCounter() as copies:
        pass
    assert copies.records == []


def test_a_second_active_counter_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_residency, "_load_cupti", lambda: _fake_cupti(12))
    with CopyCounter(), pytest.raises(OSError, match="another CopyCounter"), CopyCounter():
        pass
