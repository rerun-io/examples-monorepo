"""LoopMap's Triton path in FP16 for the time of one call.

LoopMap computes in bfloat16 wherever the GPU has it and offers no choice, so its answer is replaced while an FP16 call runs.
Imported only for such a call: a process that never asks for FP16 keeps LoopMap untouched.
"""

import threading
from collections.abc import Generator
from contextlib import contextmanager

import torch
from loopmap.models.accelerated import schedule

_loopmaps_choice = schedule.device_compute_dtype
_this_thread = threading.local()
_lock = threading.Lock()
_running: set[object] = set()
"""The FP16 calls of all threads. The first one changes the shared state and the last one puts it back, whatever their order."""
_accumulation_before: bool = False


def _choice_of_this_thread(device: torch.device | None) -> torch.dtype | None:
    return torch.float16 if getattr(_this_thread, "in_fp16", False) else _loopmaps_choice(device)


@contextmanager
def loopmap_in_fp16() -> Generator[None]:
    """Let LoopMap calls of this thread compute in FP16, with matrix products that also accumulate in FP16.

    LoopMap calls of other threads keep bfloat16. The accumulation switch is one for the whole process: while an FP16 call
    runs, FP16 matrix products of other models in other threads accumulate in FP16 too. bfloat16 products do not read it.
    """
    global _accumulation_before
    matmul = torch.backends.cuda.matmul
    call: object = object()
    in_fp16_before: bool = getattr(_this_thread, "in_fp16", False)
    try:
        with _lock:
            if not _running:
                _accumulation_before = bool(matmul.allow_fp16_accumulation)
            _running.add(call)
            schedule.device_compute_dtype = _choice_of_this_thread
            matmul.allow_fp16_accumulation = True
        _this_thread.in_fp16 = True
        yield
    finally:
        _this_thread.in_fp16 = in_fp16_before
        with _lock:
            if call in _running:
                _running.remove(call)
                if not _running:
                    schedule.device_compute_dtype = _loopmaps_choice
                    matmul.allow_fp16_accumulation = _accumulation_before
