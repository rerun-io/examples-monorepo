"""Shared Triton launch helper for pytest-beartype compatibility."""

from __future__ import annotations

import types
from typing import Any


def launch_triton(kernel: Any, grid: tuple[int, ...], *args: Any, **kwargs: Any) -> Any:
    """Launch a Triton kernel, unwrapping pytest-beartype's bound ``JITFunction.__call__`` when active."""
    jit_fn: Any = kernel.__self__ if isinstance(kernel, types.MethodType) else kernel
    return jit_fn[grid](*args, **kwargs)
