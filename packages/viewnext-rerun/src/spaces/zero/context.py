"""`spaces.zero.context`: the per-request ZeroGPU context app.py sets around a render, as a no-op."""

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass(slots=True)
class ZeroGPUContext:
    """The request's ZeroGPU context (which visitor's quota pays). Kept only so app.py can build one."""

    headers: dict[str, str] = field(default_factory=dict)
    """The request headers, lower-cased."""


@contextmanager
def set_context_var(context: ZeroGPUContext) -> Generator[ZeroGPUContext, None, None]:
    """Run the block with `context` set; locally nothing reads it."""
    yield context
