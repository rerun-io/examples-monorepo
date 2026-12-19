"""Local stand-in for Hugging Face's `spaces` package (ZeroGPU), enough for the ViewNeXt Space's app.py.

On a ZeroGPU Space, `@spaces.GPU` borrows a GPU for each call. Here the GPU is always attached, so the decorator returns
the function unchanged; `duration` and `size` are accepted and ignored.
"""

from collections.abc import Callable
from typing import Any


def GPU[F: Callable[..., Any]](function: F | None = None, *, duration: object = None, size: str | None = None, **_: object) -> Any:  # noqa: N802 (upstream name)
    """`@spaces.GPU` or `@spaces.GPU(duration=..., size=...)`: the function itself."""
    del duration, size
    if function is not None:
        return function

    def decorate(inner: F) -> F:
        return inner

    return decorate
