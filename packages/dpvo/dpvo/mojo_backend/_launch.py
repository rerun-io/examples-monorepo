"""The one place that calls the Mojo extension: device dispatch, runtimes and tensor specs.

CPU tensors run the CPU loops on the Mojo thread pool. CUDA tensors run on PyTorch's current
stream, asynchronously.

The runtimes are lietorch-mojo's (`lietorch_mojo.backends._runtime`): the Mojo structs can be
registered as Python types by one extension only, so both extensions share one runtime per device.
"""

from collections.abc import Sequence

import torch
from lietorch_mojo.backends import _current_raw_stream, _runtime
from torch import Tensor


def launch(op: str, scalars: tuple[int | float, ...], tensors: Sequence[Tensor]) -> None:
    """Run Mojo op `op` on `tensors` (contiguous, on one device) with the op's `scalars` (see _dpvo_mojo.mojo)."""
    # Imported here, so importing the package (and collecting tests) needs no built kernel.
    from dpvo.mojo_backend import _dpvo_mojo as _ext

    device: torch.device = tensors[0].device
    for t in tensors:
        if t.device != device:
            raise ValueError(f"dpvo.mojo_backend.{op}: tensors on {device} and {t.device}")
        if not t.is_contiguous():
            raise ValueError(f"dpvo.mojo_backend.{op}: tensors must be contiguous")
    match device.type:
        case "cpu":
            specs = tuple((t.data_ptr(), *t.shape) for t in tensors)
            getattr(_ext, f"{op}_cpu")(_runtime(False), (0, *scalars), specs)
        case "cuda":
            if (device.index or 0) != 0:
                raise RuntimeError(f"dpvo.mojo_backend runs on cuda:0 only, got {device}")
            specs = tuple((t.data_ptr(), *t.shape) for t in tensors)
            getattr(_ext, f"{op}_gpu")(_runtime(True), (_current_raw_stream(0), *scalars), specs)
        case _:
            raise RuntimeError(f"dpvo.mojo_backend supports CPU and CUDA tensors, got {device}")
