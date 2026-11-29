"""Hand GPU tensors to another thread's CUDA stream without a host sync, and keep them alive until it is done.

A pipeline that logs (or encodes, or copies to the host) beside its own work must not wait for that work, and the
consumer must not read a tensor before the producer's kernels have written it. A :class:`DeviceHandoff` records an
event on the producer's current stream; the consumer, on its own stream (:func:`side_stream`), makes that stream wait
for the event and registers the tensors with it, so the caching allocator does not reuse their memory while the
consumer's kernels still read it. Neither side blocks the host.

    handoff = DeviceHandoff.of(frames)            # producer thread, after the kernels that write ``frames``
    executor.submit(consume, handoff)             # the consumer thread runs on its own stream
    ...
    (frames,) = handoff.take()                    # consumer: its stream now waits for the producer's kernels
"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class DeviceHandoff:
    """Tensors (any device) and, for CUDA ones, the event their producer recorded after writing them."""

    tensors: tuple[Tensor, ...]
    event: torch.cuda.Event | None

    @classmethod
    def of(cls, *tensors: Tensor) -> "DeviceHandoff":
        """Hand over ``tensors`` as the calling thread's current stream will have written them."""
        event: torch.cuda.Event | None = None
        if any(tensor.is_cuda for tensor in tensors):
            event = torch.cuda.Event()
            event.record()
        return cls(tensors, event)

    def take(self) -> tuple[Tensor, ...]:
        """The tensors, safe to read on the calling thread's current stream (which first waits for the producer)."""
        if self.event is not None:
            stream: torch.cuda.Stream = torch.cuda.current_stream()
            stream.wait_event(self.event)
            for tensor in self.tensors:
                if tensor.is_cuda:
                    tensor.record_stream(stream)
        return self.tensors


def side_stream() -> None:
    """Make a new CUDA stream current on the calling thread (a thread pool's ``initializer``), so its GPU work queues
    beside the pipeline's default stream instead of behind it; no-op without CUDA."""
    if torch.cuda.is_available():
        torch.cuda.set_stream(torch.cuda.Stream())


__all__ = ("DeviceHandoff", "side_stream")
