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

import logging
from dataclasses import dataclass

import torch
from torch import Tensor

logger: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DeviceHandoff:
    """Tensors on one device and, for CUDA ones, the event their producer recorded after writing them."""

    tensors: tuple[Tensor, ...]
    event: torch.cuda.Event | None
    device: torch.device | None
    """The CUDA device of the tensors (None: none is on a GPU)."""

    @classmethod
    def of(cls, *tensors: Tensor) -> "DeviceHandoff":
        """Hand over ``tensors`` as their device's current stream (on the calling thread) will have written them.

        Raises:
            ValueError: If the CUDA tensors are on more than one device.
        """
        devices: set[torch.device] = {tensor.device for tensor in tensors if tensor.is_cuda}
        if len(devices) > 1:
            raise ValueError(f"a hand-off is on one device, got {sorted(map(str, devices))}")
        if not devices:
            return cls(tensors, None, None)
        (device,) = devices
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(device))
        return cls(tensors, event, device)

    def take(self) -> tuple[Tensor, ...]:
        """The tensors, safe to read on the calling thread's current stream of their device (which first waits for the
        producer); their memory stays allocated until that stream's work on them is done."""
        if self.event is not None:
            stream: torch.cuda.Stream = torch.cuda.current_stream(self.device)
            stream.wait_event(self.event)
            for tensor in self.tensors:
                if tensor.is_cuda:
                    tensor.record_stream(stream)
        return self.tensors


def side_stream() -> None:
    """Make a new CUDA stream current on the calling thread for every visible GPU (a thread pool's ``initializer``),
    so its GPU work queues beside the pipeline's streams instead of behind them; no-op without CUDA. When a stream
    cannot be made (the GPU is out of memory for a new context), the thread keeps the default stream and says so:
    a logging thread must not fail its pool for that."""
    if not torch.cuda.is_available():
        return
    try:
        current: int = torch.cuda.current_device()
        for index in range(torch.cuda.device_count()):
            torch.cuda.set_stream(torch.cuda.Stream(device=index))
        torch.cuda.set_device(current)
    except RuntimeError as error:
        logger.warning("no side CUDA stream for this thread, it uses the default stream: %s", error)


__all__ = ("DeviceHandoff", "side_stream")
