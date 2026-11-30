"""Bounded single-producer queue for optional SLAM telemetry."""

from collections.abc import Callable
from queue import Full, Queue
from threading import Thread

from rerun.error_utils import catch_and_log_exceptions


class StageWorker[Packet]:
    """Drop the newest packet on overflow. Only shutdown waits for the writer."""

    def __init__(self, consume: Callable[[Packet], None], capacity: int) -> None:
        if capacity < 1:
            raise ValueError("telemetry queue capacity must be positive")
        self.queue: Queue[Packet | None] = Queue(maxsize=capacity)
        self.failure: BaseException | None = None
        self.dropped: int = 0
        self.thread: Thread = Thread(target=self._write, args=(consume,), name="slam-rrd")
        self.thread.start()

    def has_room(self) -> bool:
        """One producer reserves work before reading a snapshot; only the consumer can shrink the queue."""
        if self.failure is None and not self.queue.full():
            return True
        self.dropped += 1
        return False

    @property
    def full(self) -> bool:
        """Whether another producer packet would have to be discarded."""
        return self.queue.full()

    def submit(self, packet: Packet) -> bool:
        """Enqueue without waiting."""
        try:
            self.queue.put_nowait(packet)
        except Full:
            self.dropped += 1
            return False
        return True

    def close(self) -> None:
        """Drain after tracking and propagate any SDK failure before publication."""
        if self.thread.is_alive():
            self.queue.put(None)
            self.thread.join()
        if self.failure is not None:
            raise self.failure

    def _write(self, consume: Callable[[Packet], None]) -> None:
        while (packet := self.queue.get()) is not None:
            if self.failure is None:
                try:
                    with catch_and_log_exceptions(strict=True):
                        consume(packet)
                except BaseException as error:
                    self.failure = error
