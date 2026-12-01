import threading
import time

from handtrack.data.rrd_frames import prefetched


def test_prefetched_keeps_the_input_order_and_bounds_the_work_in_flight() -> None:
    lock = threading.Lock()
    running: list[int] = [0]
    peak: list[int] = [0]

    def work(item: int) -> int:
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        time.sleep(0.01 * (item % 3))  # later items can finish first
        with lock:
            running[0] -= 1
        return item * item

    assert list(prefetched(list(range(20)), work, threads=4, ahead=6)) == [i * i for i in range(20)]
    assert peak[0] <= 4
