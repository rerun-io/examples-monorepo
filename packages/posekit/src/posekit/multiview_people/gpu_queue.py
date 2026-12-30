"""Take turns on a GPU that several programs share: a lock file, and the queue in front of it."""

import os
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

POLL_SECONDS: float = 0.2
"""How often a waiting job says where it stands."""


def jobs_ahead(locks: str, file: os.stat_result, pid: int) -> int | None:
    """How many jobs hold a lock file or stand in its queue before process ``pid``; None when the kernel's list does not tell.

    ``locks`` is ``/proc/locks``: the holder's line, then its waiters in the order of the queue, marked ``->``.
    """
    name: str = f"{os.major(file.st_dev):02x}:{os.minor(file.st_dev):02x}:{file.st_ino}"
    queue: list[str] = [fields[-4] for line in locks.splitlines() if name in (fields := line.split())]
    return queue.index(str(pid)) if str(pid) in queue else None


def waiting_line(ahead: int | None) -> str:
    """What the page says while a run waits."""
    if not ahead:
        return "Waiting for the GPU"
    return f"Waiting for the GPU: {ahead} job{'s' if ahead > 1 else ''} ahead"


@contextmanager
def gpu_turn(lock: Path | None, say: Callable[[str], None]) -> Iterator[None]:
    """Hold the machine's GPU lock; while others have it, stand in its queue and say so.

    The ``flock`` program waits on our open file, so the lock is ours when it ends. Unlike polling, that keeps a place in the
    queue, and unlike a blocking call in this thread, ``say`` can end the wait by raising.
    """
    if lock is None:
        yield
        return
    file: int = os.open(lock, os.O_RDWR | os.O_CREAT, 0o664)
    try:
        queue: subprocess.Popen[bytes] = subprocess.Popen(["flock", "--exclusive", str(file)], pass_fds=[file])
        try:
            while queue.poll() is None:
                say(waiting_line(jobs_ahead(Path("/proc/locks").read_text(), os.fstat(file), queue.pid)))
                time.sleep(POLL_SECONDS)
        finally:
            queue.kill()
            queue.wait()
        if queue.returncode != 0:
            raise RuntimeError(f"cannot lock {lock}: flock ended with {queue.returncode}")
        yield
    finally:
        os.close(file)
