"""``forkserver.RestartingPool``: a worker that dies fails only the task it ran, and is replaced; one that dies idle is replaced
before its next task; shutdown drains the queue and refuses new tasks."""

import os
import signal
import time
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from multiprocessing import get_context

import pytest

from dataforge import forkserver


def exit_on_three(value: int) -> int:
    """A worker task that kills its worker process on ``3``."""
    if value == 3:
        time.sleep(0.2)  # its siblings are running meanwhile
        os._exit(1)
    time.sleep(0.05)
    return value * 2


def test_a_worker_that_dies_fails_only_its_task_and_is_replaced() -> None:
    """One shared ProcessPoolExecutor would fail every pending task with BrokenProcessPool, and refuse new ones."""
    forkserver.start([])
    with forkserver.RestartingPool(2, partial(ProcessPoolExecutor, 1, mp_context=get_context("forkserver"))) as pool:
        futures: list[Future[object]] = [pool.submit(exit_on_three, value) for value in range(8)]
        outcomes: list[object] = [future.exception() or future.result() for future in futures]
        assert pool.submit(exit_on_three, 10).result() == 20, "the pool still takes work after the crash"
        assert pool.restarts == 1
    assert isinstance(outcomes[3], BrokenProcessPool)
    assert [outcome for index, outcome in enumerate(outcomes) if index != 3] == [0, 2, 4, 8, 10, 12, 14]


def test_a_worker_killed_while_idle_is_replaced_and_its_next_task_runs() -> None:
    """An OOM kill between tasks: the next task on that slot must not fail (the dead pool used to stay in the slot)."""
    forkserver.start([])
    with forkserver.RestartingPool(2, partial(ProcessPoolExecutor, 1, mp_context=get_context("forkserver"))) as pool:
        workers: set[int] = {pool.submit(os.getpid).result() for _ in range(6)}
        os.kill(min(workers), signal.SIGKILL)
        deadline: float = time.monotonic() + 10.0
        while not any(executor._broken for executor in pool.pools) and time.monotonic() < deadline:  # the pool notices the death
            time.sleep(0.02)
        outcomes: list[object] = [future.exception() or "ok" for future in [pool.submit(os.getpid) for _ in range(10)]]
        assert outcomes == ["ok"] * 10 and pool.restarts == 1


def test_shutdown_runs_the_queued_tasks_and_refuses_new_ones() -> None:
    forkserver.start([])
    pool: forkserver.RestartingPool = forkserver.RestartingPool(1, partial(ProcessPoolExecutor, 1, mp_context=get_context("forkserver")))
    queued: list[Future[int]] = [pool.submit(exit_on_three, value) for value in (1, 2, 4, 5)]
    pool.shutdown()
    assert [future.result() for future in queued] == [2, 4, 8, 10], "Executor.shutdown(wait=True): the queue drains first"
    with pytest.raises(RuntimeError, match="after shutdown"):
        pool.submit(exit_on_three, 1)
