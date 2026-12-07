"""Start the multiprocessing forkserver early, with its modules preloaded and one BLAS/OpenMP thread for every process it forks;
and ``RestartingPool``, the worker pool whose crashed worker fails only its own task.

Standard library only, so a command can start the forkserver before its own heavy imports: the forkserver then imports its
modules while the command imports its own (``tools/apps/ingest.py``). Each worker forks from the forkserver with those
modules already imported, and no worker inherits the command's threads, GPU or sockets.
"""

import os
import threading
from collections import deque
from collections.abc import Callable
from concurrent import futures
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from importlib import import_module
from multiprocessing import forkserver, get_context
from typing import Any

THREAD_VARIABLES: tuple[str, ...] = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
"""One thread each in the forked workers: a worker otherwise starts a pool the size of the machine for small matmuls (GSI
projections: 8 workers took 21x longer at a load of 42). The forkserver reads them once, when it starts."""


def start(preload: list[str]) -> None:
    """Start the forkserver now (a no-op when it runs), preloading ``preload``; this process keeps its own thread settings."""
    get_context("forkserver").set_forkserver_preload(preload)
    saved: dict[str, str | None] = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    os.environ.update(dict.fromkeys(THREAD_VARIABLES, "1"))
    try:
        forkserver.ensure_running()
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def call(target: str, *args: object) -> Any:
    """Run ``target`` (``"package.module:function"``) with ``args`` in a forked worker. A pool's caller passes this function
    and a name, so it never imports the worker's module itself (the GPU fit's somafit stays out of the command's process); the
    result is whatever ``target`` returns."""
    module, name = target.split(":")
    return getattr(import_module(module), name)(*args)


class RestartingPool(Executor):
    """``count`` worker processes, each a one-process ``ProcessPoolExecutor`` that runs one task at a time; the other tasks wait
    here. A worker that dies (a segfault, ``os._exit``) breaks only its own pool, so only the task it ran fails
    (``BrokenProcessPool``) and that pool is replaced; one shared ``ProcessPoolExecutor`` would instead fail every pending task
    and refuse new ones. A worker found dead while idle (an OOM kill between tasks) is replaced before its next task, which
    then runs: it never ran on the dead one. ``shutdown`` keeps ``Executor``'s contract: no task after it, and the queued tasks
    run first unless ``cancel_futures``."""

    def __init__(self, count: int, make_pool: Callable[[], ProcessPoolExecutor]) -> None:
        self.make_pool: Callable[[], ProcessPoolExecutor] = make_pool
        """A new one-process pool (its initializer runs in the new worker)."""
        self.pools: list[ProcessPoolExecutor] = [make_pool() for _ in range(count)]
        self.broken: list[ProcessPoolExecutor] = []
        """Replaced pools, shut down with the rest (never from their own management thread)."""
        self.idle: list[int] = list(range(count))
        self.waiting: deque[tuple[Future[Any], Callable[..., Any], tuple[object, ...]]] = deque()
        self.unfinished: set[Future[Any]] = set()
        """Every task submitted and not done yet, waiting or running."""
        self.closed: bool = False
        self.restarts: int = 0
        """Workers replaced after they died."""
        self.lock: threading.Lock = threading.Lock()

    def submit[**P, T](self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Future[T]:
        """Queue ``fn(*args)``; it runs once a worker is free.

        Raises:
            RuntimeError: The pool was shut down.
        """
        if kwargs:
            raise TypeError("RestartingPool.submit takes positional arguments only")
        outer: Future[T] = Future()
        with self.lock:
            if self.closed:
                raise RuntimeError("cannot schedule new futures after shutdown")
            self.waiting.append((outer, fn, args))
            self.unfinished.add(outer)
        outer.add_done_callback(self.unfinished.discard)
        self.dispatch()
        return outer

    def replace(self, slot: int) -> ProcessPoolExecutor:
        """Retire the slot's broken pool and give the slot a new worker (call under ``lock``)."""
        self.broken.append(self.pools[slot])
        self.pools[slot] = self.make_pool()
        self.restarts += 1
        return self.pools[slot]

    def dispatch(self) -> None:
        """Hand each idle worker the next waiting task."""
        while True:
            with self.lock:
                if not self.idle or not self.waiting:
                    return
                slot: int = self.idle.pop()
                outer, fn, args = self.waiting.popleft()
                pool: ProcessPoolExecutor = self.pools[slot]
            if not outer.set_running_or_notify_cancel():
                with self.lock:
                    self.idle.append(slot)
                continue
            try:
                try:
                    inner: Future[Any] = pool.submit(fn, *args)
                except BrokenProcessPool:  # the worker died while idle: the task never ran, so it runs on a new one
                    with self.lock:
                        pool = self.replace(slot)
                    inner = pool.submit(fn, *args)
            except BaseException as error:  # noqa: BLE001 — handed to the task's future (a pool shut down, a task that does not pickle)
                outer.set_exception(error)
                with self.lock:
                    self.idle.append(slot)
                continue
            inner.add_done_callback(partial(self.finished, slot, outer))

    def finished(self, slot: int, outer: Future[Any], inner: Future[Any]) -> None:
        """Pass the task's outcome on; replace the worker's pool when the worker died; start the next task."""
        error: BaseException | None = inner.exception()
        with self.lock:
            if isinstance(error, BrokenProcessPool):
                self.replace(slot)
            self.idle.append(slot)
        if error is None:
            outer.set_result(inner.result())
        else:
            outer.set_exception(error)
        self.dispatch()

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """Refuse new tasks; cancel the waiting ones (``cancel_futures``) or, with ``wait``, let them run; then shut every
        worker pool down, all at once (each waits for its own worker to exit)."""
        with self.lock:
            self.closed = True
            cancelled: list[tuple[Future[Any], Callable[..., Any], tuple[object, ...]]] = list(self.waiting) if cancel_futures else []
            if cancel_futures:
                self.waiting.clear()
        for outer, _, _ in cancelled:
            outer.cancel()
        if wait:
            futures.wait(list(self.unfinished))
        stoppers: list[threading.Thread] = [
            threading.Thread(target=partial(pool.shutdown, wait=wait, cancel_futures=cancel_futures)) for pool in [*self.pools, *self.broken]
        ]
        for stopper in stoppers:
            stopper.start()
        for stopper in stoppers:
            stopper.join()
