"""The models of this process, and the GPU that they share with others."""

import fcntl
import gc
import os
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Self

import torch
from minimax_h3.download import FL2V_TURBO, Snapshot, h3_files, lora_path
from minimax_h3.model import H3
from minimax_h3.weights import Lora, Task
from trtkit.streaming import release_pinned

GPU_NEED_GB: float = 26.0
"""Free GPU memory that a run needs."""


RAM_NEED_GB: float = 90.0
"""Free RAM that loading the models needs: they keep about 60 GB."""


HANDOVER_SECONDS: float = 0.2
"""Pause after a turn. The system only wakes the program that waits for the lock; without a pause, this one could take it again."""


class GpuBusyError(RuntimeError):
    """Another program holds the GPU, or the RAM."""


def free_gpu_gb() -> float:
    """GPU memory that this process can get: what is free and what its own allocator keeps."""
    return (torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 2**30


def require_free_gpu(free_gb: float) -> None:
    """Stop with one clear line, before anything is loaded.

    Raises:
        GpuBusyError: If a run does not fit.
    """
    if free_gb < GPU_NEED_GB:
        raise GpuBusyError(
            f"The GPU is too full: this run needs {GPU_NEED_GB:.0f} GB and {free_gb:.1f} GB are free. Close other GPU programs and try again."
        )


def require_free_ram() -> None:
    """Stop with one clear line before the models are loaded.

    Raises:
        GpuBusyError: If they do not fit.
    """
    free_gb: float = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) / 2**20
    if free_gb < RAM_NEED_GB:
        raise GpuBusyError(f"Too little free memory: loading H3 needs {RAM_NEED_GB:.0f} GB and {free_gb:.0f} GB are free.")


def free_gpu() -> None:
    """Give what a finished run held back to other programs; the models are in RAM."""
    gc.collect()
    torch.cuda.empty_cache()


@contextmanager
def gpu_turn(on_stage: Callable[[str], None]) -> Generator[None]:
    """Hold the lock file ``$H3_GPU_LOCK`` for one window, if it is set: programs that share the card take turns with it.

    Between two windows all models are in RAM, so another program gets a free GPU.
    """
    name: str | None = os.environ.get("H3_GPU_LOCK")
    if name is None:
        yield
        return
    with _GpuQueue(Path(name)) as queue:
        while not queue.reached.wait(0.5):
            on_stage("Waiting for another GPU program to end")
        if queue.error is not None:
            raise queue.error
        try:
            yield
        finally:
            free_gpu()
    time.sleep(HANDOVER_SECONDS)


class _GpuQueue:
    """A place in the line for a lock file.

    A thread waits for the lock, so that the run can still be stopped. To ask again and again would not do: the system gives a
    free lock to those who wait for it.
    """

    def __init__(self, path: Path) -> None:
        self.file: IO[str] = path.open("w")
        self.reached: threading.Event = threading.Event()
        self.guard: threading.Lock = threading.Lock()
        self.left: bool = False
        self.error: OSError | None = None
        """Why there will never be a turn."""

    def _wait(self) -> None:
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX)
        except OSError as error:
            self.error = error
        with self.guard:
            self.reached.set()
            if self.left:
                self.file.close()

    def __enter__(self) -> Self:
        threading.Thread(target=self._wait, name="gpu-queue", daemon=True).start()
        return self

    def __exit__(self, *_: object) -> None:
        with self.guard:
            self.left = True
            if self.reached.is_set():
                self.file.close()  # frees the lock; else the thread does it when its turn comes


class Models:
    """One H3: it loads with the first run and stays in RAM; only its transformer changes with the tool."""

    def __init__(self) -> None:
        self._h3: H3 | None = None

    def _with(self, task: Task, lora: Snapshot) -> H3:
        files, loras = h3_files(task), [Lora(lora_path(lora))]
        if self._h3 is None:
            require_free_ram()
            self._h3 = H3(files, loras)
        else:
            self._h3.use(files, loras)
        return self._h3

    @property
    def painter(self) -> H3:
        """H3 for outpainting: the FL2VA transformer with its few-step LoRA."""
        return self._with("fl2va", FL2V_TURBO)

    @property
    def loaded(self) -> bool:
        """Whether the next run of the same tool starts without loading."""
        return self._h3 is not None

    def release(self) -> None:
        """Give the RAM back; the next run loads again."""
        self._h3 = None
        release_pinned()
        free_gpu()
