"""Supervise an offline RRD export whose native sink can hang on write failure."""

import os
from collections.abc import Callable
from contextlib import suppress
from multiprocessing import get_context
from multiprocessing.connection import Connection, wait
from pathlib import Path
from tempfile import TemporaryDirectory

type RecordingWriter = Callable[[Path, Callable[[], None]], None]


def _write(writer: RecordingWriter, path: Path, finalizing: Connection) -> None:
    with finalizing:
        writer(path, lambda: finalizing.send_bytes(b"closing"))


def export_recording(target: Path, writer: RecordingWriter, *, finalize_timeout_s: float = 60.0) -> None:
    """Run a writer with a bounded sink close and publish only after it exits cleanly.

    The writer calls the supplied callback before it closes the sink, including on
    failure. All scratch files are owned by the parent and disappear on failure.
    The child must close and validate the finished file before returning.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    context = get_context("spawn")
    with TemporaryDirectory(prefix=".slam-export-", dir=target.parent) as work:
        staged = Path(work) / target.name
        receive, send = context.Pipe(duplex=False)
        with receive, send:
            process = context.Process(target=_write, args=(writer, staged, send), name="slam-catalog-export")
            process.start()
            send.close()
            try:
                ready = wait([receive, process.sentinel])
                if receive in ready:
                    with suppress(EOFError):  # the writer may exit before opening the sink
                        receive.recv_bytes()
                process.join(finalize_timeout_s)
                if process.is_alive():
                    raise TimeoutError(f"RRD sink did not finish within {finalize_timeout_s:g} s")
                if process.exitcode != 0:
                    raise RuntimeError(f"RRD export worker failed (exit code {process.exitcode})")
                os.replace(staged, target)
            finally:
                if process.is_alive():
                    process.kill()
                    process.join()
                process.close()
