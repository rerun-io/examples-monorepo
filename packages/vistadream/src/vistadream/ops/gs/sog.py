"""The growing scene in the recording as SOG (PlayCanvas's compressed splats): about a seventh of the raw size, at full density.

Encoding takes seconds, so a worker thread does it while the run goes on. The canonical viewer (the app's) draws the SOG;
stock Rerun draws the thinned ``GaussianSplats3D`` preview that is logged at once on the same entity.
"""

import re
import subprocess
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from functools import cache
from pathlib import Path

import rerun as rr
from gsplat_rust_renderer.sog3d import PREVIEW_ROWS, SogSplats3D
from gsplat_rust_renderer.sog_decode import read_sog

from vistadream.ops.gs.basic import Splats, StoredSplats, save_ply


def nvidia_adapter(listing: str) -> str:
    """The NVIDIA GPU's index in the output of ``splat-transform --list-gpus``, or ``cpu`` without one.

    The indices differ between machines, and the first can be the processor's integrated GPU, which the encoder's shaders can crash.
    """
    match: re.Match[str] | None = re.search(r"^\[(\d+)\].*NVIDIA", listing, flags=re.MULTILINE)
    return match.group(1) if match else "cpu"


@cache
def encoding_device() -> str:
    listing: subprocess.CompletedProcess[str] = subprocess.run(["splat-transform", "--list-gpus"], capture_output=True, text=True, check=True)
    return nvidia_adapter(listing.stdout + listing.stderr)


class EncodingStopped(Exception):
    """The run ended before this update was encoded."""


class SplatRecorder:
    """Logs the scene to one entity of the current recording: a preview at once, its SOG when the worker has encoded it.

    One worker, so the updates stay in order. Each carries the time at which it was handed over, so a replay shows it there.
    Leaving the context drops what is not encoded yet; call :meth:`finish` first to keep it.
    """

    def __init__(self, entity: str) -> None:
        self.entity: str = entity
        self.recording: rr.RecordingStream | None = rr.get_data_recording()
        self._worker: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sog")
        self._worker.submit(encoding_device)  # takes a second: have it ready for the first update
        self._updates: list[Future[None]] = []
        self._stop: threading.Event = threading.Event()

    def __enter__(self) -> "SplatRecorder":
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._worker.shutdown(wait=True, cancel_futures=True)

    def log(self, splats: StoredSplats, times: dict[str, float], sog: Path | None = None) -> None:
        """Hand over the scene as it is now.

        Args:
            splats: The scene.
            times: Seconds on each timeline.
            sog: Also keep the encoded file here.

        Raises:
            subprocess.CalledProcessError: When an earlier update could not be encoded.
        """
        self._raise_failures()
        preview: Splats = splats.preview(PREVIEW_ROWS)
        self._set_times(times)
        rr.log(
            self.entity,
            rr.GaussianSplats3D(preview.centers, scales=preview.scales, quaternions=preview.quaternions_xyzw, colors=preview.colors_rgba),
            recording=self.recording,
        )
        self._updates.append(self._worker.submit(self._encode, splats, times, sog))

    def finish(self, check_stop: Callable[[], None]) -> None:
        """Wait until every update is in the recording. ``check_stop`` runs several times a second and may raise."""
        while wait(self._updates, timeout=0.1).not_done:
            check_stop()
        self._raise_failures()

    def _raise_failures(self) -> None:
        for update in self._updates:
            if update.done():
                update.result()

    def _set_times(self, times: dict[str, float]) -> None:
        for timeline, seconds in times.items():
            rr.set_time(timeline, duration=seconds, recording=self.recording)

    def _encode(self, splats: StoredSplats, times: dict[str, float], sog: Path | None) -> None:
        with tempfile.TemporaryDirectory(prefix="vistadream-sog-") as scratch:
            ply: Path = Path(scratch) / "scene.ply"
            encoded: Path = sog or Path(scratch) / "scene.sog"
            save_ply(splats, ply)
            command: list[str] = ["splat-transform", "--gpu", encoding_device(), "--overwrite", "--quiet", str(ply), str(encoded)]
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
                while process.poll() is None:
                    if self._stop.wait(0.05):
                        process.kill()
                        raise EncodingStopped
                if process.returncode != 0:
                    raise subprocess.CalledProcessError(process.returncode, command, output=process.stdout.read() if process.stdout else None)
            rr.reset_time(recording=self.recording)  # this thread's clock: the last update's timelines are not this one's
            self._set_times(times)
            rr.log(self.entity, SogSplats3D(read_sog(encoded)), recording=self.recording)
