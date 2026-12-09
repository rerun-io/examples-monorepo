"""NVENC AV1 through an ffmpeg child: shared encoder slots, session-clash retries, raw frames piped in and IVF samples out.

Moved from ``dataforge.video_encoding`` (which re-exports every name here) so packages without dataforge, such as
prompt-da's ``DepthVideoStream`` writer, encode the same way and wait in the same machine-wide slots. The environment
variable and slot directory keep their dataforge names: every process on the machine shares one pool.
"""

import contextlib
import fcntl
import functools
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from pathlib import Path

FFMPEG_ENV: str = "DATAFORGE_FFMPEG"
"""Names the ffmpeg binary to encode with, before ``PATH``."""
NVENC_SLOTS_ENV: str = "DATAFORGE_NVENC_SLOTS"
"""Caps the encoder sessions open at once (the GPU driver's limit)."""


def resolve_ffmpeg() -> Path:
    """Locate the ffmpeg to encode with: ``DATAFORGE_FFMPEG`` first, then ``PATH``."""
    override: str | None = os.environ.get(FFMPEG_ENV)
    if override:
        return Path(override)
    found: str | None = shutil.which("ffmpeg")
    if found is None:
        raise FileNotFoundError("no ffmpeg on PATH; set DATAFORGE_FFMPEG to an NVENC-capable binary")
    return Path(found)


@functools.cache
def require_av1_nvenc(ffmpeg: Path) -> None:
    """Refuse an ffmpeg that cannot encode AV1 on the GPU, before any frame is read.

    Checked up front because the alternative failure is a software AV1 encode
    that takes hours on a full sequence and looks like a hang. Cached per binary
    path: a batch run asks once per camera and the answer cannot change under it.
    Only the *pass* is cached — ``cache`` stores no entry for a call that
    raised, so a rejected binary is re-interrogated (and re-rejected) every time.

    Args:
        ffmpeg: Binary to interrogate with ``-encoders``.
    """
    listed: subprocess.CompletedProcess[str] = subprocess.run([str(ffmpeg), "-hide_banner", "-encoders"], capture_output=True, text=True, check=False)
    if "av1_nvenc" in listed.stdout:
        return
    raise RuntimeError(f"{ffmpeg} lists no av1_nvenc encoder; point DATAFORGE_FFMPEG at an NVENC-capable ffmpeg")


NVENC_SLOT_DIR: Path = Path("/tmp/dataforge-nvenc")
"""Shared flock files; all dataforge processes on the machine use the same directory."""


def nvenc_slot_count() -> int:
    """Read the shared encoder capacity, rejecting invalid settings.

    Defaults to 8, matching the RTX 5090 driver session cap (leaves no spare slot for external NVENC users on the same
    GPU; lower via ``DATAFORGE_NVENC_SLOTS`` when sharing the host with another NVENC job).
    """
    value: str = os.environ.get(NVENC_SLOTS_ENV, "8")
    try:
        slots: int = int(value)
    except ValueError:
        raise ValueError(f"DATAFORGE_NVENC_SLOTS must be a positive int, got {value!r}") from None
    if slots <= 0:
        raise ValueError(f"DATAFORGE_NVENC_SLOTS must be a positive int, got {value!r}")
    return slots


@contextlib.contextmanager
def _single_nvenc_slot(slots: int) -> Iterator[int]:
    """Wait for one locked descriptor for the child to inherit."""
    started: float = time.monotonic()
    warned: bool = False
    while True:
        for index in range(slots):
            with (NVENC_SLOT_DIR / f"slot-{index}.lock").open("a+b") as slot:
                try:
                    fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                try:
                    yield slot.fileno()
                finally:
                    fcntl.flock(slot, fcntl.LOCK_UN)
                return
        if not warned and time.monotonic() - started > 60.0:
            print("NVENC: waiting more than 60 s for a dataforge encoder slot", flush=True)
            warned = True
        time.sleep(0.2)


@contextlib.contextmanager
def nvenc_slot(count: int = 1) -> Iterator[tuple[int, ...]]:
    """Reserve all requested encoder slots before starting the child."""
    slots: int = nvenc_slot_count()
    if not 1 <= count <= slots:
        raise ValueError(f"requested {count} NVENC slots, capacity is {slots}")
    NVENC_SLOT_DIR.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        # Serialize acquisition so batches cannot each hold part of a reservation.
        with (NVENC_SLOT_DIR / "reservation.lock").open("a+b") as reservation:
            fcntl.flock(reservation, fcntl.LOCK_EX)
            fds: tuple[int, ...] = tuple(stack.enter_context(_single_nvenc_slot(slots)) for _ in range(count))
            fcntl.flock(reservation, fcntl.LOCK_UN)
        yield fds


NVENC_CONTEXT: str = "cuCtxCreate(&ctx->cu_context_internal"
"""libavcodec's NVENC creating its own CUDA context (``nvenc.c``). On ``CUDA_ERROR_OUT_OF_MEMORY`` the GPU is full of other jobs (a GB10
shared with training, 2026-12-03) and the encode passes once they finish. The decoder's context (``hwcontext_cuda``, ``&hwctx->``)
failing the same way is not this: that keeps the CPU-decode fallback."""


def nvenc_session_failure(stderr: str) -> bool:
    """Driver session-limit messages, and NVENC's own CUDA context out of memory (one line names both), need an encode retry, never a
    decode fallback."""
    return any(message in stderr for message in ("OpenEncodeSessionEx failed", "incompatible client key")) or any(
        NVENC_CONTEXT in line and "CUDA_ERROR_OUT_OF_MEMORY" in line for line in stderr.splitlines()
    )


def run_nvenc(run: Callable[[tuple[int, ...]], subprocess.CompletedProcess[str]], *, slots: int = 1) -> subprocess.CompletedProcess[str]:
    """Run an encoder in a shared slot; on a session-limit failure release it, back off 2-32 s and retry."""
    for delay in (2.0, 4.0, 8.0, 16.0, 32.0):
        with nvenc_slot(slots) as fds:
            result: subprocess.CompletedProcess[str] = run(fds)
        if result.returncode == 0 or not nvenc_session_failure(result.stderr):
            return result
        time.sleep(delay)
    with nvenc_slot(slots) as fds:
        return run(fds)


def split_ivf(ivf: bytes) -> list[bytes]:
    """The frames of an IVF stream, in order: one AV1 temporal unit (a ``VideoStream`` sample) each.

    Raises:
        ValueError: The bytes are not an IVF stream.
    """
    if ivf[:4] != b"DKIF":
        raise ValueError("not an IVF stream (no DKIF signature)")
    frames: list[bytes] = []
    position: int = int.from_bytes(ivf[6:8], "little")  # the header length
    while position < len(ivf):
        size: int = int.from_bytes(ivf[position : position + 4], "little")
        frames.append(ivf[position + 12 : position + 12 + size])
        position += 12 + size
    return frames


def encode_raw_to_ivf(
    command: Sequence[str], frames: Callable[[], Iterator[bytes]], *, count: int, label: str, scratch: Path | None = None
) -> list[bytes]:
    """Pipe raw frames into an NVENC ffmpeg that writes IVF, in a shared slot, and return its samples.

    ``command`` is the ffmpeg command line without its output path; ``frames`` is called once per attempt (``run_nvenc``
    retries an encode a busy driver refused) and its generator is closed if ffmpeg stops reading. ffmpeg's messages go to
    a file: a pipe nobody reads while frames are written could fill and block it. The IVF lands in a temporary directory
    under ``scratch`` (the system's temporary directory when ``None``).

    Raises:
        RuntimeError: ffmpeg fails, or writes another number of frames than ``count``.
    """
    if scratch is not None:
        scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ivf-", dir=scratch) as scratch_dir:
        work: Path = Path(scratch_dir)
        output: Path = work / "out.ivf"
        log_path: Path = work / "ffmpeg.log"

        def encode(fds: tuple[int, ...]) -> subprocess.CompletedProcess[str]:
            source: Iterator[bytes] = frames()
            with (
                log_path.open("w+b") as log,
                # Popen's own exit closes stdin and waits, so ffmpeg is reaped however the frames end.
                subprocess.Popen([*command, str(output)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log, pass_fds=fds) as ffmpeg,
            ):
                assert ffmpeg.stdin is not None
                try:
                    for frame in source:
                        ffmpeg.stdin.write(frame)
                except BrokenPipeError:
                    pass  # ffmpeg exited early: its exit status and messages, read below, say why
                finally:
                    if isinstance(source, Generator):
                        source.close()
                    with contextlib.suppress(BrokenPipeError):
                        ffmpeg.stdin.close()
            return subprocess.CompletedProcess(command, ffmpeg.returncode, stderr=log_path.read_text(errors="replace"))

        result: subprocess.CompletedProcess[str] = run_nvenc(encode)
        if result.returncode != 0:
            raise RuntimeError(f"{label}: ffmpeg exited with {result.returncode}: {result.stderr.strip()[-400:]}")
        samples: list[bytes] = split_ivf(output.read_bytes())
    if len(samples) != count:
        raise RuntimeError(f"{label}: the encoder wrote {len(samples)} frames for {count}")
    return samples


NVENC_PRESET: str = "p2"
"""The AV1 NVENC preset of RGB/grayscale dataforge encodes.

Measured on RTX 5090 (8 sessions, 4K->1080p Harmony4D exo + Aria RGB/SLAM): p2 hits ~2,723 fps
vs p4's ~2,057 fps (+32%) with -0.22% to -0.72% Y-PSNR (-0.05% to -0.14% Y-SSIM) and -1.9% to +1.8% size.
"""
