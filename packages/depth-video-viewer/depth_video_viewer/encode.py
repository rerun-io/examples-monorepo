"""Depth -> 10-bit codes <-> AV1 10-bit, one temporal unit per frame: libaom (lossless, the default) or NVENC (lossy).

Code 0 means no depth. Codes 1-1023 are logarithmic in depth (`LogCodes`, `to_log_codes`; the default for new
encodes) or linear with one unit per recording (`LinearCodes`, `to_codes`; older recordings). A lossy encoder needs a
guard band (`LogCodes.guard`, `NVENC_GUARD`) so holes stay holes. Both encoders use a fixed GOP (`-g` = `-keyint_min`),
so a seek decodes at most `gop` samples, and full range, so no limited-range scaling touches the codes.
"""

import math
import struct
import subprocess
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from jaxtyping import Bool, Float64, UInt16
from numpy import ndarray

MAX_CODE = 1023
"""Largest code a 10-bit stream holds."""
MAX_GOP = 1000
"""The viewer's limit on samples a seek decodes (`decoder.rs` `MAX_GOP`)."""

_IVF_HEADER = struct.Struct("<4sHH4sHHIII4x")
"""DKIF, version, header size, fourcc, width, height, frame rate, time scale, frame count."""
_IVF_FRAME_HEADER = struct.Struct("<IQ")
"""Frame size, timestamp."""


@dataclass(frozen=True, slots=True)
class LinearCodes:
    """Codes linear in depth: depth in metres = code / `meter`; codes 0 to `guard` mean no depth."""

    meter: float
    """Codes per metre; `1000 / unit` for codes in units of `unit` millimetres."""
    guard: int = 0
    """Codes 1 to `guard` also mean no depth (see `LogCodes.guard`); 0 in recordings from before the guard."""

    def __post_init__(self) -> None:
        if not (math.isfinite(self.meter) and self.meter > 0):
            raise ValueError(f"meter must be finite and positive, got {self.meter}")
        if not 0 <= self.guard < MAX_CODE - 1:
            raise ValueError(f"guard must be in [0, {MAX_CODE - 2}], got {self.guard}")


@dataclass(frozen=True, slots=True)
class LogCodes:
    """Codes logarithmic in depth: LeRobot's depth quantizer (`lerobot.datasets.depth_utils`) at 10 bits, with codes
    0 to `guard` kept for no depth.

    With `a = log(depth_min + shift)`, `b = log(depth_max + shift)` and `k = 1022 - guard` steps, a depth `d` gets code
    `guard + 1 + rint(k * (log(d + shift) - a) / (b - a))`, and a code `c > guard` decodes to
    `exp(a + (c - guard - 1) * (b - a) / k) - shift`. Depths outside [depth_min, depth_max] clamp to the range ends, as
    in LeRobot. LeRobot's own codes run 0-4095 with 0 at `depth_min`; here codes `guard + 1` to 1023 carry depth. The
    step is `(d + shift) * (b - a) / k`: with shift 0 the relative error is the same at every depth.
    """

    depth_min: float = 0.1
    """Depth in metres at code `guard + 1`."""
    depth_max: float = 20.0
    """Depth in metres at code 1023."""
    shift: float = 0.0
    """Added to depth (metres) before the log; a larger shift makes the codes closer to linear."""
    guard: int = 0
    """Codes 1 to `guard` also mean no depth, so a lossy encoder that turns a hole (code 0) into a small code does not
    draw a point at the camera. 0 for a lossless encoder, which returns every code exactly; `NVENC_GUARD` for NVENC."""

    def __post_init__(self) -> None:
        values = (self.depth_min, self.depth_max, self.shift)
        if not (all(math.isfinite(v) for v in values) and 0 < self.depth_min < self.depth_max and self.depth_min + self.shift > 0):
            raise ValueError(f"log codes need finite 0 < depth_min < depth_max and depth_min + shift > 0, got {values}")
        if not 0 <= self.guard < MAX_CODE - 1:
            raise ValueError(f"guard must be in [0, {MAX_CODE - 2}], got {self.guard}")
        # A huge shift makes the shifted range collapse in floating point: every depth code must still decode to a
        # finite depth above the one before.
        depths: Float64[ndarray, "k"] = self.metres_per_code()[self.guard + 1 :]
        if not (np.isfinite(depths).all() and (np.diff(depths) > 0).all()):
            raise ValueError(f"log codes with {values} (depth_min, depth_max, shift) do not decode to increasing depths")

    def metres_per_code(self) -> Float64[ndarray, "1024"]:
        """Depth in metres of every code; codes 0 to `guard` (no depth) are 0. Uses libm `log`/`exp`, as the viewer's
        table does."""
        a: float = math.log(self.depth_min + self.shift)
        step: float = (math.log(self.depth_max + self.shift) - a) / (MAX_CODE - 1 - self.guard)
        depths: list[float] = [math.exp(a + i * step) - self.shift for i in range(MAX_CODE - self.guard)]
        table: Float64[ndarray, "1024"] = np.array([0.0] * (self.guard + 1) + depths)
        table[[self.guard + 1, MAX_CODE]] = self.depth_min, self.depth_max
        return table

    def to_metres(self, codes: UInt16[ndarray, "n h w"]) -> Float64[ndarray, "n h w"]:
        """Reference decode: codes to depth in metres, 0 where there is no depth."""
        return self.metres_per_code()[codes]


def to_log_codes(depth_m: Float64[ndarray, "n h w"], log: LogCodes) -> UInt16[ndarray, "n h w"]:
    """Logarithmic 10-bit codes (`LogCodes`) of depth in metres; 0 and NaN (no depth) become code 0."""
    a: float = math.log(log.depth_min + log.shift)
    b: float = math.log(log.depth_max + log.shift)
    valid: Bool[ndarray, "n h w"] = depth_m > 0  # False for NaN
    clamped: Float64[ndarray, "n h w"] = np.clip(np.where(valid, depth_m, log.depth_min), log.depth_min, log.depth_max)
    norm: Float64[ndarray, "n h w"] = (np.log(clamped + log.shift) - a) / (b - a)
    codes: UInt16[ndarray, "n h w"] = (log.guard + 1 + np.rint(norm * (MAX_CODE - 1 - log.guard))).astype(np.uint16)
    codes[~valid] = 0
    return codes


def to_codes(depth_mm: UInt16[ndarray, "n h w"], guard: int = 0) -> tuple[UInt16[ndarray, "n h w"], float]:
    """Linear 10-bit codes (`LinearCodes`) and their unit in mm: code = round(mm / unit), unit = max depth / 1023 (at
    least 1 mm).

    The viewer's `meter` is then `1000 / unit`. Codes 0 to `guard` mean no depth, so a positive depth that would
    round into them would vanish: such inputs are rejected.
    """
    unit = max(1.0, int(depth_mm.max()) / MAX_CODE)
    scaled = depth_mm / unit
    np.rint(scaled, out=scaled)
    np.clip(scaled, 0, MAX_CODE, out=scaled)
    codes = scaled.astype(np.uint16)
    lost = int(np.count_nonzero((depth_mm > 0) & (codes <= guard)))
    if lost:
        raise ValueError(f"{lost} depths below {(guard + 0.5) * unit:.3f} mm would quantise to codes 0-{guard} (no depth)")
    return codes, unit


@dataclass(frozen=True, slots=True)
class Libaom:
    """libaom-av1 lossless, AV1 Main 10-bit monochrome: every code comes back exact. Runs on the CPU.

    A fast `realtime` preset (`cpu-used 8`): a lossless stream decodes to the same codes at any preset, only its size
    changes.
    """

    exact: ClassVar[bool] = True

    def describe(self) -> str:
        return "libaom-av1 lossless (gray10le, realtime, cpu-used 8)"

    def ffmpeg_args(self) -> list[str]:
        return ["-c:v", "libaom-av1", "-usage", "realtime", "-cpu-used", "8", "-row-mt", "1", "-threads", "8", "-aom-params", "lossless=1"]

    def frames(self, codes: UInt16[ndarray, "n h w"]) -> tuple[str, bytes]:
        return "gray10le", codes.astype("<u2").tobytes()


NVENC_GUARD = 32
"""The guard for `Nvenc` at QP 1-4. On real depth (ARKitScenes, HO-Cap, LeRobot outdoor and table-top data) NVENC turned
a hole into at most code 13 (the default log codes) or 19 (linear codes, or log codes with a 0.5 m shift), and a
synthetic noise band into code 22."""


@dataclass(frozen=True, slots=True)
class Nvenc:
    """NVIDIA's AV1 hardware encoder (`av1_nvenc`) at a constant QP, AV1 Main 10-bit 4:2:0: lossy.

    NVENC has no lossless AV1 mode (the driver rejects `-tune lossless` and QP 0), so codes change by a few steps,
    most near edges. The codes ride in Y of P010 (`code << 6`) with neutral chroma (512); the viewer reads Y only.
    """

    qp: int = 1
    """Constant QP, 1 (finest NVENC allows) to 255."""
    preset: str = "p4"
    """NVENC speed/quality preset, p1 (fastest) to p7."""

    exact: ClassVar[bool] = False

    def __post_init__(self) -> None:
        if not 1 <= self.qp <= 255:
            raise ValueError(f"av1_nvenc QP must be in [1, 255], got {self.qp}")

    def describe(self) -> str:
        return f"av1_nvenc constqp {self.qp} preset {self.preset} (p010le, lossy)"

    def ffmpeg_args(self) -> list[str]:
        return ["-c:v", "av1_nvenc", "-preset", self.preset, "-rc", "constqp", "-qp", str(self.qp), "-bf", "0", "-rc-lookahead", "0",
                "-no-scenecut", "1", "-forced-idr", "1"]  # fmt: skip

    def frames(self, codes: UInt16[ndarray, "n h w"]) -> tuple[str, bytes]:
        n, h, w = codes.shape
        if h % 2 or w % 2:
            raise ValueError(f"NVENC takes 4:2:0 frames: width and height must be even, got {w}x{h}")
        planes: UInt16[ndarray, "n h3 w"] = np.empty((n, h + h // 2, w), "<u2")
        planes[:, :h] = codes << 6
        planes[:, h:] = 512 << 6
        return "p010le", planes.tobytes()


def encode_av1(codes: UInt16[ndarray, "n h w"], gop: int = 10, encoder: Libaom | Nvenc | None = None) -> list[bytes]:
    """Encode 10-bit codes as AV1, one sample (temporal unit) per frame; `encoder` defaults to `Libaom()` (lossless).

    Every `gop`-th frame is a keyframe, so a viewer decodes at most `gop` samples for a seek. Full range throughout, so
    no limited-range scaling touches the codes.
    """
    encoder = Libaom() if encoder is None else encoder
    if int(codes.max(initial=0)) > MAX_CODE:
        raise ValueError(f"codes must fit 10 bits (max {MAX_CODE}), got {int(codes.max())}")
    if not 1 <= gop <= MAX_GOP:
        raise ValueError(f"gop must be in [1, {MAX_GOP}], got {gop}")
    n, h, w = codes.shape
    pix_fmt, raw = encoder.frames(codes)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-color_range", "pc", "-s", f"{w}x{h}",
           "-r", "30", "-i", "pipe:0", *encoder.ffmpeg_args(), "-g", str(gop), "-keyint_min", str(gop), "-color_range", "pc",
           "-f", "ivf", "pipe:1"]  # fmt: skip
    # stderr stays on the console: with `-loglevel error` it holds the only diagnostic of a failed encode.
    ivf = subprocess.run(cmd, input=raw, stdout=subprocess.PIPE, check=True).stdout
    samples = split_ivf(ivf)
    if len(samples) != n:
        raise RuntimeError(f"{encoder.describe()} returned {len(samples)} temporal units for {n} frames")
    return samples


def split_ivf(ivf: bytes) -> list[bytes]:
    """The frames of an AV1 IVF container, in order."""
    if len(ivf) < _IVF_HEADER.size:
        raise ValueError("not an IVF stream: shorter than its header")
    magic, _, header_size, fourcc, *_ = _IVF_HEADER.unpack_from(ivf)
    if magic != b"DKIF" or fourcc != b"AV01":
        raise ValueError(f"not an AV1 IVF stream: {magic!r} {fourcc!r}")
    pos = header_size
    samples = []
    while pos < len(ivf):
        if pos + _IVF_FRAME_HEADER.size > len(ivf):
            raise ValueError(f"truncated IVF frame header at byte {pos}")
        size, _ = _IVF_FRAME_HEADER.unpack_from(ivf, pos)
        pos += _IVF_FRAME_HEADER.size
        if pos + size > len(ivf):
            raise ValueError(f"truncated IVF frame at byte {pos}: {size} bytes declared, {len(ivf) - pos} left")
        samples.append(ivf[pos : pos + size])
        pos += size
    return samples


def join_ivf(samples: list[bytes], height: int, width: int) -> bytes:
    """Wrap AV1 temporal units in an IVF container (the inverse of `split_ivf`)."""
    header = _IVF_HEADER.pack(b"DKIF", 0, _IVF_HEADER.size, b"AV01", width, height, 30, 1, len(samples))
    return header + b"".join(_IVF_FRAME_HEADER.pack(len(s), i) + s for i, s in enumerate(samples))


def decode_av1(samples: list[bytes], height: int, width: int) -> UInt16[ndarray, "n h w"]:
    """Reference decode through ffmpeg (libdav1d), for checking an encode offline: the Y plane of each picture as
    coded, with no format or range conversion. Monochrome (libaom) and 4:2:0 (NVENC) streams both work."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-c:v", "libdav1d", "-f", "ivf", "-i", "pipe:0", "-f", "rawvideo", "pipe:1"]
    raw = subprocess.run(cmd, input=join_ivf(samples, height, width), stdout=subprocess.PIPE, check=True).stdout
    planes: UInt16[ndarray, "n hp w"] = np.frombuffer(raw, "<u2").reshape(len(samples), -1, width)
    return planes[:, :height].astype(np.uint16)
