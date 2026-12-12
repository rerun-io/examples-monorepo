"""Depth -> 10-bit codes <-> AV1 Main 10-bit monochrome lossless, one temporal unit per frame.

In the original linear and logarithmic formats code 0 means no depth. LeRobot uses it for depth_min. Codes 1-1023 are linear in depth with one unit per recording (`to_codes`) or logarithmic in
depth (`LogCodes`, `to_log_codes`). Default encoder settings: libaom `lossless=1`, so the codes the viewer decodes are the codes written here; a fast `realtime`
preset (`cpu-used 8`), since a lossless stream decodes to the same codes at any preset, only its size changes;
a fixed GOP (`-g` = `-keyint_min`), so a seek decodes at most `gop` samples; `gray10le` in full range, so no
limited-range scaling touches the codes.
"""

import math
import struct
import subprocess
from dataclasses import dataclass

import numpy as np
from jaxtyping import Float64, UInt16
from numpy import ndarray

MAX_CODE = 1023
"""Largest code a 10-bit stream holds."""
MAX_GOP = 1000
"""The viewer's limit on samples a seek decodes (`decoder.rs` `MAX_GOP`)."""

_IVF_HEADER = struct.Struct("<4sHH4sHHIII4x")
"""DKIF, version, header size, fourcc, width, height, frame rate, time scale, frame count."""
_IVF_FRAME_HEADER = struct.Struct("<IQ")
"""Frame size, timestamp."""


def to_codes(depth_mm: UInt16[ndarray, "n h w"]) -> tuple[UInt16[ndarray, "n h w"], float]:
    """Linear 10-bit codes and their unit in mm: code = round(mm / unit), unit = max depth / 1023 (at least 1 mm).

    The viewer's `meter` is then `1000 / unit`. Code 0 means no depth, so a positive depth below unit / 2 would
    vanish: such inputs are rejected.
    """
    unit = max(1.0, int(depth_mm.max()) / MAX_CODE)
    scaled = depth_mm / unit
    np.rint(scaled, out=scaled)
    np.clip(scaled, 0, MAX_CODE, out=scaled)
    codes = scaled.astype(np.uint16)
    lost = int(np.count_nonzero((depth_mm > 0) & (codes == 0)))
    if lost:
        raise ValueError(f"{lost} depths below {unit / 2:.3f} mm would quantise to code 0 (no depth)")
    return codes, unit


@dataclass(frozen=True, slots=True)
class LinearCodes:
    """Codes linear in depth: depth in metres = code / `meter`."""

    meter: float
    """Codes per metre; `1000 / unit` for codes in units of `unit` millimetres (`to_codes`)."""

    def __post_init__(self) -> None:
        if not math.isfinite(self.meter) or self.meter <= 0:
            raise ValueError(f"meter must be finite and positive, got {self.meter}")


@dataclass(frozen=True, slots=True)
class LogCodes:
    """Codes logarithmic in depth, LeRobot's depth quantizer (`lerobot.datasets.depth_utils`, shift 0) at 10 bits with
    code 0 kept for no depth.

    With `a = log(depth_min)` and `b = log(depth_max)`, a depth `d` gets code `1 + rint(1022 * (log(d) - a) / (b - a))`
    and code `c > 0` decodes to `exp(a + (c - 1) * (b - a) / 1022)`. Depths outside [depth_min, depth_max] clamp to the
    range ends, as in LeRobot. The step is a fixed fraction of depth: `d * (b - a) / 1022`.
    """

    depth_min: float
    """Depth in metres at code 1."""
    depth_max: float
    """Depth in metres at code 1023."""

    def __post_init__(self) -> None:
        if not (math.isfinite(self.depth_max) and 0 < self.depth_min < self.depth_max):
            raise ValueError(f"log codes need finite 0 < depth_min < depth_max, got {self.depth_min}, {self.depth_max}")

    def metres_per_code(self) -> Float64[ndarray, "1024"]:
        """Depth in metres of every code; code 0 (no depth) is 0. Uses libm `log`/`exp`, as the viewer's table does."""
        a: float = math.log(self.depth_min)
        step: float = (math.log(self.depth_max) - a) / (MAX_CODE - 1)
        table: Float64[ndarray, "1024"] = np.array([0.0] + [math.exp(a + i * step) for i in range(MAX_CODE)])
        table[[1, MAX_CODE]] = self.depth_min, self.depth_max
        return table

    def to_metres(self, codes: UInt16[ndarray, "n h w"]) -> Float64[ndarray, "n h w"]:
        """Reference decode: codes to depth in metres, 0 where there is no depth."""
        return self.metres_per_code()[codes]


@dataclass(frozen=True, slots=True)
class LeRobotCodes:
    """LeRobot maps the entire code range to metres, including code zero."""

    depth_min: float
    """Depth at code zero in metres."""
    depth_max: float
    """Depth at the maximum code in metres."""
    shift: float
    """Offset in metres before taking the logarithm."""
    use_log: bool
    """Interpolate in log space instead of linearly."""

    def __post_init__(self) -> None:
        if not (0 <= self.depth_min < self.depth_max and math.isfinite(self.depth_max) and math.isfinite(self.shift)):
            raise ValueError("LeRobot needs finite 0 <= depth_min < depth_max and finite shift")
        if self.use_log and not 0 < self.depth_min + self.shift <= self.depth_max + self.shift < math.inf:
            raise ValueError("LeRobot logarithms need positive finite shifted depths")


def to_log_codes(depth_m: Float64[ndarray, "n h w"], log: LogCodes) -> UInt16[ndarray, "n h w"]:
    """Logarithmic 10-bit codes (`LogCodes`) of depth in metres; 0 and NaN (no depth) become code 0."""
    a: float = math.log(log.depth_min)
    b: float = math.log(log.depth_max)
    valid = depth_m > 0  # False for NaN
    clamped: Float64[ndarray, "n h w"] = np.clip(np.where(valid, depth_m, log.depth_min), log.depth_min, log.depth_max)
    codes: UInt16[ndarray, "n h w"] = (1 + np.rint((MAX_CODE - 1) * (np.log(clamped) - a) / (b - a))).astype(np.uint16)
    codes[~valid] = 0
    return codes


def encode_av1(codes: UInt16[ndarray, "n h w"], gop: int = 10, *, threads: int = 8, crf: int | None = None) -> list[bytes]:
    """Encode 10-bit codes as realtime AV1 (lossless unless a CRF is given); returns one sample (temporal unit) per frame.

    Every `gop`-th frame is a keyframe, so a viewer decodes at most `gop` samples for a seek.
    """
    if int(codes.max(initial=0)) > MAX_CODE:
        raise ValueError(f"codes must fit 10 bits (max {MAX_CODE}), got {int(codes.max())}")
    if not 1 <= gop <= MAX_GOP:
        raise ValueError(f"gop must be in [1, {MAX_GOP}], got {gop}")
    if threads < 1:
        raise ValueError("threads must be positive")
    if crf is not None and not 0 <= crf <= 63:
        raise ValueError("crf must be in [0, 63]")
    quality: list[str] = ["-aom-params", "lossless=1"] if crf is None else ["-crf", str(crf), "-b:v", "0"]
    n, h, w = codes.shape
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray10le", "-color_range", "pc", "-s", f"{w}x{h}",
           "-r", "30", "-i", "pipe:0", "-c:v", "libaom-av1", "-usage", "realtime", "-cpu-used", "8", "-row-mt", "1", "-threads", str(threads),
           *quality, "-g", str(gop), "-keyint_min", str(gop), "-color_range", "pc", "-f", "ivf", "pipe:1"]  # fmt: skip
    # stderr stays on the console: with `-loglevel error` it holds the only diagnostic of a failed encode.
    ivf = subprocess.run(cmd, input=codes.astype("<u2", copy=False).tobytes(), stdout=subprocess.PIPE, check=True).stdout
    samples = split_ivf(ivf)
    if len(samples) != n:
        raise RuntimeError(f"libaom returned {len(samples)} temporal units for {n} frames")
    return samples


def split_ivf(ivf: bytes) -> list[bytes]:
    """The frames of an AV1 IVF container, in order."""
    if len(ivf) < _IVF_HEADER.size:
        raise ValueError("not an IVF stream: shorter than its header")
    magic, version, header_size, fourcc, *_, num_frames = _IVF_HEADER.unpack_from(ivf)
    if magic != b"DKIF" or fourcc != b"AV01":
        raise ValueError(f"not an AV1 IVF stream: {magic!r} {fourcc!r}")
    if version != 0 or not _IVF_HEADER.size <= header_size <= len(ivf):
        raise ValueError(f"invalid IVF version {version} or header size {header_size}")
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
    # FFmpeg uses UINT32_MAX for an unknown count on non-seekable pipes.
    if num_frames not in (0, 0xFFFFFFFF) and len(samples) != num_frames:
        raise ValueError(f"IVF declares {num_frames} frames, found {len(samples)}")
    return samples


def join_ivf(samples: list[bytes], height: int, width: int) -> bytes:
    """Wrap AV1 temporal units in an IVF container (the inverse of `split_ivf`)."""
    header = _IVF_HEADER.pack(b"DKIF", 0, _IVF_HEADER.size, b"AV01", width, height, 30, 1, len(samples))
    return header + b"".join(_IVF_FRAME_HEADER.pack(len(s), i) + s for i, s in enumerate(samples))


def decode_av1(samples: list[bytes], height: int, width: int) -> UInt16[ndarray, "n h w"]:
    """Reference decode through ffmpeg (gray10le, no range conversion), for checking an encode offline."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "ivf", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "gray10le", "pipe:1"]
    raw = subprocess.run(cmd, input=join_ivf(samples, height, width), stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(raw, "<u2").reshape(len(samples), height, width).astype(np.uint16)
