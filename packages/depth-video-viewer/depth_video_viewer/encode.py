"""Depth -> 10-bit codes <-> AV1 Main 10-bit monochrome lossless, one temporal unit per frame.

Linear codes use one unit per recording (`to_codes`). Zero means no depth for linear and log codes, and depth_min for LeRobot.
Default encoder settings: libaom `lossless=1`, so the codes the viewer decodes are the codes written here; a fast `realtime`
preset (`cpu-used 8`), since a lossless stream decodes to the same codes at any preset, only its size changes;
a fixed GOP (`-g` = `-keyint_min`), so a seek decodes at most `gop` samples; `gray10le` in full range, so no
limited-range scaling touches the codes.
"""

import math
import struct
import subprocess
from dataclasses import dataclass
from itertools import accumulate, pairwise

import numpy as np
from jaxtyping import Bool, Float32, Float64, UInt16
from numpy import ndarray

MAX_CODE: int = 1023
"""Largest code a 10-bit stream holds."""
MAX_GOP: int = 1000
"""The viewer's limit on samples a seek decodes (`decoder.rs` `MAX_GOP`)."""

_IVF_HEADER: struct.Struct = struct.Struct("<4sHH4sHHIII4x")
_IVF_FRAME_HEADER: struct.Struct = struct.Struct("<IQ")


def to_codes(depth_mm: UInt16[ndarray, "n h w"]) -> tuple[UInt16[ndarray, "n h w"], float]:
    """Linear 10-bit codes and their unit in mm: code = round(mm / unit), unit = max depth / 1023 (at least 1 mm).

    The viewer's `meter` is then `1000 / unit`. Code 0 means no depth, so a positive depth below unit / 2 would
    vanish: such inputs are rejected.
    """
    unit: float = max(1.0, int(depth_mm.max()) / MAX_CODE)
    codes: UInt16[ndarray, "n h w"] = np.rint(depth_mm / unit).clip(0, MAX_CODE).astype(np.uint16)
    lost: int = int(np.count_nonzero((depth_mm > 0) & (codes == 0)))
    require(not lost, f"{lost} depths below {unit / 2:.3f} mm would quantise to code 0 (no depth)")
    return codes, unit


def require(condition: bool | np.bool_, message: str, error: type[Exception] = ValueError) -> None:
    if not condition:
        raise error(message)

@dataclass(frozen=True, slots=True)
class LinearCodes:
    """Decoded codes per meter. For codes in units of `u` millimetres this is `1000 / u`."""
    meter: float

    def __post_init__(self) -> None:
        require(0 < self.meter < math.inf, f"meter must be finite and positive, got {self.meter}")

@dataclass(frozen=True, slots=True)
class LogCodes:
    depth_min: float
    depth_max: float

    def __post_init__(self) -> None:
        require(0 < self.depth_min < self.depth_max < math.inf, f"log codes need finite 0 < min < max, got {self.depth_min}, {self.depth_max}")

    def metres_per_code(self) -> Float64[ndarray, "1024"]:
        a: float = math.log(self.depth_min)
        step: float = (math.log(self.depth_max) - a) / (MAX_CODE - 1)
        table: Float64[ndarray, "1024"] = np.array([0.0] + [math.exp(a + i * step) for i in range(MAX_CODE)])
        table[[1, MAX_CODE]] = self.depth_min, self.depth_max
        return table

    def to_metres(self, codes: UInt16[ndarray, "n h w"]) -> Float64[ndarray, "n h w"]:
        return self.metres_per_code()[codes]

@dataclass(frozen=True, slots=True)
class LeRobotCodes:
    depth_min: float
    depth_max: float
    shift: float
    use_log: bool

    def __post_init__(self) -> None:
        lo, hi = self.depth_min, self.depth_max
        require(0 <= lo < hi < math.inf and math.isfinite(self.shift), "LeRobot needs finite 0 <= depth_min < depth_max and finite shift")
        require(not self.use_log or 0 < lo + self.shift <= hi + self.shift < math.inf, "LeRobot logarithms need positive finite shifted depths")

    def depth_tables(self) -> tuple[Float32[ndarray, "4096"], Float32[ndarray, "4096"]]:
        lo, hi = self.depth_min, self.depth_max
        if self.use_log:
            lo, hi = math.log(lo + self.shift), math.log(hi + self.shift)
        scaled: Float64[ndarray, "4096"] = np.arange(4096, dtype=np.float64) * ((hi - lo) / 4095)
        reference: Float32[ndarray, "4096"] = scaled.astype(np.float32) + lo
        viewer: Float64[ndarray, "4096"] = scaled + lo
        if self.use_log:
            reference, viewer = np.exp(reference) - self.shift, np.exp(viewer) - self.shift
        viewer[[0, -1]] = self.depth_min, self.depth_max
        return np.clip(reference, self.depth_min, self.depth_max), viewer.astype(np.float32)

def to_log_codes(depth_m: Float64[ndarray, "n h w"], log: LogCodes) -> UInt16[ndarray, "n h w"]:
    lo, hi = math.log(log.depth_min), math.log(log.depth_max)
    valid: Bool[ndarray, "n h w"] = depth_m > 0
    clamped: Float64[ndarray, "n h w"] = np.clip(np.where(valid, depth_m, log.depth_min), log.depth_min, log.depth_max)
    return np.where(valid, 1 + np.rint((MAX_CODE - 1) * (np.log(clamped) - lo) / (hi - lo)), 0).astype(np.uint16)


def encode_av1(codes: UInt16[ndarray, "n h w"], gop: int = 10, *, threads: int = 8, crf: int | None = None) -> list[bytes]:
    """Encode 10-bit codes as AV1 Main 10-bit monochrome (lossless unless crf is set); returns one sample (temporal unit) per frame.

    Every `gop`-th frame is a keyframe, so a viewer decodes at most `gop` samples for a seek.
    """
    peak: int = int(codes.max(initial=0))
    require(peak <= MAX_CODE, f"codes must fit 10 bits (max {MAX_CODE}), got {peak}")
    require(1 <= gop <= MAX_GOP, f"gop must be in [1, {MAX_GOP}], got {gop}")
    require(threads >= 1, "threads must be positive")
    require(crf is None or 0 <= crf <= 63, "crf must be in [0, 63]")
    quality: list[str] = ["-aom-params", "lossless=1"] if crf is None else ["-crf", str(crf), "-b:v", "0"]
    n, h, w = codes.shape
    cmd: list[str] = f"ffmpeg -hide_banner -loglevel error -f rawvideo -pix_fmt gray10le -color_range pc -s {w}x{h} -r 30 -i -".split()
    cmd += f"-c:v libaom-av1 -usage realtime -cpu-used 8 -row-mt 1 -threads {threads}".split() + quality
    cmd += f"-g {gop} -keyint_min {gop} -color_range pc -f ivf -".split()
    # stderr stays on the console: with `-loglevel error` it holds the only diagnostic of a failed encode.
    samples: list[bytes] = split_ivf(subprocess.check_output(cmd, input=codes.astype("<u2", copy=False).tobytes()))
    require(len(samples) == n, f"libaom returned {len(samples)} temporal units for {n} frames", RuntimeError)
    return samples


def split_ivf(ivf: bytes) -> list[bytes]:
    """The frames of an IVF container, in order."""
    require(len(ivf) >= _IVF_HEADER.size, "not an IVF stream: shorter than its header")
    magic, version, pos, fourcc, *_, count = _IVF_HEADER.unpack_from(ivf)
    require(magic == b"DKIF" and fourcc == b"AV01", f"not an AV1 IVF stream: {magic!r} {fourcc!r}")
    require(version == 0 and _IVF_HEADER.size <= pos <= len(ivf), f"invalid IVF version {version} or header size {pos}")
    samples: list[bytes] = []
    while pos < len(ivf):
        require(pos + _IVF_FRAME_HEADER.size <= len(ivf), f"truncated IVF frame header at byte {pos}")
        size, _ = _IVF_FRAME_HEADER.unpack_from(ivf, pos)
        pos += _IVF_FRAME_HEADER.size
        require(pos + size <= len(ivf), f"truncated IVF frame at byte {pos}: {size} bytes declared, {len(ivf) - pos} left")
        samples.append(ivf[pos : pos + size])
        pos += size
    # FFmpeg uses UINT32_MAX for an unknown count on non-seekable pipes.
    require(count in (0, 0xFFFFFFFF, len(samples)), f"IVF declares {count} frames, found {len(samples)}")
    return samples


def join_ivf(samples: list[bytes], height: int, width: int) -> bytes:
    """Wrap AV1 temporal units in an IVF container (the inverse of `split_ivf`)."""
    header: bytes = _IVF_HEADER.pack(b"DKIF", 0, _IVF_HEADER.size, b"AV01", width, height, 30, 1, len(samples))
    return header + b"".join(_IVF_FRAME_HEADER.pack(len(s), i) + s for i, s in enumerate(samples))


def decode_av1(samples: list[bytes], height: int, width: int) -> UInt16[ndarray, "n h w"]:
    """Reference decode through ffmpeg (gray10le, no range conversion), for checking an encode offline."""
    cmd: list[str] = ["ffmpeg", "-hide_banner", "-v", "error", "-f", "ivf", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "gray10le", "pipe:1"]
    raw: bytes = subprocess.check_output(cmd, input=join_ivf(samples, height, width))
    return np.frombuffer(raw, "<u2").reshape(len(samples), height, width).astype(np.uint16)


def split_hevc(stream: bytes, sizes: list[int], frames: int, error: type[Exception] = ValueError) -> list[bytes]:
    require(len(sizes) == frames and sum(sizes) == len(stream), f"expected {frames} HEVC access units covering {len(stream)} bytes", error)
    return [stream[a:b] for a, b in pairwise(accumulate(sizes, initial=0))]
