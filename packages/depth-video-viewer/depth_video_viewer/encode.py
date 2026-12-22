"""Depth -> 10-bit codes <-> AV1 Main 10-bit monochrome lossless, plus LeRobot depth code tables and HEVC/IVF framing."""

import math
import struct
import subprocess
from dataclasses import dataclass
from itertools import accumulate, pairwise

import numpy as np
from jaxtyping import Float32, Float64, UInt16
from numpy import ndarray

MAX_CODE, MAX_GOP = 1023, 1000  # MAX_GOP must match decoder.rs
_IVF_HEADER, _IVF_FRAME_HEADER = struct.Struct("<4sHH4sHHIII4x"), struct.Struct("<IQ")


def require(condition: bool | np.bool_, message: str, error: type[Exception] = ValueError) -> None:
    if not condition:
        raise error(message)


def to_codes(depth_mm: UInt16[ndarray, "n h w"]) -> tuple[UInt16[ndarray, "n h w"], float]:
    unit: float = max(1.0, int(depth_mm.max()) / MAX_CODE)
    codes: UInt16[ndarray, "n h w"] = np.rint(depth_mm / unit).clip(0, MAX_CODE).astype(np.uint16)
    require(not (lost := int(np.count_nonzero((depth_mm > 0) & (codes == 0)))), f"{lost} depths below {unit / 2:.3f} mm would quantise to code 0 (no depth)")
    return codes, unit


@dataclass(frozen=True, slots=True)
class LinearCodes:
    meter: float

    def __post_init__(self) -> None:
        require(0 < self.meter < math.inf, f"meter must be finite and positive, got {self.meter}")

    def to_metres(self, codes: UInt16[ndarray, "..."]) -> Float64[ndarray, "..."]:
        """Convert integer depth codes (0 = no depth) to metres by dividing by ``meter``."""
        out: Float64[ndarray, "..."] = codes.astype(np.float64) / self.meter
        return out


@dataclass(frozen=True, slots=True)
class LogCodes:
    """10-bit log codes over ``[depth_min, depth_max]`` metres: an option for near-range depth; linear codes stay the first choice.

    Measured on lossless libaom (2026-11-30, PR #907): on table-top depth (0.26-1.6 m), log codes over the clip's own range
    cut p99 from 4.8 to 2.0 mm, but the file doubles (67.8 against 33.2 kB per frame). On ARKitScenes, HO-Cap and outdoor
    LeRobot depth, linear codes give about the same or a lower p99. Use the clip's own range: a fixed 0.1-20 m range gives
    a larger p99 on every clip.
    """

    depth_min: float
    depth_max: float

    def __post_init__(self) -> None:
        require(0 < self.depth_min < self.depth_max < math.inf, f"log codes need finite 0 < min < max, got {self.depth_min}, {self.depth_max}")

    def metres_per_code(self) -> Float64[ndarray, "1024"]:
        a, step = math.log(self.depth_min), (math.log(self.depth_max) - math.log(self.depth_min)) / (MAX_CODE - 1)
        table: Float64[ndarray, "1024"] = np.array([0.0, *(math.exp(a + i * step) for i in range(MAX_CODE))])
        table[[1, MAX_CODE]] = self.depth_min, self.depth_max
        return table

    def to_metres(self, codes: UInt16[ndarray, "n h w"]) -> Float64[ndarray, "n h w"]: return self.metres_per_code()[codes]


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
        lo, hi = (math.log(self.depth_min + self.shift), math.log(self.depth_max + self.shift)) if self.use_log else (self.depth_min, self.depth_max)
        scaled: Float64[ndarray, "4096"] = np.arange(4096, dtype=np.float64) * ((hi - lo) / 4095)
        ref, viewer = scaled.astype(np.float32) + lo, scaled + lo
        if self.use_log:
            ref, viewer = np.exp(ref) - self.shift, np.exp(viewer) - self.shift
        viewer[[0, -1]] = self.depth_min, self.depth_max
        return np.clip(ref, self.depth_min, self.depth_max), viewer.astype(np.float32)

    def to_metres(self, codes: UInt16[ndarray, "..."]) -> Float32[ndarray, "..."]:
        """Map 12-bit LeRobot codes (0..4095) to metres via the viewer lookup table."""
        require(int(codes.max(initial=0)) < 4096, "LeRobot codes must fit 12 bits (max 4095)")
        tables: tuple[Float32[ndarray, "4096"], Float32[ndarray, "4096"]] = self.depth_tables()
        viewer: Float32[ndarray, "4096"] = tables[1]
        out: Float32[ndarray, "..."] = viewer[codes]
        return out


def gray16le_to_codes(raw16: UInt16[ndarray, "..."], bits: int = 10) -> UInt16[ndarray, "..."]:
    """Shift MSB-aligned ``gray16le`` luma planes (e.g. from FFmpeg/PyAV) down to ``bits``-bit depth codes."""
    require(1 <= bits <= 16, f"bits must be in [1, 16], got {bits}")
    codes: UInt16[ndarray, "..."] = np.right_shift(raw16, 16 - bits)
    return codes


def to_log_codes(depth_m: Float64[ndarray, "n h w"], log: LogCodes) -> UInt16[ndarray, "n h w"]:
    lo, hi, valid = math.log(log.depth_min), math.log(log.depth_max), depth_m > 0
    clamped: Float64[ndarray, "n h w"] = np.clip(np.where(valid, depth_m, log.depth_min), log.depth_min, log.depth_max)
    return np.where(valid, 1 + np.rint((MAX_CODE - 1) * (np.log(clamped) - lo) / (hi - lo)), 0).astype(np.uint16)


def encode_av1(codes: UInt16[ndarray, "n h w"], gop: int = 10, *, threads: int = 8, crf: int | None = None) -> list[bytes]:
    """Encode codes with libaom, lossless unless ``crf`` is given.

    Not NVENC: ``av1_nvenc`` has no lossless mode, and at QP 1 it changes 4-15 % of the codes and turns holes into small
    codes that show as false points at the camera. ``simplecv.depth_video`` accepts the larger loss of NVENC at ``DEPTH_QP`` (16).
    """
    require(int(codes.max(initial=0)) <= MAX_CODE, f"codes must fit 10 bits (max {MAX_CODE})")
    require(1 <= gop <= MAX_GOP and threads >= 1 and (crf is None or 0 <= crf <= 63), f"gop must be in [1, {MAX_GOP}], threads>=1, crf in [0,63]")
    n, h, w = codes.shape
    qual = ["-aom-params", "lossless=1"] if crf is None else ["-crf", str(crf), "-b:v", "0"]
    cmd = f"ffmpeg -hide_banner -loglevel error -f rawvideo -pix_fmt gray10le -color_range pc -s {w}x{h} -r 30 -i - -c:v libaom-av1 -usage realtime -cpu-used 8 -row-mt 1 -threads {threads}".split() + qual + f"-g {gop} -keyint_min {gop} -color_range pc -f ivf -".split()
    samples: list[bytes] = split_ivf(subprocess.check_output(cmd, input=codes.astype("<u2", copy=False).tobytes()))
    require(len(samples) == n, f"libaom returned {len(samples)} temporal units for {n} frames", RuntimeError)
    return samples


def split_ivf(ivf: bytes) -> list[bytes]:
    require(len(ivf) >= _IVF_HEADER.size, "not an IVF stream: shorter than its header")
    magic, version, pos, fourcc, *_, count = _IVF_HEADER.unpack_from(ivf)
    require(magic == b"DKIF" and fourcc == b"AV01" and version == 0 and _IVF_HEADER.size <= pos <= len(ivf), f"invalid AV1 IVF header: {magic!r} {fourcc!r} v{version}")
    samples: list[bytes] = []
    while pos < len(ivf):
        require(pos + _IVF_FRAME_HEADER.size <= len(ivf), f"truncated IVF frame header at byte {pos}")
        size, _ = _IVF_FRAME_HEADER.unpack_from(ivf, pos)
        pos += _IVF_FRAME_HEADER.size
        require(pos + size <= len(ivf), f"truncated IVF frame at byte {pos}")
        samples.append(ivf[pos : pos + size])
        pos += size
    require(count in (0, 0xFFFFFFFF, len(samples)), f"IVF declares {count} frames, found {len(samples)}")
    return samples


def join_ivf(samples: list[bytes], height: int, width: int) -> bytes:
    return _IVF_HEADER.pack(b"DKIF", 0, _IVF_HEADER.size, b"AV01", width, height, 30, 1, len(samples)) + b"".join(_IVF_FRAME_HEADER.pack(len(s), i) + s for i, s in enumerate(samples))


def decode_av1(samples: list[bytes], height: int, width: int) -> UInt16[ndarray, "n h w"]:
    return np.frombuffer(subprocess.check_output(["ffmpeg", "-hide_banner", "-v", "error", "-f", "ivf", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "gray10le", "pipe:1"], input=join_ivf(samples, height, width)), "<u2").reshape(len(samples), height, width).astype(np.uint16)


def split_hevc(stream: bytes, sizes: list[int], frames: int, error: type[Exception] = ValueError) -> list[bytes]:
    require(len(sizes) == frames and sum(sizes) == len(stream), f"expected {frames} HEVC access units covering {len(stream)} bytes", error)
    return [stream[a:b] for a, b in pairwise(accumulate(sizes, initial=0))]
