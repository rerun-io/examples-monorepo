"""Import a window from a local LeRobot v3 HEVC depth video into a native-viewer recording."""

import json
import math
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from string import Formatter

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Float32, Float64, Int64, UInt16
from numpy import ndarray

from depth_video_viewer.encode import MAX_GOP, LeRobotCodes, split_ivf
from depth_video_viewer.log import DepthVideoProperties, log_depth_video


@dataclass(frozen=True, slots=True)
class Config:
    dataset: Path
    """LeRobot v3 directory containing meta/info.json and videos/."""
    output: Path
    """Destination .rrd."""
    feature: str = "observation.images.top_depth"
    """Depth feature key."""
    frames: int = 120
    """Maximum frames from the start of the selected video file."""
    chunk_index: int = 0
    """LeRobot video chunk number."""
    file_index: int = 0
    """File within the chunk."""
    reference: bool = False
    """Include the original depth as F32 metres for comparison."""
    reencode_no_bframes: bool = True
    """Losslessly remove B-frames. Disable only for already ordered HEVC."""
    rgb_feature: str | None = None
    """RGB feature for a verified single episode. Defaults to the depth key without its _depth suffix."""
    focal_length_px: float | None = None
    """Preview focal length in pixels. Defaults to the width when calibration is unknown."""


@dataclass(frozen=True, slots=True)
class Metadata:
    codes: LeRobotCodes
    """Quantization in metres, independent of the sensor's input unit."""
    fps: float
    """Video frames per second."""
    video_path: str
    """LeRobot v3 path template relative to the dataset."""
    single_episode_frames: int | None = None
    """Full episode length when the dataset declares exactly one episode."""


def load_metadata(path: Path, feature: str) -> Metadata:
    """Validate the third-party feature once, ignoring unrelated metadata."""
    try:
        root = json.loads(path.read_text())
        info = root["features"][feature]["info"]
        if info["is_depth_map"] is not True:
            raise ValueError("expected a depth map")
        use_log = info["video.use_log"]
        if not isinstance(use_log, bool):
            raise ValueError("video.use_log must be boolean")
        for key in ("video.depth_min", "video.depth_max", "video.shift"):
            if type(info[key]) not in (int, float):
                raise ValueError(f"{key} must be numeric")
        codes: LeRobotCodes = LeRobotCodes(float(info["video.depth_min"]), float(info["video.depth_max"]), float(info["video.shift"]), use_log)
        fps = info.get("video.fps", root.get("fps"))
        if type(fps) not in (int, float) or not 0 < fps <= 1_000_000 or 1e9 / fps >= 2**62:
            raise ValueError("fps must be in (0, 1000000] with a representable frame period")
        template = root.get("video_path", "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")
        if not isinstance(template, str):
            raise ValueError("expected a video_path string")
        fields: set[str] = set()
        for _, field, spec, conversion in Formatter().parse(template):
            if field is None:
                continue
            if field not in {"video_key", "chunk_index", "file_index"} or conversion is not None:
                raise ValueError(f"invalid video_path field {field!r}")
            if spec and (field == "video_key" or not re.fullmatch(r"0?(?:[0-9]|10)?d", spec)):
                raise ValueError(f"invalid video_path format {spec!r}")
            fields.add(field)
        if "video_key" not in fields:
            raise ValueError("video_path requires {video_key}")
        episodes = root.get("total_episodes")
        frames = root.get("total_frames")
        single: bool = type(episodes) is int and episodes == 1 and type(frames) is int and frames > 0
        return Metadata(codes, float(fps), template, frames if single else None)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path} ({feature}): {exc}") from exc


def _video_path(config: Config, meta: Metadata, feature: str) -> Path:
    relative: str = meta.video_path.format(video_key=feature, chunk_index=config.chunk_index, file_index=config.file_index)
    path: Path = (config.dataset / relative).resolve()
    if not path.is_relative_to(config.dataset.resolve()):
        raise ValueError(f"video_path escapes {config.dataset}")
    return path


def _probe(path: Path, entries: str) -> list[str]:
    cmd: list[str] = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", entries, "-of", "csv=p=0", str(path)]
    return subprocess.check_output(cmd, text=True).splitlines()


def _luma(path: Path, frames: int, width: int, height: int) -> UInt16[ndarray, "n h w"]:
    # extractplanes discards chroma without applying a colour range conversion to Y.
    cmd: list[str] = ["ffmpeg", "-v", "error", "-xerror", "-noauto_conversion_filters", "-i", str(path), "-map", "0:v:0",
                      "-vf", "extractplanes=y", "-fps_mode", "passthrough", "-frames:v", str(frames), "-f", "rawvideo", "-"]  # fmt: skip
    raw: bytes = subprocess.check_output(cmd)
    return np.frombuffer(raw, "<u2").reshape(-1, height, width)


def validate_hevc_seekability(samples: list[bytes]) -> None:
    """Require an Annex B random access point within each viewer seek window."""
    # Both Annex B prefixes end in 00 00 01. HEVC NAL types 16 through 21 start random access pictures.
    keyframe = re.compile(rb"\x00\x00\x01[\x20-\x2b].", re.DOTALL)
    if not samples or not keyframe.search(samples[0]):
        raise ValueError("frame 0 must be a keyframe, re-encode with --reencode-no-bframes")
    last_key: int = 0
    for index, sample in enumerate(samples):
        if keyframe.search(sample):
            last_key = index
        elif index - last_key >= MAX_GOP:
            raise ValueError(f"frame {index} has no keyframe within {MAX_GOP} samples, re-encode with --reencode-no-bframes")


def _depth_samples(source: Path, dest: Path, config: Config, meta: Metadata, codes: UInt16[ndarray, "n h w"]) -> list[bytes]:
    n, h, w = codes.shape
    if config.reencode_no_bframes:
        # Rerun orders samples by presentation time. Reordered frames would lose their decode dependencies.
        params: str = "lossless=1:bframes=0:keyint=30:min-keyint=30:repeat-headers=1:pools=8:log-level=error"
        cmd: list[str] = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray12le", "-s", f"{w}x{h}", "-r", str(meta.fps), "-i", "-",
                          "-c:v", "libx265", "-preset", "medium", "-threads", "8", "-x265-params", params, str(dest)]  # fmt: skip
        start: float = time.perf_counter()
        subprocess.run(cmd, input=codes.tobytes(), check=True)
        print(f"x265 lossless {n / (time.perf_counter() - start):.2f} fps")
    else:
        cmd = ["ffmpeg", "-v", "error", "-i", str(source), "-map", "0:v:0", "-frames:v", str(n),
               "-c:v", "copy", "-bsf:v", "hevc_mp4toannexb", str(dest)]  # fmt: skip
        subprocess.run(cmd, check=True)
    sizes: list[int] = [int(line) for line in _probe(dest, "packet=size")]
    data: bytes = dest.read_bytes()
    if len(sizes) != n or sum(sizes) != len(data) or _probe(dest, "stream=has_b_frames") != ["0"]:
        raise ValueError("expected one Annex B access unit per frame without B-frames")
    samples: list[bytes] = []
    pos: int = 0
    for size in sizes:
        samples.append(data[pos : pos + size])
        pos += size
    if not config.reencode_no_bframes:
        validate_hevc_seekability(samples)
    return samples


def _reference_table(codes: LeRobotCodes) -> Float32[ndarray, "4096"]:
    """Match LeRobot dequantize_depth's NumPy float32 operations for all 12-bit codes."""
    lo: float = codes.depth_min
    hi: float = codes.depth_max
    if codes.use_log:
        lo, hi = math.log(lo + codes.shift), math.log(hi + codes.shift)
    values: Float32[ndarray, "4096"] = np.empty(4096, dtype=np.float32)
    np.multiply(np.arange(4096, dtype=np.uint16), (hi - lo) / 4095, out=values)
    values += lo
    if codes.use_log:
        np.exp(values, out=values)
        values -= codes.shift
    return np.clip(values, codes.depth_min, codes.depth_max)


def _viewer_table(codes: LeRobotCodes) -> Float32[ndarray, "4096"]:
    """Reproduce src/codes.rs in double precision, rounding only the final metres."""
    lo: float = codes.depth_min
    hi: float = codes.depth_max
    if codes.use_log:
        lo, hi = math.log(lo + codes.shift), math.log(hi + codes.shift)
    step: float = (hi - lo) / 4095
    values: Float64[ndarray, "4096"] = lo + np.arange(4096, dtype=np.float64) * step
    if codes.use_log:
        values = np.exp(values) - codes.shift
    values[[0, -1]] = codes.depth_min, codes.depth_max
    return values.astype(np.float32)


def _check_episode_clock(path: Path, pts: list[int], fps: float, count: int) -> None:
    """Require the full presentation timeline, since a matching preview can hide a file boundary."""
    if len(pts) != count:
        raise ValueError(f"{path} has {len(pts)} frames, expected {count}")
    rate, time_base = _probe(path, "stream=avg_frame_rate,time_base")[0].split(",")
    ticks_per_frame: Fraction = 1 / (Fraction(time_base) * Fraction(str(fps)))
    if Fraction(rate) != Fraction(str(fps)) or any(tick != i * ticks_per_frame for i, tick in enumerate(pts)):
        raise ValueError(f"{path} does not match the episode clock at {fps} fps")


def _rgb_samples(config: Config, meta: Metadata, source: Path, depth_pts: list[int], n: int) -> list[bytes]:
    rgb_key: str = config.rgb_feature or config.feature.removesuffix("_depth")
    rgb: Path = _video_path(config, meta, rgb_key)
    if config.rgb_feature is None and (rgb_key == config.feature or not rgb.is_file()):
        return []
    # LeRobot rolls video files independently per feature. Equal file indices alone cannot identify an episode.
    if meta.single_episode_frames is None or config.chunk_index or config.file_index or rgb == source:
        print(f"Omitting RGB {rgb}: cannot verify a shared single-episode window")
        return []
    try:
        _check_episode_clock(source, depth_pts, meta.fps, meta.single_episode_frames)
        rgb_pts: list[int] = sorted(int(line) for line in _probe(rgb, "packet=pts"))
        _check_episode_clock(rgb, rgb_pts, meta.fps, meta.single_episode_frames)
        cmd: list[str] = ["ffmpeg", "-v", "error", "-i", str(rgb), "-map", "0:v:0", "-frames:v", str(n), "-fps_mode", "passthrough",
                          "-c:v", "libaom-av1", "-usage", "realtime", "-cpu-used", "8", "-threads", "4", "-g", "30", "-f", "ivf", "-"]  # fmt: skip
        color: list[bytes] = split_ivf(subprocess.check_output(cmd))
        if len(color) != n:
            raise ValueError(f"{len(color)} RGB frames for {n} depth frames")
        return color
    except (IndexError, ValueError, ZeroDivisionError, subprocess.CalledProcessError) as exc:
        print(f"Omitting RGB {rgb}: {exc}")
        return []


def _write_recording(
    path: Path,
    config: Config,
    meta: Metadata,
    samples: list[bytes],
    codes: UInt16[ndarray, "n h w"],
    table: Float32[ndarray, "4096"],
    color: list[bytes],
) -> None:
    n, h, w = codes.shape
    times: Int64[ndarray, "n"] = np.rint(np.arange(n) * (1e9 / meta.fps)).astype(np.int64)
    index: list[rr.TimeColumn] = [rr.TimeColumn("video_time", duration=times.astype("timedelta64[ns]"))]
    camera: str = "/world/camera"
    depth: str = f"{camera}/depth"
    views: list[rrb.View] = [rrb.Spatial2DView(origin=depth, name="H.265 depth")]
    # A few outliers near the sensor limits otherwise hide most of the scene's contrast.
    bounds: Float64[ndarray, "2"] = np.percentile(table[codes[0]], [1, 99])
    visible: tuple[float, float] = (float(bounds[0]), float(bounds[1])) if bounds[0] < bounds[1] else (meta.codes.depth_min, meta.codes.depth_max)
    with rr.RecordingStream("lerobot-depth") as rec:
        rec.save(path)
        rec.log(camera, rr.Pinhole(focal_length=config.focal_length_px or float(w), width=w, height=h, image_plane_distance=0.1), static=True)
        props: DepthVideoProperties = DepthVideoProperties(meta.codes, depth_range=visible, codec=rr.components.VideoCodec.H265)
        log_depth_video(depth, samples, times, props, recording=rec)
        if config.reference:
            views.append(rrb.Spatial2DView(origin="/reference", name="LeRobot reference"))
            fmt = rr.components.ImageFormat(width=w, height=h, channel_datatype="F32")
            rec.log("/reference", rr.DepthImage.from_fields(format=fmt, meter=1.0, depth_range=visible), static=True)
            rec.send_columns("/reference", indexes=index, columns=rr.DepthImage.columns(buffer=[table[frame].tobytes() for frame in codes]))
        if color:
            rec.log("/rgb", rr.VideoStream(codec=rr.VideoCodec.AV1), static=True)
            rec.send_columns("/rgb", indexes=index, columns=rr.VideoStream.columns(sample=color))
            views.append(rrb.Spatial2DView(origin="/rgb", name="RGB"))
        views.append(
            rrb.Spatial3DView(
                origin="/world",
                name="Depth cloud",
                eye_controls=rrb.EyeControls3D(position=(0.0, -0.6, -0.9), look_target=(0.0, 0.0, 1.0), eye_up=(0.0, -1.0, 0.0)),
            )
        )
        rec.send_blueprint(rrb.Blueprint(rrb.Horizontal(*views), collapse_panels=True))
        rec.disconnect()


def main(config: Config) -> None:
    """Verify the HEVC round trip before writing any Rerun data."""
    meta: Metadata = load_metadata(config.dataset / "meta/info.json", config.feature)
    source: Path = _video_path(config, meta, config.feature)
    if config.frames <= 0 or config.output.suffix != ".rrd":
        raise ValueError("expected a positive frame limit and .rrd output")
    if config.focal_length_px is not None and not 0 < config.focal_length_px < math.inf:
        raise ValueError("focal length must be positive and finite")
    streams: list[str] = _probe(source, "stream=codec_name,width,height,has_b_frames,pix_fmt")
    if not streams:
        raise ValueError(f"{source}: no video stream")
    codec, w, h, reorder, fmt = streams[0].split(",")
    if codec != "hevc" or fmt not in ("gray12le", "yuv420p12le"):
        raise ValueError(f"{source}: expected HEVC 12-bit luma, got {codec} {fmt}")
    if int(reorder) and not config.reencode_no_bframes:
        raise ValueError(f"{source}: B-frames require lossless re-encoding")
    codes: UInt16[ndarray, "n h w"] = _luma(source, config.frames, int(w), int(h))
    n: int = len(codes)
    if not n:
        raise ValueError(f"{source}: no frames")
    if (n - 1) * 1e9 / meta.fps >= 2**62:
        raise ValueError(f"{source}: {n} frames at {meta.fps} fps exceed the nanosecond timeline")
    # B-frames put the first n display frames in different packet positions.
    try:
        packets: list[tuple[int, int]] = [(int(pts), int(size)) for pts, size in (line.split(",") for line in _probe(source, "packet=pts,size"))]
    except (ValueError, subprocess.CalledProcessError) as exc:
        # Unknown timestamps prevent RGB alignment but do not invalidate decoded depth.
        print(f"Depth packet timestamps unavailable for {source}: {exc}")
        packets = []
    packets.sort()
    original: str = f"{sum(size for _, size in packets[:n]) / n:.2f}" if len(packets) >= n else "unknown"
    config.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=config.output.parent) as tmp:
        hevc: Path = Path(tmp) / "depth.hevc"
        samples: list[bytes] = _depth_samples(source, hevc, config, meta, codes)
        recovered: UInt16[ndarray, "n h w"] = _luma(hevc, n, int(w), int(h))
        if recovered.shape != codes.shape:
            raise ValueError("HEVC frame count changed")
        mismatched_codes: int = int(np.count_nonzero(recovered != codes))
        table: Float32[ndarray, "4096"] = _reference_table(meta.codes)
        viewer: Float32[ndarray, "4096"] = _viewer_table(meta.codes)
        max_metres_diff_mm: float = 1000 * float(np.max(np.abs(table - viewer)))
        print(
            f"{n} frames, {original} original vs {hevc.stat().st_size / n:.2f} Annex B bytes/frame, "
            f"{mismatched_codes} mismatched codes, max f32 vs f64-table diff {max_metres_diff_mm:.6f} mm across 4096 codes"
        )
        if mismatched_codes:
            raise ValueError("HEVC re-encode changed depth codes")
        raw: Path = Path(tmp) / "raw.rrd"
        color: list[bytes] = _rgb_samples(config, meta, source, [pts for pts, _ in packets], n)
        _write_recording(raw, config, meta, samples, codes, table, color)
        subprocess.run(["rerun", "rrd", "optimize", "--output", str(config.output), str(raw)], check=True)
