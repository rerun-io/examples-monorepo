"""Import a window from a local LeRobot v3 HEVC depth video into a native-viewer recording."""

import json
import math
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Float32, Float64, Int64, UInt16
from numpy import ndarray

from depth_video_viewer.encode import LeRobotCodes, split_ivf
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
    """Matching RGB video. Defaults to the depth key without its _depth suffix if available."""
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
        if type(fps) not in (int, float) or not 0 < fps < math.inf:
            raise ValueError("fps must be positive and finite")
        template = root.get("video_path", "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")
        if not isinstance(template, str) or "{video_key}" not in template:
            raise ValueError("invalid video_path")
        # Reject malformed third-party templates while the metadata path is still available.
        template.format(video_key=feature, chunk_index=0, file_index=0)
        return Metadata(codes, float(fps), template)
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


def _write_recording(
    path: Path, config: Config, meta: Metadata, samples: list[bytes], codes: UInt16[ndarray, "n h w"], table: Float32[ndarray, "4096"]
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
    rgb_key: str = config.rgb_feature or config.feature.removesuffix("_depth")
    rgb: Path = _video_path(config, meta, rgb_key)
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
        if config.rgb_feature or (rgb_key != config.feature and rgb.is_file()):
            cmd: list[str] = ["ffmpeg", "-v", "error", "-i", str(rgb), "-map", "0:v:0", "-frames:v", str(n), "-fps_mode", "passthrough",
                              "-c:v", "libaom-av1", "-usage", "realtime", "-cpu-used", "8", "-threads", "4", "-g", "30", "-f", "ivf", "-"]  # fmt: skip
            color: list[bytes] = split_ivf(subprocess.check_output(cmd))
            if len(color) != n:
                raise ValueError(f"{rgb} has {len(color)} frames for {n} depth frames")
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
    # B-frames put the first n display frames in different packet positions.
    packets: list[tuple[int, int]] = [(int(pts), int(size)) for pts, size in (line.split(",") for line in _probe(source, "packet=pts,size"))]
    original: int = sum(size for _, size in sorted(packets)[:n])
    config.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=config.output.parent) as tmp:
        hevc: Path = Path(tmp) / "depth.hevc"
        samples: list[bytes] = _depth_samples(source, hevc, config, meta, codes)
        recovered: UInt16[ndarray, "n h w"] = _luma(hevc, n, int(w), int(h))
        if recovered.shape != codes.shape:
            raise ValueError("HEVC frame count changed")
        wrong: int = int(np.count_nonzero(recovered != codes))
        table: Float32[ndarray, "4096"] = _reference_table(meta.codes)
        error_mm: float = 1000 * max(float(np.max(np.abs(table[a] - table[b]))) for a, b in zip(codes, recovered, strict=True))
        print(
            f"{n} frames, {original / n:.2f} original vs {hevc.stat().st_size / n:.2f} Annex B bytes/frame, {wrong} mismatched codes, max error {error_mm:.3f} mm"
        )
        if wrong:
            raise ValueError("HEVC re-encode changed depth codes")
        raw: Path = Path(tmp) / "raw.rrd"
        _write_recording(raw, config, meta, samples, codes, table)
        subprocess.run(["rerun", "rrd", "optimize", "--output", str(config.output), str(raw)], check=True)
