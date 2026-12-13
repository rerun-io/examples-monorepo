import json
import math
import os
import re
import stat
import subprocess as sp
import tempfile
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from string import Formatter

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Int64, UInt16
from numpy import ndarray

from depth_video_viewer.encode import MAX_GOP, LeRobotCodes, require, split_hevc, split_ivf
from depth_video_viewer.log import DepthVideoProperties, log_depth_video

_MEDIA_IN: list[str] = ["-protocol_whitelist", "file,pipe"]


@dataclass(frozen=True, slots=True)
class Config:
    dataset: Path
    output: Path
    feature: str = "observation.images.top_depth"
    frames: int = 120
    chunk_index: int = 0
    file_index: int = 0
    reference: bool = False
    reencode_no_bframes: bool = True
    rgb_feature: str | None = None
    focal_length_px: float | None = None


@dataclass(frozen=True, slots=True)
class Metadata:
    codes: LeRobotCodes
    fps: float
    video_path: str
    single_episode_frames: int | None = None


def load_metadata(path: Path, feature: str) -> Metadata:
    try:
        root = json.loads(path.read_text())
        info = root["features"][feature]["info"]
        require(info["is_depth_map"] is True and isinstance(info["video.use_log"], bool), "expected a depth map with boolean video.use_log")
        nums: list[float] = [float(info[k]) for k in ("video.depth_min", "video.depth_max", "video.shift") if type(info[k]) in (int, float)]
        require(len(nums) == 3, "video.depth_min, video.depth_max, video.shift must be numeric")
        codes: LeRobotCodes = LeRobotCodes(nums[0], nums[1], nums[2], info["video.use_log"])
        fps = info.get("video.fps", root.get("fps"))
        require(type(fps) in (int, float) and 0 < fps <= 1_000_000 and 1e9 / fps < 2**62, "invalid fps or frame period")
        tpl = root.get("video_path", "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")
        require(isinstance(tpl, str), "expected a video_path string")
        fields = [(k, spec, conv) for _, k, spec, conv in Formatter().parse(tpl) if k is not None]
        for key, spec, conv in fields:
            require(key in ("video_key", "chunk_index", "file_index") and conv is None and (not spec or (key != "video_key" and bool(re.fullmatch(r"0?(?:[0-9]|10)?d", spec)))), f"invalid video_path field/format {key!r}/{spec!r}")
        require(any(k == "video_key" for k, _, _ in fields), "video_path requires {video_key}")
        episodes, n = root.get("total_episodes"), root.get("total_frames")
        return Metadata(codes, float(fps), tpl, n if type(episodes) is int and episodes == 1 and type(n) is int and n > 0 else None)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path} ({feature}): {exc}") from exc


def _regular_in_root(root: Path, path: Path) -> Path:
    resolved: Path = path.resolve()
    require(resolved.is_relative_to(root.resolve()) and resolved.exists() and stat.S_ISREG(resolved.stat().st_mode), f"{path}: invalid regular file")
    return resolved


def _probe(path: Path, entries: str, fmt: str = "mov") -> list[str]:
    return sp.check_output(["ffprobe", "-v", "error", *_MEDIA_IN, "-f", fmt, "-select_streams", "v:0", "-of", "csv=p=0", "-show_entries", entries, str(path)], text=True, timeout=120).splitlines()


def _luma(path: Path, frames: int, w: int, h: int, fmt: str = "mov") -> UInt16[ndarray, "n h w"]:
    cmd = ["ffmpeg", "-v", "error", "-xerror", "-noauto_conversion_filters", "-max_pixels", "134217728", *_MEDIA_IN, "-f", fmt, "-i", str(path), "-map", "0:v:0", "-vf", "extractplanes=y", "-fps_mode", "passthrough", "-frames:v", str(frames), "-f", "rawvideo", "-"]
    return np.frombuffer(sp.check_output(cmd, timeout=120), "<u2").reshape(-1, h, w)


def validate_hevc_seekability(samples: list[bytes]) -> None:
    keys: list[int] = [i for i, s in enumerate(samples) if re.search(rb"\x00\x00\x01[\x20-\x2b].", s, re.DOTALL)]
    require(bool(keys) and keys[0] == 0, "frame 0 must be a keyframe, re-encode with --reencode-no-bframes")
    require(np.diff([*keys, len(samples)]).max() <= MAX_GOP, f"GOP exceeds {MAX_GOP}, re-encode with --reencode-no-bframes")


def _rgb_samples(cfg: Config, meta: Metadata, source: Path, depth_pts: list[int], n: int) -> list[bytes]:
    rgb_key: str = cfg.rgb_feature or cfg.feature.removesuffix("_depth")
    cand: Path = cfg.dataset / meta.video_path.format(video_key=rgb_key, chunk_index=cfg.chunk_index, file_index=cfg.file_index)
    if cfg.rgb_feature is None and (rgb_key == cfg.feature or not cand.exists()):
        return []
    rgb: Path = _regular_in_root(cfg.dataset, cand)
    try:
        require(meta.single_episode_frames is not None and not cfg.chunk_index and not cfg.file_index and rgb != source, "unverified episode")
        for media, pts in ((source, depth_pts), (rgb, sorted(map(int, _probe(rgb, "packet=pts"))))):
            rate, tb = _probe(media, "stream=avg_frame_rate,time_base")[0].split(",")
            step: Fraction = 1 / (Fraction(tb) * Fraction(str(meta.fps)))
            require(len(pts) == meta.single_episode_frames and Fraction(rate) == Fraction(str(meta.fps)) and all(t == i * step for i, t in enumerate(pts)), f"{media}: clock mismatch")
        color: list[bytes] = split_ivf(sp.check_output(["ffmpeg", "-v", "error", "-xerror", "-max_pixels", "134217728", *_MEDIA_IN, "-f", "mov", "-i", str(rgb), *f"-map 0:v:0 -frames:v {n} -fps_mode passthrough -c:v libaom-av1 -usage realtime -cpu-used 8 -threads 4 -g 30 -f ivf -".split()], timeout=120))
        require(len(color) == n, f"{len(color)} RGB frames for {n} depth frames")
        return color
    except (IndexError, ValueError, ZeroDivisionError, sp.CalledProcessError, sp.TimeoutExpired) as exc:
        print(f"Omitting RGB {rgb}: {exc}")
        return []


def main(config: Config) -> None:
    meta: Metadata = load_metadata(_regular_in_root(config.dataset, config.dataset / "meta/info.json"), config.feature)
    source: Path = _regular_in_root(config.dataset, config.dataset / meta.video_path.format(video_key=config.feature, chunk_index=config.chunk_index, file_index=config.file_index))
    require(config.frames > 0 and config.output.suffix == ".rrd" and (config.focal_length_px is None or 0 < config.focal_length_px < math.inf), "invalid frames, output or focal length")
    streams: list[str] = _probe(source, "stream=codec_name,width,height,has_b_frames,pix_fmt")
    require(bool(streams), f"{source}: no video stream")
    codec, width, height, reorder, fmt = streams[0].split(",")
    require(codec == "hevc" and fmt in ("gray12le", "yuv420p12le"), f"{source}: expected HEVC 12-bit luma, got {codec} {fmt}")
    require(not int(reorder) or config.reencode_no_bframes, f"{source}: B-frames require lossless re-encoding")
    w_px, h_px = int(width), int(height)
    require(0 < w_px * h_px <= 128 << 20 and config.frames * w_px * h_px * 2 <= 1 << 30, f"{source}: frame buffer exceeds limit")
    codes: UInt16[ndarray, "n h w"] = _luma(source, config.frames, w_px, h_px)
    n, h, w = codes.shape
    require(n > 0 and (n - 1) * 1e9 / meta.fps < 2**62, f"{source}: empty or overflowing nanosecond timeline")
    try:
        packets: list[tuple[int, int]] = sorted((int(t), int(s)) for t, s in (row.split(",") for row in _probe(source, "packet=pts,size")))
    except (ValueError, sp.CalledProcessError, sp.TimeoutExpired) as exc:
        print(f"Depth packet timestamps unavailable for {source}: {exc}")
        packets = []
    config.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=config.output.parent) as tmp:
        hevc, raw, opt = Path(tmp) / "depth.hevc", Path(tmp) / "raw.rrd", Path(tmp) / "opt.rrd"
        if config.reencode_no_bframes:
            t0: float = time.perf_counter()
            sp.run(f"ffmpeg -v error -f rawvideo -pix_fmt gray12le -s {w}x{h} -r {meta.fps} -i - -c:v libx265 -preset medium -threads 8 -x265-params lossless=1:bframes=0:keyint=30:min-keyint=30:repeat-headers=1:pools=8:log-level=error".split() + [hevc], input=codes.tobytes(), check=True, timeout=120)
            print(f"x265 lossless {n / (time.perf_counter() - t0):.2f} fps")
        else:
            sp.run(["ffmpeg", "-v", "error", *_MEDIA_IN, "-f", "mov", "-i", source, *f"-map 0:v:0 -frames:v {n} -c:v copy -bsf:v hevc_mp4toannexb".split(), hevc], check=True, timeout=120)
        require(_probe(hevc, "stream=has_b_frames", "hevc") == ["0"], "expected one Annex B access unit per frame without B-frames")
        samples: list[bytes] = split_hevc(hevc.read_bytes(), list(map(int, _probe(hevc, "packet=size", "hevc"))), n)
        if not config.reencode_no_bframes:
            validate_hevc_seekability(samples)
        recovered: UInt16[ndarray, "n h w"] = _luma(hevc, n, w, h, "hevc")
        require(recovered.shape == codes.shape, "HEVC frame count changed")
        mismatched: int = int(np.count_nonzero(recovered != codes))
        table, viewer = meta.codes.depth_tables()
        orig: str = f"{sum(s for _, s in packets[:n]) / n:.2f}" if len(packets) >= n else "unknown"
        print(f"{n} frames, {orig} original vs {hevc.stat().st_size / n:.2f} Annex B bytes/frame, {mismatched} mismatched codes, max f32 vs f64-table diff {1000 * float(np.max(np.abs(table - viewer))):.6f} mm across 4096 codes")
        require(not mismatched, "HEVC re-encode changed depth codes")
        color: list[bytes] = _rgb_samples(config, meta, source, [pts for pts, _ in packets], n)
        times: Int64[ndarray, "n"] = np.rint(np.arange(n) * (1e9 / meta.fps)).astype(np.int64)
        index, bounds = [rr.TimeColumn("video_time", duration=times.astype("timedelta64[ns]"))], np.percentile(table[codes[0]], [1, 99])
        visible: tuple[float, float] = (float(bounds[0]), float(bounds[1])) if bounds[0] < bounds[1] else (meta.codes.depth_min, meta.codes.depth_max)
        views: list[rrb.View] = [rrb.Spatial2DView(origin="/world/camera/depth", name="H.265 depth")]
        with rr.RecordingStream("lerobot-depth") as rec:
            rec.save(raw)
            rec.log("/world/camera", rr.Pinhole(focal_length=config.focal_length_px or float(w), width=w, height=h, image_plane_distance=0.1), static=True)
            log_depth_video("/world/camera/depth", samples, times, DepthVideoProperties(meta.codes, depth_range=visible, codec=rr.VideoCodec.H265), recording=rec)
            if config.reference:
                views.append(rrb.Spatial2DView(origin="/reference", name="LeRobot reference"))
                rec.log("/reference", rr.DepthImage.from_fields(format=rr.components.ImageFormat(width=w, height=h, channel_datatype="F32"), meter=1.0, depth_range=visible), static=True)
                rec.send_columns("/reference", indexes=index, columns=rr.DepthImage.columns(buffer=[table[f].tobytes() for f in codes]))
            if color:
                rec.log("/rgb", rr.VideoStream(codec=rr.VideoCodec.AV1), static=True)
                rec.send_columns("/rgb", indexes=index, columns=rr.VideoStream.columns(sample=color))
                views.append(rrb.Spatial2DView(origin="/rgb", name="RGB"))
            views.append(rrb.Spatial3DView(origin="/world", name="Depth cloud", eye_controls=rrb.EyeControls3D(position=(0.0, -0.6, -0.9), look_target=(0.0, 0.0, 1.0), eye_up=(0.0, -1.0, 0.0))))
            rec.send_blueprint(rrb.Blueprint(rrb.Horizontal(*views), collapse_panels=True))
            rec.disconnect()
        sp.run(["rerun", "rrd", "optimize", "--output", str(opt), str(raw)], check=True, timeout=120)
        os.replace(opt, config.output)
