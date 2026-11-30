"""rerun-canonical draws a `DepthVideoStream` exactly as stock Rerun draws the same depths.

For each code mapping, two recordings hold one depth sequence under one pinhole, with the same range, colormap and
layout: one as AV1 video (this package's extension), one as a stock depth image. Linear codes compare with 16-bit PNGs
of the same codes (`EncodedDepthImage`, same meter); log codes compare with a float64 decode in metres written out in
this test (not encode.py's table) as `F32` `DepthImage` (meter 1), so a wrong log decode in the viewer cannot pass.
The references hold the codes the stream decodes to (ffmpeg's libdav1d), so the lossy NVENC case checks the viewer too. Each view of the video recording must
equal the same view of the reference recording pixel for pixel, in 2D and as a 3D cloud, at a frame in each GOP. One
3D view adds gsplat splats, so both extensions draw together in one view.
"""

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import rerun as rr
import rerun.blueprint as rrb
from canonical_viewer.pixels import capture, spawn_viewer
from jaxtyping import Float32, Float64, Int64, UInt8, UInt16

from depth_video_viewer.apis.comparison import png_u16
from depth_video_viewer.encode import NVENC_GUARD, Libaom, LinearCodes, LogCodes, Nvenc, decode_av1, encode_av1, to_codes, to_log_codes
from depth_video_viewer.log import DepthVideoProperties, log_depth_video

pytestmark = pytest.mark.golden

PINHOLE = "/world/cam/pinhole"
DEPTH = f"{PINHOLE}/depth"
BOUNDS = f"{PINHOLE}/image_bounds"
SPLATS = "/world/splats"
TIMELINE = "video_time"
FRAMES, GOP = 14, 10
FRAME_NS = 100_000_000
SHOWN_FRAMES = (3, 12)
"""One frame in each GOP: the second needs a seek to the next keyframe."""
RANGE_M = 1.5
EYE = rrb.EyeControls3D(position=(0.0, -0.6, -0.9), look_target=(0.0, 0.0, 1.0), eye_up=(0.0, -1.0, 0.0))


@dataclass(frozen=True, slots=True)
class Case:
    """One code mapping and encoder, drawn at one size."""

    codes: Literal["linear", "log"]
    encoder: Libaom | Nvenc
    width: int
    height: int
    log: LogCodes = LogCodes()
    """For log codes; the default 0.1-20 m gives about 3-8 mm steps across the sequence's 0.5-1.5 m."""


CASES = {
    "linear-libaom": Case("linear", Libaom(), 64, 48),
    "log-libaom": Case("log", Libaom(), 64, 48),
    # LeRobot's parameters: a nonzero shift.
    "log-shift-libaom": Case("log", Libaom(), 64, 48, LogCodes(depth_min=0.01, depth_max=10.0, shift=3.5)),
    # NVENC rejects frames below about 160x96 (128x128 fails on an RTX 5090); its holes need the guard.
    "log-nvenc": Case("log", Nvenc(), 160, 120, LogCodes(guard=NVENC_GUARD)),
}


def reference_metres(codes: UInt16[np.ndarray, "n h w"], log: LogCodes) -> Float64[np.ndarray, "n h w"]:
    """The log decode as the archetype states it, written out here so the reference does not share encode.py's table:
    codes 0 to guard are no depth (0), code c is exp(a + (c - guard - 1) (b - a) / (1022 - guard)) - shift metres."""
    a: float = float(np.log(log.depth_min + log.shift))
    b: float = float(np.log(log.depth_max + log.shift))
    steps: Float64[np.ndarray, "n h w"] = codes.astype(np.float64) - log.guard - 1
    metres: Float64[np.ndarray, "n h w"] = np.exp(a + steps * (b - a) / (1022 - log.guard)) - log.shift
    return np.where(codes > log.guard, metres, 0.0)


def nvenc_available() -> bool:
    probe = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=gray:s=160x120:d=0.1,format=p010le", "-c:v", "av1_nvenc", "-f", "null", "-"]
    return subprocess.run(probe, capture_output=True).returncode == 0


def depth_sequence(width: int, height: int) -> UInt16[np.ndarray, "n h w"]:
    """A tilted plane (600-1500 mm) with a disc that moves right, and a hole of no depth (0) in one corner."""
    y, x = np.mgrid[0:height, 0:width]
    scale: float = width / 64
    frames: list[UInt16[np.ndarray, "h w"]] = []
    for frame in range(FRAMES):
        depth: Float32[np.ndarray, "h w"] = (600.0 + 800.0 * x / (width - 1) + 100.0 * y / (height - 1)).astype(np.float32)
        depth[(x - scale * (8 + 3 * frame)) ** 2 + (y - height // 2) ** 2 < (8 * scale) ** 2] = 500.0
        depth[: int(8 * scale), : int(8 * scale)] = 0.0
        frames.append(depth.astype(np.uint16))
    return np.stack(frames)


@dataclass(frozen=True, slots=True)
class Encoded:
    """The depth sequence of a case, encoded once: both recordings of the case use these samples."""

    code_map: LinearCodes | LogCodes
    display_range: tuple[float, float]
    """In codes for linear codes, in metres for log codes."""
    samples: list[bytes]


def encode_case(case: Case) -> Encoded:
    depth_mm: UInt16[np.ndarray, "n h w"] = depth_sequence(case.width, case.height)
    if case.codes == "linear":
        codes, unit_mm = to_codes(depth_mm)
        return Encoded(LinearCodes(1000.0 / unit_mm), (0.0, 1000.0 * RANGE_M / unit_mm), encode_av1(codes, gop=GOP, encoder=case.encoder))
    return Encoded(case.log, (0.0, RANGE_M), encode_av1(to_log_codes(depth_mm / 1000.0, case.log), gop=GOP, encoder=case.encoder))


def write_scene(path: Path, case: Case, encoded: Encoded, as_video: bool) -> dict[str, rrb.View]:
    """Save the depth sequence as video or as the stock reference, with splats and the same layout either way; return
    its views by name.

    The reference holds the codes the video decodes to (ffmpeg's libdav1d; for libaom these are the encoded codes), as
    stock Rerun draws them: linear codes as 16-bit PNGs with the same meter, log codes as their float64 decode in
    metres (`F32`, meter 1) with the guard codes as no depth.
    """
    width, height = case.width, case.height
    code_map, display_range, samples = encoded.code_map, encoded.display_range, encoded.samples
    times_ns: Int64[np.ndarray, "n"] = np.arange(FRAMES, dtype=np.int64) * FRAME_NS
    views: dict[str, rrb.View] = {
        "2d": rrb.Spatial2DView(origin=PINHOLE, visual_bounds=rrb.VisualBounds2D(x_range=[0.0, float(width)], y_range=[0.0, float(height)])),
        "cloud": rrb.Spatial3DView(origin="/world", contents=["/world/**", f"- {SPLATS}", f"- {BOUNDS}"], eye_controls=EYE, background=[20, 20, 24]),
        "cloud+splats": rrb.Spatial3DView(origin="/world", contents=["/world/**", f"- {BOUNDS}"], eye_controls=EYE, background=[20, 20, 24]),
    }
    recording = rr.RecordingStream("depth-video-canonical-pixels", recording_id=f"depth-video-canonical-pixels-{path.stem}")
    recording.save(path)
    recording.send_blueprint(rrb.Blueprint(rrb.Horizontal(*views.values()), collapse_panels=True))
    # Explicit frustum and axis sizes: Rerun's defaults follow the scene bounds, which the out-of-tree visualizer cannot
    # extend (the reference's stock visualizer does), so the defaults would differ between the two recordings.
    pinhole = rr.Pinhole(focal_length=60.0 * width / 64, width=width, height=height, image_plane_distance=0.3)
    recording.log(PINHOLE, pinhole, rr.TransformAxes3D(0.1), static=True)
    index = [rr.TimeColumn(TIMELINE, duration=times_ns.astype("timedelta64[ns]"))]
    if as_video:
        props = DepthVideoProperties(code_map, case.encoder, rr.components.Colormap.Turbo, display_range, point_fill_ratio=1.0)
        log_depth_video(DEPTH, samples, times_ns, props, timeline=TIMELINE, recording=recording)
    else:
        decoded: UInt16[np.ndarray, "n h w"] = decode_av1(samples, height, width)
        if isinstance(code_map, LinearCodes):
            recording.log(DEPTH, rr.EncodedDepthImage.from_fields(media_type="image/png", meter=code_map.meter, depth_range=display_range, colormap="turbo",
                                                                  point_fill_ratio=1.0), static=True)  # fmt: skip
            recording.send_columns(DEPTH, indexes=index, columns=rr.EncodedDepthImage.columns(blob=[png_u16(frame) for frame in decoded]))
        else:
            depth_m: Float64[np.ndarray, "n h w"] = reference_metres(decoded, code_map)
            f32 = rr.components.ImageFormat(width=width, height=height, channel_datatype="F32")
            recording.log(DEPTH, rr.DepthImage.from_fields(format=f32, meter=1.0, depth_range=display_range, colormap="turbo", point_fill_ratio=1.0),
                          static=True)  # fmt: skip
            recording.send_columns(DEPTH, indexes=index, columns=rr.DepthImage.columns(buffer=[d.astype(np.float32).tobytes() for d in depth_m]))
    # The out-of-tree visualizer gives a 2D view no bounds; a transparent box over the image does (both recordings have it).
    recording.log(BOUNDS, rr.Boxes2D(mins=[0, 0], sizes=[width, height], colors=[[0, 0, 0, 0]]), static=True)
    recording.log(SPLATS, rr.GaussianSplats3D(centers=[[-0.25, -0.15, 0.7], [0.25, 0.15, 0.8]], scales=[[0.08, 0.05, 0.02], [0.05, 0.08, 0.02]],
                                              quaternions=[[0, 0, 0, 1], [0, 0, 0, 1]], colors=[[255, 60, 200, 255], [60, 255, 120, 255]]),
                  static=True)  # fmt: skip
    recording.flush()
    recording.disconnect()
    return views


@pytest.mark.parametrize("case_name", list(CASES))
def test_depth_video_draws_the_reference_alone_and_beside_splats(canonical_viewer: Path, tmp_path: Path, case_name: str) -> None:
    case: Case = CASES[case_name]
    if isinstance(case.encoder, Nvenc) and not nvenc_available():
        pytest.skip("av1_nvenc is not available (needs an NVIDIA GPU with AV1 NVENC)")
    encoded: Encoded = encode_case(case)
    shown: dict[tuple[bool, str, int], UInt8[np.ndarray, "h w 3"]] = {}
    messages: list[str] = []
    problems: list[str] = []
    # Reference first: its pixels are what each video view must reach once its frame has decoded.
    for as_video in (False, True):
        kind: str = f"{case_name}-{'video' if as_video else 'reference'}"
        recording_path: Path = tmp_path / f"depth-{kind}.rrd"
        views: dict[str, rrb.View] = write_scene(recording_path, case, encoded, as_video)
        with spawn_viewer(canonical_viewer, tmp_path / f"{kind}-state") as viewer:
            viewer.open(str(recording_path))
            for frame in SHOWN_FRAMES:
                viewer.set_time(TIMELINE, duration=np.timedelta64(frame * FRAME_NS, "ns"), play_state="paused")
                for name, view in views.items():
                    path: Path = tmp_path / f"{kind}-{name}-{frame}.png"
                    deadline: float = time.monotonic() + 60.0
                    pixels = capture(viewer, view, path)
                    while as_video and not np.array_equal(pixels, shown[False, name, frame]) and (remaining := deadline - time.monotonic()) > 0:
                        pixels = capture(viewer, view, path, timeout_s=remaining)
                    shown[as_video, name, frame] = pixels
            logs = viewer.get_logs()
        messages += [entry.message for entry in logs]
        problems += [f"{entry.level} {entry.target}: {entry.message}" for entry in logs if entry.level in ("ERROR", "WARN")]

    for name in views:
        for frame in SHOWN_FRAMES:
            video, reference = shown[True, name, frame], shown[False, name, frame]
            assert video.shape == reference.shape, f"{name}, frame {frame}"
            differ: float = float((video != reference).mean())
            assert differ == 0.0, f"{case_name} {name}, frame {frame}: the video differs from the reference in {differ:.4%} of values"
        first, second = (shown[True, name, frame] for frame in SHOWN_FRAMES)
        assert not np.array_equal(first, second), f"{name}: both frames draw the same pixels"
    # The magenta splat: turbo never has red and blue high together, so only the gsplat extension draws these pixels.
    for frame in SHOWN_FRAMES:
        magenta: dict[str, float] = {}
        for name in ("cloud", "cloud+splats"):
            rgb = shown[True, name, frame].astype(np.int16)
            magenta[name] = float(((rgb[..., 0] > 180) & (rgb[..., 2] > 140) & (rgb[..., 1] < 120)).mean())
        assert magenta["cloud"] == 0.0 and magenta["cloud+splats"] > 0.002, f"frame {frame}: magenta splat pixels {magenta}"
    for extension in ("gsplat", "depth-video"):
        assert f"canonical viewer: extension {extension} registered" in messages
    assert not problems, problems
