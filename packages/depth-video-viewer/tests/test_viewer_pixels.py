"""Compare canonical depth and segmentation pixels to stock Rerun in two GOPs.

AV1 depth also shares a 3D view with gsplat. HEVC depth uses the full 12-bit LeRobot range.
The segmentation reference carries the same class annotations as the PNG and video recordings.
"""

import subprocess
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import rerun as rr
import rerun.blueprint as rrb
from canonical_viewer.pixels import capture, spawn_viewer
from jaxtyping import Float32, Float64, Int64, UInt8, UInt16

from depth_video_viewer import segmentation as seg
from depth_video_viewer.apis.comparison import png_u16
from depth_video_viewer.encode import LeRobotCodes, LinearCodes, LogCodes, encode_av1, to_codes, to_log_codes
from depth_video_viewer.log import DepthVideoProperties, log_depth_video

pytestmark = pytest.mark.golden

PINHOLE = "/world/cam/pinhole"
DEPTH = f"{PINHOLE}/depth"
SPLATS = "/world/splats"
TIMELINE = "video_time"
WIDTH, HEIGHT, FRAMES, GOP = 64, 48, 14, 10
FRAME_NS = 100_000_000
SHOWN_FRAMES = (3, 12)
"""One frame in each GOP: the second needs a seek to the next keyframe."""
LOG = LogCodes(depth_min=0.4, depth_max=2.0)
"""Log codes over the sequence's depths (0.5-1.5 m): 0.6-1.9 mm steps."""
BACKGROUND = (20, 20, 24)
EYE = rrb.EyeControls3D(position=(0.0, -0.6, -0.9), look_target=(0.0, 0.0, 1.0), eye_up=(0.0, -1.0, 0.0))


def depth_sequence() -> UInt16[np.ndarray, "n h w"]:
    """A tilted plane (600-1500 mm) with a disc that moves right, and a hole of no depth (0) in one corner."""
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
    frames: list[UInt16[np.ndarray, "h w"]] = []
    for frame in range(FRAMES):
        depth: Float32[np.ndarray, "h w"] = (600.0 + 800.0 * x / (WIDTH - 1) + 100.0 * y / (HEIGHT - 1)).astype(np.float32)
        depth[(x - 8 - 3 * frame) ** 2 + (y - HEIGHT // 2) ** 2 < 8**2] = 500.0
        depth[:8, :8] = 0.0
        frames.append(depth.astype(np.uint16))
    return np.stack(frames)


def reference_metres(codes: UInt16[np.ndarray, "n h w"]) -> Float64[np.ndarray, "n h w"]:
    """The log decode as the archetype states it: code 0 is no depth, code c is exp(a + (c - 1) (b - a) / 1022)."""
    a: float = float(np.log(LOG.depth_min))
    b: float = float(np.log(LOG.depth_max))
    metres: Float64[np.ndarray, "n h w"] = np.exp(a + (codes.astype(np.float64) - 1) * (b - a) / 1022)
    return np.where(codes > 0, metres, 0.0)


DepthMode = Literal["linear", "log", "lerobot"]
LEROBOT = LeRobotCodes(depth_min=0.5, depth_max=1.5, shift=3.5, use_log=True)


def lerobot_codes() -> UInt16[np.ndarray, "n h w"]:
    """Span all 12 bits, including zero (a valid depth) on the moving disc."""
    return ((depth_sequence().clip(min=500).astype(np.float64) - 500) * 4095 / 1000).astype(np.uint16)


def lerobot_metres(codes: UInt16[np.ndarray, "n h w"]) -> Float32[np.ndarray, "n h w"]:
    """Geometric interpolation between shifted endpoints, using the full 12-bit range."""
    return (4.0 * (5.0 / 4.0) ** (codes.astype(np.float64) / 4095) - 3.5).astype(np.float32)


def hevc_samples(codes: UInt16[np.ndarray, "n h w"]) -> list[bytes]:
    """Split the lossless Annex B stream at packet boundaries, with a closed GOP for each seek."""
    params: str = f"lossless=1:bframes=0:keyint={GOP}:scenecut=0:open-gop=0:repeat-headers=1:pools=1:log-level=error"
    cmd: list[str] = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray12le", "-s", f"{WIDTH}x{HEIGHT}", "-i", "-",
                      "-c:v", "libx265", "-x265-params", params, "-f", "hevc", "-"]  # fmt: skip
    stream: bytes = subprocess.check_output(cmd, input=codes.tobytes())
    probe: list[str] = ["ffprobe", "-v", "error", "-f", "hevc", "-show_entries", "packet=pos,size", "-of", "csv=p=0", "-"]
    packets: list[bytes] = subprocess.check_output(probe, input=stream).splitlines()
    return [stream[pos : pos + size] for size, pos in (map(int, line.split(b",")) for line in packets)]


def write_scene(path: Path, mode: DepthMode, as_video: bool, *, hover: bool = False) -> dict[str, rrb.View]:
    """Use the same camera and layout for the stream and its stock reference."""
    depth_mm: UInt16[np.ndarray, "n h w"] = depth_sequence()
    times_ns: Int64[np.ndarray, "n"] = np.arange(FRAMES, dtype=np.int64) * FRAME_NS
    views: dict[str, rrb.View] = {
        "2d": rrb.Spatial2DView(origin=PINHOLE),  # frames itself: the visualizer reports the depth frame's 2D bounds, as DepthImage does
        "cloud": rrb.Spatial3DView(
            origin="/world", contents=["/world/**", f"- {SPLATS}"], eye_controls=EYE, background=list(BACKGROUND)
        ),
    }

    if hover:
        views = {"2d": rrb.Spatial2DView(origin=PINHOLE, name="depth")}
    elif mode != "lerobot":
        views["cloud+splats"] = rrb.Spatial3DView(origin="/world", contents=["/world/**"], eye_controls=EYE, background=list(BACKGROUND))
    recording = rr.RecordingStream("depth-video-canonical-pixels", recording_id=f"depth-video-canonical-pixels-{mode}-{as_video}")
    recording.save(path)
    recording.send_blueprint(rrb.Blueprint(rrb.Horizontal(*views.values()), collapse_panels=True))
    # Explicit frustum and axis sizes: Rerun's defaults follow the scene bounds, which the out-of-tree visualizer cannot
    # extend (the PNG cloud's stock visualizer does), so the defaults would differ between the two recordings.
    recording.log(PINHOLE, rr.Pinhole(focal_length=60.0, width=WIDTH, height=HEIGHT, image_plane_distance=0.3), rr.TransformAxes3D(0.1), static=True)
    index = [rr.TimeColumn(TIMELINE, duration=times_ns.astype("timedelta64[ns]"))]
    mapping: LinearCodes | LogCodes | LeRobotCodes
    if mode == "lerobot":
        codes, mapping, visible = lerobot_codes(), LEROBOT, (0.0, 1.5)
    elif mode == "log":
        codes, mapping, visible = to_log_codes(depth_mm / 1000.0, LOG), LOG, (0.0, 1.5)
    else:
        codes, unit_mm = to_codes(depth_mm)
        mapping, visible = LinearCodes(1000.0 / unit_mm), (0.0, 1500.0 / unit_mm)
    if as_video:
        codec = rr.VideoCodec.H265 if mode == "lerobot" else rr.VideoCodec.AV1
        samples: list[bytes] = hevc_samples(codes) if mode == "lerobot" else encode_av1(codes, gop=GOP)
        props = DepthVideoProperties(mapping, rr.components.Colormap.Turbo, visible, point_fill_ratio=1.0, codec=codec)
        log_depth_video(DEPTH, samples, times_ns, props, timeline=TIMELINE, recording=recording)
    elif not isinstance(mapping, LinearCodes):
        f32 = rr.components.ImageFormat(width=WIDTH, height=HEIGHT, channel_datatype="F32")
        recording.log(
            DEPTH, rr.DepthImage.from_fields(format=f32, meter=1.0, depth_range=visible, colormap="turbo", point_fill_ratio=1.0), static=True
        )
        metres = lerobot_metres(codes) if mode == "lerobot" else reference_metres(codes).astype(np.float32)
        buffers = [d.tobytes() for d in metres]
        recording.send_columns(DEPTH, indexes=index, columns=rr.DepthImage.columns(buffer=buffers))
    else:
        recording.log(DEPTH, rr.EncodedDepthImage.from_fields(media_type="image/png", meter=mapping.meter, depth_range=visible, colormap="turbo",
                                                              point_fill_ratio=1.0), static=True)  # fmt: skip
        recording.send_columns(DEPTH, indexes=index, columns=rr.EncodedDepthImage.columns(blob=[png_u16(frame) for frame in codes]))
    if "cloud+splats" in views:
        recording.log(SPLATS, rr.GaussianSplats3D(centers=[[-0.25, -0.15, 0.7], [0.25, 0.15, 0.8]], scales=[[0.08, 0.05, 0.02], [0.05, 0.08, 0.02]],
                                                  quaternions=[[0, 0, 0, 1], [0, 0, 0, 1]], colors=[[255, 60, 200, 255], [60, 255, 120, 255]]),
                      static=True)  # fmt: skip
    recording.flush()
    recording.disconnect()
    return views


@pytest.mark.parametrize("log", [False, True], ids=["linear", "log"])
def test_depth_video_draws_the_reference_alone_and_beside_splats(canonical_viewer: Path, tmp_path: Path, log: bool) -> None:
    compare_depth_views(canonical_viewer, tmp_path, "log" if log else "linear")


def test_lerobot_pixels(canonical_viewer: Path, tmp_path: Path) -> None:
    """Catch reserving code zero, dropping the log shift or using a stale HEVC frame in the image or cloud."""
    compare_depth_views(canonical_viewer, tmp_path, "lerobot")


def compare_depth_views(canonical_viewer: Path, tmp_path: Path, mode: DepthMode) -> None:
    shown: dict[tuple[bool, str, int], UInt8[np.ndarray, "h w 3"]] = {}
    messages: list[str] = []
    problems: list[str] = []
    # Reference first: its pixels are what each video view must reach once its frame has decoded.
    for as_video in (False, True):
        recording_path: Path = tmp_path / f"depth-{'video' if as_video else 'reference'}.rrd"
        views: dict[str, rrb.View] = write_scene(recording_path, mode, as_video)
        with spawn_viewer(canonical_viewer, tmp_path / f"{'video' if as_video else 'reference'}-state") as viewer:
            viewer.open(str(recording_path))
            for frame in SHOWN_FRAMES:
                viewer.set_time(TIMELINE, duration=np.timedelta64(frame * FRAME_NS, "ns"), play_state="paused")
                for name, view in views.items():
                    path: Path = tmp_path / f"{'video' if as_video else 'reference'}-{name}-{frame}.png"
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
            assert differ == 0.0, f"{name}, frame {frame}: the video differs from the reference in {differ:.4%} of values"
        first, second = (shown[True, name, frame] for frame in SHOWN_FRAMES)
        assert not np.array_equal(first, second), f"{name}: both frames draw the same pixels"
    if "cloud+splats" in views:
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


VIDEO = f"{PINHOLE}/video"
COLOR_SCALE = 2
"""The colour video is twice the depth's resolution and frame rate (registered: same camera, same image)."""


def palette(color_frame: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Left and right colours of a colour frame: mid-tones, so a missing sRGB decode shows. Each frame the test expects
    (the one at a cursor's depth sample) has its own pair; every other frame shares one pair per parity, so any other
    frame drawn instead shows: the cursor's newer, odd frame, the previous depth sample's, or a stale one after a seek."""
    targets = [2 * (cursor // FRAME_NS) for cursor in CURSORS_NS]
    if color_frame in targets:
        return (((60, 140, 200), (200, 90, 50)), ((150, 60, 170), (90, 170, 80)))[targets.index(color_frame)]
    if color_frame % 2 == 0:
        return ((110, 110, 40), (170, 120, 220))
    return ((230, 200, 120), (40, 60, 110))


def color_video_samples() -> list[bytes]:
    """2 * FRAMES frames of an 8-bit AV1 colour video at twice the depth's rate and resolution, split left/right."""

    from depth_video_viewer.encode import split_ivf

    width, height = COLOR_SCALE * WIDTH, COLOR_SCALE * HEIGHT
    frames: list[bytes] = []
    for k in range(2 * FRAMES):
        left, right = palette(k)
        frame: UInt8[np.ndarray, "h w 3"] = np.zeros((height, width, 3), np.uint8)
        frame[:, : width // 2] = left
        frame[:, width // 2 :] = right
        frames.append(frame.tobytes())
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", "20",
           "-i", "pipe:0", "-c:v", "libaom-av1", "-usage", "realtime", "-cpu-used", "8", "-lag-in-frames", "0", "-crf", "4",
           "-pix_fmt", "yuv444p", "-g", str(2 * GOP), "-f", "ivf", "pipe:1"]  # fmt: skip
    samples = split_ivf(subprocess.run(cmd, input=b"".join(frames), stdout=subprocess.PIPE, check=True).stdout)
    assert len(samples) == 2 * FRAMES
    return samples


def write_colored_scene(path: Path, colored: bool) -> rrb.View:
    """The depth video with a registered colour video; `colored` adds `color_reference`. Returns the 3D cloud view."""
    codes, unit_mm = to_codes(depth_sequence())
    times_ns: Int64[np.ndarray, "n"] = np.arange(FRAMES, dtype=np.int64) * FRAME_NS
    color_times_ns: Int64[np.ndarray, "n"] = np.arange(2 * FRAMES, dtype=np.int64) * (FRAME_NS // 2)
    view = rrb.Spatial3DView(origin="/world", contents=["/world/**", f"- {VIDEO}"], eye_controls=EYE, background=list(BACKGROUND))
    recording = rr.RecordingStream("depth-video-color-reference", recording_id=f"depth-video-color-reference-{colored}")
    recording.save(path)
    recording.send_blueprint(rrb.Blueprint(view, collapse_panels=True))
    recording.log(PINHOLE, rr.Pinhole(focal_length=60.0, width=WIDTH, height=HEIGHT, image_plane_distance=0.3), rr.TransformAxes3D(0.1), static=True)
    props = DepthVideoProperties(LinearCodes(1000.0 / unit_mm), rr.components.Colormap.Turbo, (0.0, 1500.0 / unit_mm), point_fill_ratio=1.0,
                                 color_reference=VIDEO if colored else None)  # fmt: skip
    log_depth_video(DEPTH, encode_av1(codes, gop=GOP), times_ns, props, timeline=TIMELINE, recording=recording)
    recording.log(VIDEO, rr.VideoStream(codec=rr.VideoCodec.AV1), static=True)
    recording.send_columns(VIDEO, indexes=[rr.TimeColumn(TIMELINE, duration=color_times_ns.astype("timedelta64[ns]"))],
                           columns=rr.VideoStream.columns(sample=color_video_samples()))  # fmt: skip
    recording.flush()
    recording.disconnect()
    return view


TOAST_ROWS = 60
"""Rows at the top of a 3D capture that the start-up toast may cover (it is about 30 px high)."""
CURSORS_NS = (12 * FRAME_NS + 3 * FRAME_NS // 4, 3 * FRAME_NS + 3 * FRAME_NS // 4)
"""Between depth samples (the colour has a newer, odd-numbered frame there), in the second GOP, then a seek back."""


def test_color_reference_colors_the_cloud_from_the_registered_video(canonical_viewer: Path, tmp_path: Path) -> None:
    background = np.array(BACKGROUND)
    shown: dict[tuple[bool, int], UInt8[np.ndarray, "h w 3"]] = {}
    problems: list[str] = []
    for colored in (False, True):
        recording_path: Path = tmp_path / f"color-{colored}.rrd"
        view = write_colored_scene(recording_path, colored)
        with spawn_viewer(canonical_viewer, tmp_path / f"color-{colored}-state") as viewer:
            viewer.open(str(recording_path))
            for cursor in CURSORS_NS:
                viewer.set_time(TIMELINE, duration=np.timedelta64(cursor, "ns"), play_state="paused")
                expected = palette(2 * (cursor // FRAME_NS))  # the colour frame at the depth sample's time
                path: Path = tmp_path / f"color-{colored}-{cursor}.png"
                deadline: float = time.monotonic() + 60.0
                # `capture` returns settled pixels; with a colour reference, also wait for the expected colours (the
                # colour frame decodes asynchronously; until then the cloud keeps its colormap).
                pixels = capture(viewer, view, path)
                while colored and _share(pixels, expected[0]) == 0.0 and (remaining := deadline - time.monotonic()) > 0:
                    pixels = capture(viewer, view, path, timeout_s=remaining)
                shown[colored, cursor] = pixels
            problems += [f"{e.level} {e.target}: {e.message}" for e in viewer.get_logs() if e.level in ("ERROR", "WARN")]

    for cursor in CURSORS_NS:
        plain, colored_px = shown[False, cursor], shown[True, cursor]
        # Same geometry: the colour source changes colours only, so the points cover the same pixels. Anti-aliased
        # point edges blend each colour into the background differently, so each covered pixel must lie within one
        # pixel of the other image's coverage.
        # The top rows are left out: the viewer's start-up toast ("Listening for gRPC connections") can still cover the
        # top-right corner in one capture; the cloud lies well below it.
        covered_plain = np.abs(plain[TOAST_ROWS:].astype(np.int16) - background).sum(-1) > 12
        covered_colored = np.abs(colored_px[TOAST_ROWS:].astype(np.int16) - background).sum(-1) > 12
        outside = max(_outside_one_pixel(covered_plain, covered_colored), _outside_one_pixel(covered_colored, covered_plain))
        assert covered_plain.mean() > 0.05 and outside < 0.001, f"{cursor}: coverage {covered_plain.mean():.3f}, outside {outside:.4f}"
        # The colours of the colour frame at the depth sample's time, sRGB-decoded and re-encoded unchanged: each half
        # shows its expected mid-tone; no colour of any other frame appears.
        left, right = palette(2 * (cursor // FRAME_NS))
        shares = {"left": _share(colored_px, left), "right": _share(colored_px, right)}
        assert min(shares.values()) > 0.01, f"{cursor}: expected colours cover {shares}"
        others = {c for k in range(2 * FRAMES) for c in palette(k)} - {left, right}
        wrong = {c: _share(colored_px, c) for c in others}
        assert max(wrong.values()) < 0.001, f"{cursor}: other frames' colours drawn: {wrong}"
        # The colormap reference: turbo passes near a mid-tone in a handful of pixels at most.
        assert max(_share(plain, left), _share(plain, right)) < 0.001, f"{cursor}: the colormap cloud has the video's colours"
        # Registered by position: the image's left half draws left of its right half from this eye.
        assert np.nonzero(_mask(colored_px, left))[1].mean() < np.nonzero(_mask(colored_px, right))[1].mean()
    assert not problems, problems


def _outside_one_pixel(mask: np.ndarray, other: np.ndarray) -> float:
    """Share of `mask`'s pixels farther than one pixel (8-neighbourhood) from any pixel of `other`."""
    grown = other.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            grown |= np.roll(np.roll(other, dy, axis=0), dx, axis=1)
    return float((mask & ~grown).sum() / max(1, mask.sum()))


def _mask(rgb: UInt8[np.ndarray, "h w 3"], target: tuple[int, int, int]) -> np.ndarray:
    """Pixels within 16 units of `target`. AV1 at CRF 4, ffmpeg's BT.601 RGB-to-YUV against the decoder's matrix, and the
    sRGB round trip move a colour by up to ~10 units; a missing sRGB decode moves these mid-tones by ~50 (140 -> ~194),
    and the palettes differ by more than 40."""
    return (np.abs(rgb.astype(np.int16) - np.array(target)) <= 16).all(-1)


def _share(rgb: UInt8[np.ndarray, "h w 3"], target: tuple[int, int, int]) -> float:
    return float(_mask(rgb, target).mean())


MASK_ENCODINGS = ("stock", "png", "av1", "hevc")
LABELS = ("low", "medium", "high")
COLORS = ((255, 0, 0), (255, 255, 0), (0, 255, 0))


def masks() -> UInt8[np.ndarray, "n h w"]:
    """Moving stripes put each class at a different position after the seek."""
    frame, y, x = np.mgrid[:FRAMES, :HEIGHT, :WIDTH]
    return ((x + y // 4 + 2 * frame) // 20 % 3).astype(np.uint8)


def log_mask(recording: rr.RecordingStream, entity: str, encoding: str) -> None:
    labels = masks()
    times_ns: Int64[np.ndarray, "n"] = np.arange(FRAMES, dtype=np.int64) * FRAME_NS
    recording.log(entity, rr.AnnotationContext([rr.AnnotationInfo(id=i, label=name, color=COLORS[i]) for i, name in enumerate(LABELS)]), static=True)
    if encoding in ("stock", "png"):
        for t, mask in zip(times_ns, labels, strict=True):
            recording.set_time(TIMELINE, duration=np.timedelta64(t, "ns"))
            if encoding == "stock":
                recording.log(entity, rr.SegmentationImage(mask))
            else:
                seg.log_encoded_segmentation_image(entity, seg.encode_segmentation_png(mask), recording=recording)
    elif encoding == "av1":
        samples = seg.encode_segmentation_av1(labels, gop=GOP, preset="realtime")
        seg.log_segmentation_video(entity, samples, times_ns, codec=rr.VideoCodec.AV1, recording=recording)
    elif encoding == "hevc":
        samples = seg.encode_segmentation_hevc(labels, gop=GOP)
        seg.log_segmentation_video(entity, samples, times_ns, codec=rr.VideoCodec.H265, recording=recording)
    else:
        raise ValueError(encoding)


def write_mask(path: Path, encoding: str) -> rrb.View:
    view = rrb.Spatial2DView(origin="/mask", name="mask")
    with rr.RecordingStream("segmentation-pixels", recording_id=encoding) as recording:
        recording.save(path)
        recording.send_blueprint(rrb.Blueprint(view, collapse_panels=True))
        log_mask(recording, "/mask", encoding)
    return view


def test_segmentation_pixels(canonical_viewer: Path, tmp_path: Path) -> None:
    """Catch palette expansion, luma range conversion and stale masks after a GOP seek."""
    reference: dict[int, UInt8[np.ndarray, "h w 3"]] = {}
    for encoding in MASK_ENCODINGS:
        path: Path = tmp_path / f"{encoding}.rrd"
        view = write_mask(path, encoding)
        with spawn_viewer(canonical_viewer, tmp_path / encoding) as viewer:
            viewer.open(str(path))
            for frame in SHOWN_FRAMES:
                viewer.set_time(TIMELINE, duration=np.timedelta64(frame * FRAME_NS, "ns"), play_state="paused")
                shot: Path = tmp_path / f"{encoding}-{frame}.png"
                deadline: float = time.monotonic() + 60.0
                pixels = capture(viewer, view, shot)
                if encoding == "stock":
                    # White text from the gRPC startup toast can cover the mask. None of the three classes has blue.
                    while pixels[:TOAST_ROWS, :, 2].max() > 80 and (remaining := deadline - time.monotonic()) > 0:
                        pixels = capture(viewer, view, shot, timeout_s=remaining)
                    assert all(_share(pixels, color) > 0.05 for color in COLORS)
                    reference[frame] = pixels
                    continue
                while not np.array_equal(pixels, reference[frame]) and (remaining := deadline - time.monotonic()) > 0:
                    pixels = capture(viewer, view, shot, timeout_s=remaining)
                np.testing.assert_array_equal(pixels, reference[frame], err_msg=f"{encoding} frame {frame}")
    first, second = SHOWN_FRAMES
    assert not np.array_equal(reference[first], reference[second])
