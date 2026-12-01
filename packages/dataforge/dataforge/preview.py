"""The ``preview`` layer: a short looping copy of a segment's table card, so catalog cards load fast (exoego:v2 §16).

Everything lives under ``/preview`` on the timeline ``preview_time`` (same values as ``video_time``, only the window):
  /preview/<path>              every entity the card's views select, the window's rows only, at its own path under
                               /preview (static rows stay static); transform frames named ``tf#/<path>`` are renamed
                               ``tf#/preview/<path>`` the same way, so the copies keep their hierarchy among themselves
  /preview/camera              static identity pose whose parent is the copied source camera's frame
  /preview/camera/pinhole      the source camera's pinhole, scaled to the preview video
    .../pinhole/video          the source camera's video, re-encoded to PREVIEW_WIDTH wide AV1 on NVENC
    .../pinhole/<child>        the source pinhole's other children the card's pane draws (Points2D scaled)

The card is the dataset's own table card with every path moved under /preview and its 2D pane moved to the preview
camera (``preview_card``), so the dataset supplies nothing but its card. The window is the whole segment up to
WINDOW_S, else its middle WINDOW_S; video samples are fetched from the keyframe before it. The file holds no
RecordingInfo: a second one would collide with the base's when the catalog stacks layers.
"""

import copy
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.blueprint as rrb
from datafusion import col, lit
from jaxtyping import Float32, Float64, Int64
from numpy import ndarray
from rerun.catalog import DatasetEntry
from rerun.chunk import Chunk, LazyChunkStream, LazyStore, OptimizationProfile
from simplecv.catalog_layers import atomic_write
from simplecv.catalog_video import CatalogVideo, packet_views
from simplecv.catalog_video_codec import wrap_mp4
from simplecv.catalog_video_reader import StreamIndex, read_video_index

from dataforge import schema
from dataforge.video_encoding import nvenc_av1_options, resolve_ffmpeg, run_nvenc
from dataforge.writing import APPLICATION_ID, blueprint_views

PREVIEW_LAYER: str = "preview"
"""Layer name; ``dataforge-register`` publishes the preview card once any segment holds it."""
PREVIEW_TIMELINE: str = "preview_time"
"""Timeline of the layer: same values as ``video_time``, only inside the window."""
PREFIX: str = "/preview"
"""Root of every entity of the layer."""
CAMERA: str = f"{PREFIX}/camera"
"""Static pose of the preview camera, parented on the copied source camera's frame."""
PINHOLE: str = f"{CAMERA}/pinhole"
"""The source pinhole, scaled to the preview video; the card's 2D pane is rooted here."""
VIDEO: str = f"{PINHOLE}/video"
"""The re-encoded video."""
WINDOW_S: float = 15.0
"""Longest window; a longer segment keeps its middle WINDOW_S."""
PREVIEW_WIDTH: int = 480
"""Width of the preview video; the height keeps the source aspect (270 for 16:9)."""
GOP: int = 30
"""Frames between keyframes: a looping card seeks to its start often."""
CQ: int = 42
"""NVENC constant quality; a card shows the video at about this size, so lossy is fine (about 0.5 MB per 15 s window)."""

MUX_FPS: int = 30
"""Nominal rate of the source mp4 handed to ffmpeg; frames are selected by position, so the value does not matter."""
FRAME_COMPONENTS: tuple[str, ...] = ("Transform3D:parent_frame", "Transform3D:child_frame", "CoordinateFrame:frame")
"""String components that name transform frames, renamed with their entities."""


@dataclass(frozen=True, slots=True)
class PreviewCamera:
    """The camera whose video the card plays."""

    rig: int
    """Rig index."""
    cam: int
    """Camera index on the rig."""

    @property
    def pinhole(self) -> str:
        return schema.pinhole_path(self.rig, self.cam)

    @property
    def video(self) -> str:
        return schema.video_path(self.rig, self.cam)


@dataclass(frozen=True, slots=True)
class PreviewResult:
    """What one build wrote."""

    segment: str
    """The segment, also the recording id of the file."""
    target: Path
    """The finished layer file."""
    camera: PreviewCamera
    """The camera the video came from."""
    lo_ns: int
    """Window start on ``video_time``, inclusive."""
    hi_ns: int
    """Window end on ``video_time``, exclusive."""
    size: tuple[int, int]
    """Width and height of the preview video."""
    frames: int
    """Frames of the preview video."""
    video_bytes: int
    """Bytes of the re-encoded video samples."""
    image_bytes: int
    """Bytes of the 2D children copied onto the preview pinhole (uncompressed Arrow)."""
    scene_bytes: int
    """Bytes of every other copy: the card's 3D content (uncompressed Arrow)."""
    file_bytes: int
    """Size of the finished file."""


def has_preview(entry: DatasetEntry) -> bool:
    """Whether any segment of ``entry`` holds the preview layer."""
    layers: list[list[str] | None] = entry.segment_table().select("rerun_layer_names").to_arrow_table()["rerun_layer_names"].to_pylist()
    return any(PREVIEW_LAYER in (names or []) for names in layers)


def preview_path(path: str) -> str:
    """``path`` moved under /preview."""
    return PREFIX + ("" if path == "/" else "/" + path.lstrip("/"))


def window(first_ns: int, last_ns: int, seconds: float = WINDOW_S) -> tuple[int, int]:
    """[lo, hi) on the source timeline: the whole span up to ``seconds``, else its middle ``seconds``."""
    if last_ns - first_ns < seconds * 1e9:
        return first_ns, last_ns + 1
    middle: int = (first_ns + last_ns) // 2
    half: int = int(seconds * 1e9 / 2)
    return middle - half, middle + half


def choose_camera(rigs: dict[int, dict[str, str]], cameras: dict[tuple[int, int], str], videos: set[tuple[int, int]]) -> PreviewCamera:
    """The ego rig if there is one, else rig 0; its reference camera, unless that is grayscale and the rig has an RGB one.

    Args:
        rigs: Rig index -> its static rig metadata (``kind``, ``reference``), as far as written.
        cameras: (rig, cam) -> the camera's ``kind`` (``rgb`` / ``grayscale``), as far as written.
        videos: (rig, cam) of every camera with a video.

    Raises:
        ValueError: If the chosen rig has no camera with a video.
    """
    rig: int = next((index for index, meta in sorted(rigs.items()) if meta.get("kind") == "ego"), 0)
    with_video: list[int] = sorted(cam for r, cam in videos if r == rig)
    if not with_video:
        raise ValueError(f"rig {rig} has no camera with a video")
    reference: str = rigs.get(rig, {}).get("reference", "")
    cam: int = int(reference.removeprefix("cam_")) if re.fullmatch(r"cam_\d+", reference) and int(reference[4:]) in with_video else with_video[0]
    if cameras.get((rig, cam)) == "grayscale":
        cam = next((other for other in with_video if cameras.get((rig, other)) == "rgb"), cam)
    return PreviewCamera(rig, cam)


RIG_NODE: re.Pattern[str] = re.compile(r"/world/rig_(\d+)")
CAM_NODE: re.Pattern[str] = re.compile(r"/world/rig_(\d+)/cam_(\d+)")


def segment_camera(entry: DatasetEntry, segment: str) -> PreviewCamera:
    """``choose_camera`` on what the segment holds: one schema read and one static row."""
    view = entry.filter_segments(segment)
    columns: list[tuple[str, str]] = [(str(c.entity_path), str(c.component)) for c in view.schema().component_columns()]
    videos: set[tuple[int, int]] = set()
    nodes: set[str] = set()
    for entity, component in columns:
        cam: re.Match[str] | None = CAM_NODE.fullmatch(entity.removesuffix("/pinhole/video"))
        if component == "VideoStream:sample" and entity.endswith("/pinhole/video") and cam:
            videos.add((int(cam[1]), int(cam[2])))
        if component.split(":")[-1] in ("kind", "reference") and (RIG_NODE.fullmatch(entity) or CAM_NODE.fullmatch(entity)):
            nodes.add(entity)
    # The schema is the dataset's; this segment's static row has only the columns it holds.
    rows: list[dict[str, object]] = view.filter_contents(sorted(nodes)).reader(index=None).to_arrow_table().to_pylist() if nodes else []
    row: dict[str, object] = {name: value for name, value in (rows[0] if rows else {}).items() if name.split(":")[-1] in ("kind", "reference")}
    rigs: dict[int, dict[str, str]] = {}
    cameras: dict[tuple[int, int], str] = {}
    for name, value in row.items():
        entity, _, component = name.partition(":")
        text: str | None = _text(value)
        if text is None:
            continue
        if cam_match := CAM_NODE.fullmatch(entity):
            if component.endswith("kind"):
                cameras[(int(cam_match[1]), int(cam_match[2]))] = text
        elif rig_match := RIG_NODE.fullmatch(entity):
            rigs.setdefault(int(rig_match[1]), {})[component.split(":")[-1]] = text
    return choose_camera(rigs, cameras, videos)


def _text(value: object) -> str | None:
    """A static string cell, unwrapped from the lists a component column wraps it in."""
    while isinstance(value, list):
        if not value:
            return None
        value = value[0]
    return value if isinstance(value, str) else None


def card_rules(view: rrb.View) -> list[str]:
    """A view's content rules with ``$origin`` filled in."""
    raw: object = view.contents
    contents: list[str] = [raw] if isinstance(raw, str) else [str(rule) for rule in raw] if isinstance(raw, list) and raw else ["$origin/**"]
    return [rule.replace("$origin", str(view.origin)) for rule in contents]


def _move_rule(rule: str, pane_pinhole: str | None) -> str:
    """A content rule with its path moved under /preview, or onto the preview pinhole for the pane's own pinhole."""
    sign, path = (rule[:2], rule[2:]) if rule[:2] in ("+ ", "- ") else ("", rule)
    if pane_pinhole is not None and (path == pane_pinhole or path.startswith(pane_pinhole + "/")):
        return sign + PINHOLE + path.removeprefix(pane_pinhole)
    return sign + preview_path(path)


def preview_card(card: rrb.Blueprint) -> rrb.Blueprint:
    """The dataset's table card with every path under /preview; a 2D pane plays the preview video instead of its own."""
    moved: rrb.Blueprint = copy.deepcopy(card)
    for view in blueprint_views(moved):
        pane: str | None = str(view.origin) if isinstance(view, rrb.Spatial2DView) else None
        view.contents = [_move_rule(rule, pane) for rule in card_rules(view) if not (pane and rule.lstrip("+- ") == f"{pane}/video")]
        if pane:
            view.contents.append(f"+ {VIDEO}")
        view.origin = PINHOLE if pane else preview_path(str(view.origin))
        view.visualizer_overrides = {preview_path(str(path)): value for path, value in view.visualizer_overrides.items()}
    return moved


def card_entities(entry: DatasetEntry, segment: str, card: rrb.Blueprint, camera: PreviewCamera) -> list[str]:
    """Every entity of the segment a view of the card selects, the source camera's ancestors, no video."""
    view = entry.filter_segments(segment)
    selected: set[str] = set()
    for card_view in blueprint_views(card):
        rules: list[str] = card_rules(card_view)
        if isinstance(card_view, rrb.Spatial2DView):  # the pane's 2D children come from the preview camera's pinhole
            pane: str = str(card_view.origin)
            rules = [rule.replace(pane, camera.pinhole) for rule in rules]
        selected |= {str(path) for path in view.filter_contents(rules).schema().entity_paths()}
    ancestors: list[str] = ["/".join(camera.pinhole.split("/")[:depth]) or "/" for depth in range(2, camera.pinhole.count("/") + 2)]
    return sorted(
        (selected | set(ancestors))
        - {"/__properties", camera.video}
        - {p for p in selected if p.endswith("/pinhole/video") or p.startswith("/__properties")}
    )


def _rename_frames(batch: pa.RecordBatch) -> pa.RecordBatch:
    """Frame names ``tf#/<path>`` -> ``tf#/preview/<path>``, in every column that names frames."""
    columns: list[pa.Array] = []
    for name, column in zip(batch.schema.names, batch.columns, strict=True):
        if name in FRAME_COMPONENTS or name.endswith(tuple(":" + c.split(":")[1] for c in FRAME_COMPONENTS)):
            values: list[list[str | None] | None] = column.to_pylist()
            renamed = [
                [f"tf#{preview_path(v[3:])}" if isinstance(v, str) and v.startswith("tf#/") else v for v in row] if row is not None else None
                for row in values
            ]
            column = pa.array(renamed, type=column.type)
        columns.append(column)
    return pa.RecordBatch.from_arrays(columns, schema=batch.schema)


def scale_points_2d(batch: pa.RecordBatch, scale: float) -> pa.RecordBatch:
    """Scale Points2D positions (and radii given in pixels, i.e. positive) from source to preview resolution."""
    columns: list[pa.Array] = []
    for name, column in zip(batch.schema.names, batch.columns, strict=True):
        if name == "Points2D:positions":
            xy: pa.Array = column.flatten()
            scaled_xy: Float32[ndarray, "m"] = (xy.flatten().to_numpy(zero_copy_only=False).astype(np.float64) * scale).astype(np.float32)
            column = pa.ListArray.from_arrays(
                column.offsets, pa.FixedSizeListArray.from_arrays(pa.array(scaled_xy), type=xy.type), type=column.type, mask=column.is_null()
            )
        elif name == "Points2D:radii":
            radii: Float64[ndarray, "m"] = column.flatten().to_numpy(zero_copy_only=False).astype(np.float64)
            scaled_radii: Float32[ndarray, "m"] = np.where(radii > 0, radii * scale, radii).astype(np.float32)
            column = pa.ListArray.from_arrays(column.offsets, pa.array(scaled_radii), type=column.type, mask=column.is_null())
        columns.append(column)
    return pa.RecordBatch.from_arrays(columns, schema=batch.schema)


def scale_pinhole(batch: pa.RecordBatch, scale: float) -> pa.RecordBatch:
    """Scale Pinhole intrinsics (fx, fy, skew, cx, cy) and resolution to a smaller image of the same camera."""
    columns: list[pa.Array] = []
    for name, column in zip(batch.schema.names, batch.columns, strict=True):
        if name in ("Pinhole:image_from_camera", "Pinhole:resolution"):
            inner: pa.Array = column.flatten()
            values: Float32[ndarray, "n k"] = inner.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(len(inner), -1)
            if name == "Pinhole:resolution":
                values = values * scale
            else:  # Mat3x3, column-major: rows 0 and 1 of every column scale, the bottom row (0, 0, 1) stays
                if not np.allclose(values[:, [2, 5, 8]], [0.0, 0.0, 1.0]):
                    raise ValueError(f"unexpected intrinsics layout {values[0]}")
                values[:, [0, 1, 3, 4, 6, 7]] *= scale
            scaled: pa.Array = pa.FixedSizeListArray.from_arrays(pa.array(values.reshape(-1), pa.float32()), type=inner.type)
            column = pa.ListArray.from_arrays(column.offsets, scaled, type=column.type, mask=column.is_null())
        columns.append(column)
    return pa.RecordBatch.from_arrays(columns, schema=batch.schema)


def copy_window(chunk: Chunk, path: str, lo: int, hi: int, *, points_scale: float | None = None, pinhole_scale: float | None = None) -> list[Chunk]:
    """Re-path one chunk; temporal rows are cut to [lo, hi) and moved from ``video_time`` to ``preview_time``."""
    batch: pa.RecordBatch = _rename_frames(chunk.to_record_batch())
    if points_scale is not None:
        batch = scale_points_2d(batch, points_scale)
    if pinhole_scale is not None:
        batch = scale_pinhole(batch, pinhole_scale)
    data: list[int] = [i for i, field in enumerate(batch.schema) if (field.metadata or {}).get(b"rerun:kind") == b"data"]
    meta: dict[bytes, bytes] = {k: v for k, v in (batch.schema.metadata or {}).items() if k not in (b"rerun:id", b"rerun:entity_path")}
    meta[b"rerun:entity_path"] = path.encode()
    if chunk.is_static:
        out: pa.RecordBatch = pa.RecordBatch.from_arrays(
            [batch.column(i) for i in data], schema=pa.schema([batch.schema.field(i) for i in data], meta)
        )
        return Chunk.from_record_batch(out, index=None, entity_path=path)
    if schema.TIMELINE not in chunk.timeline_names:
        return []
    stamps: Int64[ndarray, "r"] = batch.column(schema.TIMELINE).cast(pa.int64()).to_numpy()
    batch = batch.filter(pa.array((stamps >= lo) & (stamps < hi)))
    if batch.num_rows == 0:
        return []
    time_field: pa.Field = pa.field(PREVIEW_TIMELINE, pa.duration("ns"), metadata={"rerun:kind": "index", "rerun:index_name": PREVIEW_TIMELINE})
    out = pa.RecordBatch.from_arrays(
        [batch.column(schema.TIMELINE), *(batch.column(i) for i in data)],
        schema=pa.schema([time_field, *(batch.schema.field(i) for i in data)], meta),
    )
    return Chunk.from_record_batch(out, index=PREVIEW_TIMELINE, entity_path=path)


def read_video_samples(entry: DatasetEntry, segment: str, index: StreamIndex, first: int, last: int) -> CatalogVideo:
    """Samples ``first`` to ``last`` (exclusive) of a video, as views into the Arrow column.

    Raises:
        RuntimeError: If the catalog returns other samples than the index promised.
    """
    sample_column: str = f"{index.entity}:VideoStream:sample"
    start: pa.Scalar = pa.scalar(int(index.t_ns[first]), pa.duration("ns"))
    stop: pa.Scalar = pa.scalar(int(index.t_ns[last - 1]), pa.duration("ns"))
    table: pa.Table = (
        entry.filter_segments(segment)
        .filter_contents([index.entity])
        .reader(index=schema.TIMELINE)
        .filter((col(schema.TIMELINE) >= lit(start)) & (col(schema.TIMELINE) <= lit(stop)))
        .select(schema.TIMELINE, sample_column)
        .to_arrow_table()
    )
    table = table.filter(table[sample_column].is_valid())  # rows of other components (keyframe flags) carry no sample
    times: Int64[ndarray, "k"] = index.t_ns[first:last]
    if not np.array_equal(table[schema.TIMELINE].cast(pa.int64()).to_numpy(), times):
        raise RuntimeError(f"{index.entity}: the catalog returned {table.num_rows} samples for {len(times)} indexed ones")
    return CatalogVideo(times, packet_views(table[sample_column]), index.keyframes[first:last].tolist(), index.codec)


def read_ivf(path: Path) -> list[bytes]:
    """The AV1 temporal units of an IVF file."""
    data: bytes = path.read_bytes()
    position: int = int.from_bytes(data[6:8], "little")
    frames: list[bytes] = []
    while position < len(data):
        size: int = int.from_bytes(data[position : position + 4], "little")
        frames.append(data[position + 12 : position + 12 + size])
        position += 12 + size
    return frames


def reencode(
    entry: DatasetEntry, segment: str, index: StreamIndex, lo: int, hi: int, size: tuple[int, int], work_dir: Path
) -> tuple[Int64[ndarray, "k"], list[bytes]]:
    """The [lo, hi) window as ``size`` AV1 from NVENC, one frame per source sample; decoding starts at the keyframe before it.

    Raises:
        ValueError: If the window holds no sample or no keyframe precedes it.
        RuntimeError: If ffmpeg fails or returns another number of frames.
    """
    first: int = int(np.searchsorted(index.t_ns, lo))
    last: int = int(np.searchsorted(index.t_ns, hi))
    if first == last:
        raise ValueError(f"{index.entity}: no samples in the window")
    keyframes: Int64[ndarray, "j"] = np.flatnonzero(index.keyframes[: first + 1])
    if not len(keyframes):
        raise ValueError(f"{index.entity}: no keyframe at or before sample {first}")
    key: int = int(keyframes[-1])
    video: CatalogVideo = read_video_samples(entry, segment, index, key, last)
    source: Path = work_dir / "source.mp4"
    low: Path = work_dir / "preview.ivf"
    source.write_bytes(wrap_mp4(video.samples, video.keyframes, MUX_FPS, video.codec))
    options: dict[str, int] = nvenc_av1_options(gop=GOP, cq=CQ)
    command: list[str] = [
        str(resolve_ffmpeg()), "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
        "-vf", f"select=gte(n\\,{first - key}),scale={size[0]}:{size[1]}:flags=area", "-fps_mode", "passthrough",
        "-c:v", "av1_nvenc", "-tune", "ll", "-rc", "vbr", "-cq", str(options["cq"]), "-bf", "0", "-g", str(options["g"]), "-pix_fmt", "yuv420p", "-f", "ivf", str(low),
    ]  # fmt: skip
    result: subprocess.CompletedProcess[str] = run_nvenc(
        lambda fds: subprocess.run(command, pass_fds=fds, capture_output=True, text=True, check=False)
    )
    if result.returncode != 0:
        raise RuntimeError(f"{index.entity}: ffmpeg exited with {result.returncode}: {result.stderr.strip()[-400:]}")
    frames: list[bytes] = read_ivf(low)
    kept: Int64[ndarray, "k"] = index.t_ns[first:last]
    if len(frames) != len(kept):
        raise RuntimeError(f"{index.entity}: re-encode gave {len(frames)} frames for {len(kept)} source samples")
    return kept, frames


def build_preview(entry: DatasetEntry, segment: str, target: Path, card: rrb.Blueprint, camera: PreviewCamera | None = None) -> PreviewResult:
    """Write the preview layer of one segment to the new file ``target``; it appears complete or not at all.

    Args:
        entry: Dataset that holds the segment; only read.
        segment: The segment; it is also the recording id of the layer file.
        target: New layer file; an existing one is refused.
        card: The dataset's table card (not yet moved under /preview); it decides what is copied.
        camera: The camera whose video the card plays; None chooses by ``segment_camera``.

    Raises:
        FileExistsError: If ``target`` exists.
    """
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"refusing to write {target}: it exists")
    camera = camera or segment_camera(entry, segment)
    (index,) = read_video_index(entry, segment, [camera.video], schema.TIMELINE)
    lo, hi = window(int(index.t_ns[0]), int(index.t_ns[-1]))
    store: LazyStore = entry.segment_store(segment)
    chunks: list[Chunk] = []
    pinhole_rows: list[Chunk] = []
    entities: list[str] = card_entities(entry, segment, card, camera)
    for chunk in store.stream().filter(content=entities).to_chunks():
        path: str = str(chunk.entity_path)
        if path == camera.pinhole:
            pinhole_rows.append(chunk)
        elif path.startswith(camera.pinhole + "/"):  # the pinhole's 2D children land on the preview pinhole, scaled later
            pinhole_rows.append(chunk)
            continue
        chunks += copy_window(chunk, preview_path(path), lo, hi)
    resolution: list[float] = next(
        chunk.to_record_batch().column("Pinhole:resolution").flatten().flatten().to_numpy(zero_copy_only=False)[:2].tolist()
        for chunk in pinhole_rows
        if str(chunk.entity_path) == camera.pinhole and "Pinhole:resolution" in chunk.to_record_batch().schema.names
    )
    scale: float = PREVIEW_WIDTH / resolution[0]
    size: tuple[int, int] = (PREVIEW_WIDTH, 2 * round(resolution[1] * scale / 2))
    for chunk in pinhole_rows:
        path = str(chunk.entity_path)
        destination: str = PINHOLE + path.removeprefix(camera.pinhole)
        chunks += copy_window(
            chunk,
            destination,
            lo,
            hi,
            pinhole_scale=scale if path == camera.pinhole else None,
            points_scale=None if path == camera.pinhole else scale,
        )
    chunks.append(
        Chunk.from_columns(
            CAMERA,
            indexes=[],
            columns=rr.Transform3D.columns(
                translation=[[0.0, 0.0, 0.0]], parent_frame=[f"tf#{preview_path(schema.cam_path(camera.rig, camera.cam))}"]
            ),
        )
    )
    chunks.append(
        Chunk.from_columns(
            "/__properties/preview",
            indexes=[],
            columns=rr.AnyValues.columns(
                window_start_ns=[lo], window_end_ns=[hi], source_camera=[camera.video], width=[size[0]], height=[size[1]], encoder=["av1_nvenc"]
            ),
        )
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{segment}.", dir=target.parent) as work_dir:
        times, frames = reencode(entry, segment, index, lo, hi, size, Path(work_dir))
        chunks.append(Chunk.from_columns(VIDEO, indexes=[], columns=rr.VideoStream.columns(codec=[rr.components.VideoCodec.AV1])))
        chunks.append(
            Chunk.from_columns(
                VIDEO,
                indexes=[rr.TimeColumn(PREVIEW_TIMELINE, duration=times.astype("timedelta64[ns]"))],
                columns=rr.VideoStream.columns(sample=[np.frombuffer(frame, np.uint8) for frame in frames]),
            )
        )
        with atomic_write(target, exclusive=True) as staged:
            LazyChunkStream.from_iter(chunks).collect(optimize=OptimizationProfile.OBJECT_STORE).write_rrd(
                staged, application_id=APPLICATION_ID, recording_id=segment
            )
    image: int = sum(c.to_record_batch().nbytes for c in chunks if str(c.entity_path).startswith(PINHOLE + "/") and str(c.entity_path) != VIDEO)
    scene: int = sum(c.to_record_batch().nbytes for c in chunks if not str(c.entity_path).startswith(PINHOLE))
    return PreviewResult(segment, target, camera, lo, hi, size, len(frames), sum(map(len, frames)), image, scene, target.stat().st_size)
