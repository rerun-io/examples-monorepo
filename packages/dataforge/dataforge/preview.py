"""The ``preview`` layer: a short looping copy of a segment's table card, so catalog cards load fast (exoego:v2 §16).

Everything lives under ``/preview`` on the timeline ``preview_time`` (same values as the dataset's video clock, only the
window; ``video_time``, or the clock a video pointer names, ``simplecv.catalog_video_reader.dataset_clock``):
  /preview/<path>              every entity the card's views select, the window's rows only, at its own path under
                               /preview (static rows stay static); transform frames named ``tf#/<path>`` are renamed
                               ``tf#/preview/<path>`` the same way, so the copies keep their hierarchy among themselves;
                               a static mesh over MESH_TRIANGLES (an environment mesh) is copied decimated
  /preview/camera              static identity pose whose parent is the copied source camera's frame
  /preview/camera/pinhole      the source camera's pinhole, scaled to the preview video
    .../pinhole/video          the source camera's video, re-encoded to AV1 on NVENC, fitted inside PREVIEW_SIZE
    .../pinhole/<child>        the source pinhole's other children the card's pane draws (Points2D scaled)

The card is the dataset's own table card with every path moved under /preview and its 2D pane moved to the preview
camera (``preview_card``), so the dataset supplies nothing but its card. The window is the whole segment up to
WINDOW_S, else its middle WINDOW_S, on the segment's range of that clock in the segment table. The segment is
registered first: its video samples, from the keyframe before the window to its end, come from one windowed catalog
query (``window_video``) at the entity the camera's video pointer names, if it has one (``video_source``), so the read
does not grow with the segment's length; the card's other entities come whole
from the catalog's segment store. The file holds no
RecordingInfo: a second one would collide with the base's when the catalog stacks layers.
"""

import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.blueprint as rrb
from datafusion import Expr, col, lit
from jaxtyping import Float32, Float64, Int64, UInt8, UInt32
from numpy import ndarray
from rerun.catalog import DatasetEntry
from rerun.chunk import Chunk, LazyChunkStream, LazyStore, OptimizationProfile
from simplecv.catalog_layers import atomic_write
from simplecv.catalog_video import CatalogVideo, catalog_codec, catalog_keyframes, packet_views
from simplecv.catalog_video_codec import CatalogCodecName

from dataforge import paths, schema
from dataforge.video_encoding import encode_raw_to_ivf, nvenc_codec_args, resolve_ffmpeg
from dataforge.writing import APPLICATION_ID, blueprint_views, view_rules

PREVIEW_LAYER: str = "preview"
"""Layer name; ``dataforge-register`` publishes the preview card once any segment holds it."""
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
LEAD_NS: int = 5_000_000_000
"""How far before the window the video read reaches for the keyframe that starts its GOP (sources use GOPs of 1-2 s)."""
PREVIEW_SIZE: tuple[int, int] = (480, 270)
"""Box the preview video is fitted inside, keeping the source's aspect. It is not padded to the box: the pinhole spans the
video, so padding would widen the camera's frustum in the card's 3D view (a portrait camera's 48 degrees drew as 94) and fill
its image plane with black."""
GOP: int = 30
"""Frames between keyframes: a looping card seeks to its start often."""
CQ: int = 42
"""NVENC constant quality; a card shows the video at about this size, so lossy is fine (about 0.5 MB per 15 s window)."""

MESH_TRIANGLES: int = 40_000
"""Most triangles of a static mesh the card draws (an environment mesh); a larger one is copied decimated (``decimated_chunk``).

Sized for about 1 MB of mesh per card, the preview's video being about 0.5 MB. Measured on the 11 ARKitScenes validation
captures (2026-12-07; full meshes 0.65-3.8 M triangles, 9-49 MB): 40k gives 37-40k triangles in 0.55-0.63 MB of layer file
and takes 0.1-0.8 s; 20k gives 0.28 MB and 60k 0.83-0.88 MB."""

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
    """Window start on the dataset's video clock, inclusive."""
    hi_ns: int
    """Window end on the dataset's video clock, exclusive."""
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
    if last_ns - first_ns <= seconds * 1e9:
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


def segment_camera(chunks: Sequence[Chunk]) -> PreviewCamera:
    """``choose_camera`` on what the segment's chunks hold: its videos and the static rig and camera metadata."""
    videos: set[tuple[int, int]] = set()
    rigs: dict[int, dict[str, str]] = {}
    cameras: dict[tuple[int, int], str] = {}
    for chunk in chunks:
        path: str = str(chunk.entity_path)
        if (cam := CAM_NODE.fullmatch(path.removesuffix("/pinhole/video"))) and path.endswith("/pinhole/video"):
            videos.add((int(cam[1]), int(cam[2])))
        node: re.Match[str] | None = CAM_NODE.fullmatch(path) or RIG_NODE.fullmatch(path)
        if not (chunk.is_static and node):
            continue
        batch: pa.RecordBatch = chunk.to_record_batch()
        for name in batch.schema.names:
            key: str = name.split(":")[-1]
            text: str | None = _text(batch.column(name).to_pylist()[0]) if key in ("kind", "reference") else None
            if text is None:
                continue
            if node.re is CAM_NODE and key == "kind":
                cameras[(int(node[1]), int(node[2]))] = text
            elif node.re is RIG_NODE:
                rigs.setdefault(int(node[1]), {})[key] = text
    return choose_camera(rigs, cameras, videos)


def _text(value: object) -> str | None:
    """A static string cell, unwrapped from the lists a component column wraps it in."""
    while isinstance(value, list):
        if not value:
            return None
        value = value[0]
    return value if isinstance(value, str) else None


CARD_PANE: re.Pattern[str] = re.compile(r"^/world/rig_(\d+)/cam_(\d+)/pinhole$")


def pane_camera(card: rrb.Blueprint) -> PreviewCamera | None:
    """The camera the card's 2D pane shows: what the preview plays (an exo-only dataset has no ego reference camera, and a take
    without glasses has no ego video)."""
    for view in blueprint_views(card):
        match: re.Match[str] | None = CARD_PANE.match(str(view.origin)) if isinstance(view, rrb.Spatial2DView) else None
        if match is not None:
            return PreviewCamera(rig=int(match.group(1)), cam=int(match.group(2)))
    return None


def _move_rule(rule: str, pane_pinhole: str | None) -> str:
    """A content rule with its path moved under /preview, or onto the preview pinhole for the pane's own pinhole."""
    sign, path = (rule[:2], rule[2:]) if rule[:2] in ("+ ", "- ") else ("", rule)
    if pane_pinhole is not None and (path == pane_pinhole or path.startswith(pane_pinhole + "/")):
        return sign + PINHOLE + path.removeprefix(pane_pinhole)
    return sign + preview_path(path)


def _moved_eye(eye: rrb.EyeControls3D) -> rrb.EyeControls3D:
    """``eye`` tracking the /preview copy of its entity; every other field as it was."""
    def value(batch: object) -> object:
        return None if batch is None else batch.as_arrow_array().to_pylist()[0]  # type: ignore[attr-defined]

    tracked: object = value(eye.tracking_entity)
    return rrb.EyeControls3D(
        kind=value(eye.kind),  # type: ignore[arg-type]
        position=value(eye.position),  # type: ignore[arg-type]
        look_target=value(eye.look_target),  # type: ignore[arg-type]
        eye_up=value(eye.eye_up),  # type: ignore[arg-type]
        speed=value(eye.speed),  # type: ignore[arg-type]
        spin_speed=value(eye.spin_speed),  # type: ignore[arg-type]
        tracking_entity=None if tracked is None else preview_path(str(tracked)),
    )


def preview_card(card: rrb.Blueprint) -> rrb.Blueprint:
    """The dataset's table card with every path under /preview; a 2D pane plays the preview video instead of its own.

    It edits ``card`` in place (callers pass a freshly built card): ``copy.deepcopy`` turns an eye's arrow fields nullable,
    and the 0.44 viewer then rejects the whole card. A chase eye tracks the /preview copy of its trail; the trail windows
    already hold on ``preview_time`` too (``blueprints.cursor_window``). Overrides move like content rules: those of the
    pane's camera land on the preview pinhole, whose frustum the 3D view draws with the preview video on it.
    """
    camera: PreviewCamera | None = pane_camera(card)
    pane_pinhole: str | None = None if camera is None else camera.pinhole
    for view in blueprint_views(card):
        eye: object = view.properties.get("EyeControls3D")
        if isinstance(eye, rrb.EyeControls3D) and eye.tracking_entity is not None:
            view.properties["EyeControls3D"] = _moved_eye(eye)
        pane: str | None = str(view.origin) if isinstance(view, rrb.Spatial2DView) else None
        view.contents = [_move_rule(rule, pane) for rule in view_rules(view) if not (pane and rule.lstrip("+- ") == f"{pane}/video")]
        if pane:
            view.contents.append(f"+ {VIDEO}")
        view.origin = PINHOLE if pane else preview_path(str(view.origin))
        view.visualizer_overrides = {_move_rule(str(path), pane_pinhole): value for path, value in view.visualizer_overrides.items()}
    return card


def without_preview(layout: rrb.Blueprint) -> rrb.Blueprint:
    """``layout`` with every view, of every kind, dropping the preview layer: preview content is for the table card only.

    The layer copies the card's scene under ``PREFIX`` without the rig pose, so a segment view that selected it would draw a
    second, static rig at the origin (dataforge-msd-odyssey, 2026-12-02). Edits ``layout`` in place, like ``preview_card``.
    """
    for view in blueprint_views(layout):
        view.contents = [*view_rules(view), f"- {PREFIX}/**"]
    return layout


def card_view_rules(card: rrb.Blueprint, camera: PreviewCamera) -> list[list[str]]:
    """Each card view's content rules; the 2D pane's are moved to the preview camera's pinhole, whose children it draws."""
    rules: list[list[str]] = []
    for card_view in blueprint_views(card):
        view: list[str] = view_rules(card_view)
        if isinstance(card_view, rrb.Spatial2DView):
            pane: str = str(card_view.origin)
            view = [rule.replace(pane, camera.pinhole) for rule in view]
        rules.append(view)
    return rules


def entity_placeholders(entities: Iterable[str]) -> list[Chunk]:
    """One empty static chunk per entity: ``card_entities`` applies the card's rules to these with Rerun's own filter,
    without reading any payload."""
    return [Chunk.from_columns(entity, indexes=[], columns=rr.AnyValues.columns(placeholder=[0])) for entity in sorted(entities)]


def card_entities(chunks: Sequence[Chunk], card: rrb.Blueprint, camera: PreviewCamera) -> set[str]:
    """Every entity of the segment a view of the card selects, the source camera's ancestors, no video and no /preview."""
    selected: set[str] = set()
    for rules in card_view_rules(card, camera):
        selected |= {str(chunk.entity_path) for chunk in LazyChunkStream.from_iter(chunks).filter(content=rules).to_chunks()}
    ancestors: set[str] = {"/".join(camera.pinhole.split("/")[:depth]) or "/" for depth in range(2, camera.pinhole.count("/") + 2)}
    copied: set[str] = {path for path in selected | ancestors if not path.endswith("/pinhole/video") and not path.startswith("/__properties")}
    return {path for path in copied if path != PREFIX and not path.startswith(PREFIX + "/")}  # an older preview layer's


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


@dataclass(frozen=True, slots=True)
class ImageMap:
    """Source image pixels -> preview image pixels: ``scale * uv``, the source fitted inside PREVIEW_SIZE."""

    scale: float
    size: tuple[int, int]
    """Width and height of the preview image, rounded to even (the encoder's 4:2:0)."""

    @classmethod
    def fit(cls, width: float, height: float) -> "ImageMap":
        scale: float = min(PREVIEW_SIZE[0] / width, PREVIEW_SIZE[1] / height)
        return cls(scale, (2 * round(width * scale / 2), 2 * round(height * scale / 2)))


def scale_points_2d(batch: pa.RecordBatch, image: ImageMap) -> pa.RecordBatch:
    """Map Points2D positions (and radii given in pixels, i.e. positive) from the source image to the preview image."""
    scale: float = image.scale
    columns: list[pa.Array] = []
    for name, column in zip(batch.schema.names, batch.columns, strict=True):
        if name == "Points2D:positions":
            xy: pa.Array = column.flatten()
            values: Float64[ndarray, "m 2"] = xy.flatten().to_numpy(zero_copy_only=False).astype(np.float64).reshape(-1, 2)
            scaled_xy: Float32[ndarray, "m"] = (values * scale).reshape(-1).astype(np.float32)
            column = pa.ListArray.from_arrays(
                column.offsets, pa.FixedSizeListArray.from_arrays(pa.array(scaled_xy), type=xy.type), type=column.type, mask=column.is_null()
            )
        elif name == "Points2D:radii":
            radii: Float64[ndarray, "m"] = column.flatten().to_numpy(zero_copy_only=False).astype(np.float64)
            scaled_radii: Float32[ndarray, "m"] = np.where(radii > 0, radii * scale, radii).astype(np.float32)
            column = pa.ListArray.from_arrays(column.offsets, pa.array(scaled_radii), type=column.type, mask=column.is_null())
        columns.append(column)
    return pa.RecordBatch.from_arrays(columns, schema=batch.schema)


def scale_pinhole(batch: pa.RecordBatch, image: ImageMap) -> pa.RecordBatch:
    """Pinhole intrinsics (fx, fy, skew, cx, cy) and resolution for the preview image of the same camera."""
    scale: float = image.scale
    columns: list[pa.Array] = []
    for name, column in zip(batch.schema.names, batch.columns, strict=True):
        if name in ("Pinhole:image_from_camera", "Pinhole:resolution"):
            inner: pa.Array = column.flatten()
            values: Float32[ndarray, "n k"] = inner.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(len(inner), -1)
            if name == "Pinhole:resolution":
                values = np.tile(np.asarray(image.size, np.float32), (len(values), 1))
            else:  # Mat3x3, column-major: rows 0 and 1 of every column scale
                if not np.allclose(values[:, [2, 5, 8]], [0.0, 0.0, 1.0]):
                    raise ValueError(f"unexpected intrinsics layout {values[0]}")
                values[:, [0, 1, 3, 4, 6, 7]] *= scale
            scaled: pa.Array = pa.FixedSizeListArray.from_arrays(pa.array(values.reshape(-1), pa.float32()), type=inner.type)
            column = pa.ListArray.from_arrays(column.offsets, scaled, type=column.type, mask=column.is_null())
        columns.append(column)
    return pa.RecordBatch.from_arrays(columns, schema=batch.schema)


@dataclass(frozen=True, slots=True)
class Mesh:
    """A triangle mesh with optional RGBA vertex colours."""

    positions: Float32[ndarray, "v 3"]
    """Vertex positions."""
    triangles: UInt32[ndarray, "t 3"]
    """Vertex indices of each triangle."""
    colors: UInt8[ndarray, "v 4"] | None
    """RGBA per vertex, or None."""


def cluster_vertices(mesh: Mesh, cell_m: float) -> Mesh:
    """Vertex clustering on a grid of ``cell_m`` cubes: the vertices of a cell merge into one at their mean position and colour;
    triangles that collapse or repeat (corner order ignored) are dropped, and so are vertices no triangle uses."""
    cells: Int64[ndarray, "v 3"] = np.floor((mesh.positions - mesh.positions.min(axis=0)) / cell_m).astype(np.int64)
    span: Int64[ndarray, "3"] = cells.max(axis=0) + 1
    cell_ids: Int64[ndarray, "v"] = (cells[:, 0] * span[1] + cells[:, 1]) * span[2] + cells[:, 2]
    cell_of_vertex: Int64[ndarray, "v"] = np.unique(cell_ids, return_inverse=True)[1]
    corners: Int64[ndarray, "t 3"] = cell_of_vertex[mesh.triangles]
    corners = corners[(corners[:, 0] != corners[:, 1]) & (corners[:, 1] != corners[:, 2]) & (corners[:, 0] != corners[:, 2])]
    num_cells: int = int(cell_of_vertex.max()) + 1
    ordered: Int64[ndarray, "t 3"] = np.sort(corners, axis=1)
    corners = corners[np.sort(np.unique((ordered[:, 0] * num_cells + ordered[:, 1]) * num_cells + ordered[:, 2], return_index=True)[1])]
    used: Int64[ndarray, "u"] = np.unique(corners)
    new_index: Int64[ndarray, "c"] = np.full(num_cells, -1, dtype=np.int64)
    new_index[used] = np.arange(len(used))
    counts: Float64[ndarray, "c"] = np.bincount(cell_of_vertex, minlength=num_cells).astype(np.float64)

    def cell_mean(values: Float64[ndarray, "v k"]) -> Float64[ndarray, "u k"]:
        sums: Float64[ndarray, "k c"] = np.stack([np.bincount(cell_of_vertex, weights=column, minlength=num_cells) for column in values.T])
        return (sums / counts).T[used]

    colors: UInt8[ndarray, "u 4"] | None = None
    if mesh.colors is not None:
        colors = np.round(cell_mean(mesh.colors.astype(np.float64))).astype(np.uint8)
    return Mesh(cell_mean(mesh.positions.astype(np.float64)).astype(np.float32), new_index[corners].astype(np.uint32), colors)


def decimate_mesh(mesh: Mesh, max_triangles: int = MESH_TRIANGLES) -> Mesh:
    """``mesh`` itself when it has at most ``max_triangles``, else its vertex clustering (``cluster_vertices``) at the finest
    cell that lands within them.

    The first cell gives a flat surface of the mesh's area about ``max_triangles`` (two triangles per cell); each retry grows
    the cell by the square root of the overshoot, since triangles scale with area over cell size squared.
    """
    if len(mesh.triangles) <= max_triangles:
        return mesh
    corners: Float64[ndarray, "t 3 3"] = mesh.positions.astype(np.float64)[mesh.triangles]
    area_m2: float = 0.5 * float(np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum())
    cell_m: float = float(np.sqrt(2.0 * area_m2 / max_triangles))
    while len((decimated := cluster_vertices(mesh, cell_m)).triangles) > max_triangles:
        cell_m *= 1.02 * float(np.sqrt(len(decimated.triangles) / max_triangles))
    return decimated


def decimated_chunk(chunk: Chunk) -> Chunk:
    """A static one-row Mesh3D chunk over MESH_TRIANGLES as its ``decimate_mesh`` copy, else ``chunk`` itself.

    The copy keeps every component that is not per vertex (face rendering, albedo); per-vertex ones other than positions
    and colours (normals, texture coordinates) are dropped, since clustering does not remap them.
    """
    batch: pa.RecordBatch = chunk.to_record_batch()
    names: list[str] = batch.schema.names
    if not (chunk.is_static and batch.num_rows == 1 and {"Mesh3D:vertex_positions", "Mesh3D:triangle_indices"} <= set(names)):
        return chunk
    triangles: UInt32[ndarray, "t 3"] = batch.column("Mesh3D:triangle_indices").flatten().flatten().to_numpy().astype(np.uint32).reshape(-1, 3)
    if len(triangles) <= MESH_TRIANGLES:
        return chunk
    packed: UInt32[ndarray, "v"] | None = (
        batch.column("Mesh3D:vertex_colors").flatten().to_numpy(zero_copy_only=False).astype(np.uint32) if "Mesh3D:vertex_colors" in names else None
    )
    full: Mesh = Mesh(
        batch.column("Mesh3D:vertex_positions").flatten().flatten().to_numpy().astype(np.float32).reshape(-1, 3),
        triangles,
        None if packed is None else ((packed[:, None] >> np.array([24, 16, 8, 0], np.uint32)) & 0xFF).astype(np.uint8),  # Rgba32 is 0xRRGGBBAA
    )
    small: Mesh = decimate_mesh(full)
    values: dict[str, pa.Array] = {
        "Mesh3D:vertex_positions": pa.array(small.positions.reshape(-1)),
        "Mesh3D:triangle_indices": pa.array(small.triangles.reshape(-1)),
    }
    if small.colors is not None:
        values["Mesh3D:vertex_colors"] = pa.array((small.colors.astype(np.uint32) << np.array([24, 16, 8, 0], np.uint32)).sum(axis=1, dtype=np.uint32))
    fields: list[pa.Field] = []
    columns: list[pa.Array] = []
    for field, column in zip(batch.schema, batch.columns, strict=True):
        if (field.metadata or {}).get(b"rerun:kind") != b"data" or (field.name.startswith("Mesh3D:vertex_") and field.name not in values):
            continue
        if field.name in values:
            inner: pa.DataType = column.type.value_type
            flat: pa.Array = values[field.name]
            item: pa.Array = pa.FixedSizeListArray.from_arrays(flat, type=inner) if pa.types.is_fixed_size_list(inner) else flat.cast(inner)
            column = pa.ListArray.from_arrays(pa.array([0, len(item)], pa.int32()), item, type=column.type)
        fields.append(field)
        columns.append(column)
    meta: dict[bytes, bytes] = {k: v for k, v in (batch.schema.metadata or {}).items() if k != b"rerun:id"}
    (copy,) = Chunk.from_record_batch(pa.RecordBatch.from_arrays(columns, schema=pa.schema(fields, meta)), index=None, entity_path=str(chunk.entity_path))
    return copy


def copy_window(
    chunk: Chunk,
    path: str,
    lo: int,
    hi: int,
    *,
    seed: int | None = None,
    points: ImageMap | None = None,
    pinhole: ImageMap | None = None,
    clock: str = schema.TIMELINE,
) -> list[Chunk]:
    """Re-path one chunk; temporal rows are cut to [lo, hi) and moved from ``clock`` to ``preview_time``.

    ``seed`` is the time of the latest rows before ``lo`` (``window_seeds``); they are kept, at ``lo``, so state logged
    before the window (a pose set once) holds in the preview as it does in the source.
    """
    batch: pa.RecordBatch = chunk.to_record_batch()
    if not chunk.is_static:
        if clock not in chunk.timeline_names:
            return []
        stamps: Int64[ndarray, "r"] = batch.column(clock).cast(pa.int64()).to_numpy()
        batch = batch.filter(pa.array(((stamps >= lo) | (stamps == seed)) & (stamps < hi)))
        if batch.num_rows == 0:
            return []
    batch = _rename_frames(batch)
    if points is not None:
        batch = scale_points_2d(batch, points)
    if pinhole is not None:
        batch = scale_pinhole(batch, pinhole)
    data: list[int] = [i for i, field in enumerate(batch.schema) if (field.metadata or {}).get(b"rerun:kind") == b"data"]
    meta: dict[bytes, bytes] = {k: v for k, v in (batch.schema.metadata or {}).items() if k not in (b"rerun:id", b"rerun:entity_path")}
    meta[b"rerun:entity_path"] = path.encode()
    if chunk.is_static:
        out: pa.RecordBatch = pa.RecordBatch.from_arrays(
            [batch.column(i) for i in data], schema=pa.schema([batch.schema.field(i) for i in data], meta)
        )
        return Chunk.from_record_batch(out, index=None, entity_path=path)
    time_field: pa.Field = pa.field(
        schema.PREVIEW_TIMELINE, pa.duration("ns"), metadata={"rerun:kind": "index", "rerun:index_name": schema.PREVIEW_TIMELINE}
    )
    times: pa.Array = pa.array(np.maximum(batch.column(clock).cast(pa.int64()).to_numpy(), lo)).cast(pa.duration("ns"))
    out = pa.RecordBatch.from_arrays(
        [times, *(batch.column(i) for i in data)], schema=pa.schema([time_field, *(batch.schema.field(i) for i in data)], meta)
    )
    return Chunk.from_record_batch(out, index=schema.PREVIEW_TIMELINE, entity_path=path)


def seed_key(chunk: Chunk) -> tuple[str, tuple[str, ...]]:
    """A chunk's entity and its data components: rows of one key replace each other under latest-at."""
    fields: list[pa.Field] = list(chunk.to_record_batch().schema)
    return str(chunk.entity_path), tuple(sorted(f.name for f in fields if (f.metadata or {}).get(b"rerun:kind") == b"data"))


def window_seeds(chunks: list[Chunk], lo: int, clock: str = schema.TIMELINE) -> dict[tuple[str, tuple[str, ...]], int]:
    """``seed_key`` -> time of its latest rows before ``lo`` on ``clock``: the latest-at state the window starts from."""
    seeds: dict[tuple[str, tuple[str, ...]], int] = {}
    for chunk in chunks:
        if chunk.is_static or clock not in chunk.timeline_names:
            continue
        stamps: Int64[ndarray, "r"] = chunk.to_record_batch().column(clock).cast(pa.int64()).to_numpy()
        before: Int64[ndarray, "b"] = stamps[stamps < lo]
        if len(before):
            key: tuple[str, tuple[str, ...]] = seed_key(chunk)
            seeds[key] = max(seeds.get(key, int(before.max())), int(before.max()))
    return seeds


def window_video(
    entry: DatasetEntry, segment: str, entity: str, codec: CatalogCodecName, lo: int, hi: int, *, lead_ns: int = LEAD_NS, clock: str = schema.TIMELINE
) -> CatalogVideo:
    """The video's samples from the last keyframe at or before ``lo`` up to ``hi`` (exclusive) on ``clock``, read from the catalog.

    The query filters the bare ``clock`` index with literals of its own type, which the server pushes down to the
    chunks: it reads only the chunks that overlap ``[lo - lead_ns, hi)``, so a 4 h session costs what a 1 min one does.
    A lead without a keyframe is read again with no lower bound.

    Raises:
        ValueError: If the window holds no sample or the sample times repeat.
    """
    from simplecv.catalog_video_reader import time_window

    sample: str = f"{entity}:VideoStream:sample"
    keyframe: str = f"{entity}:VideoStream:is_keyframe"
    reader = entry.filter_segments(segment).filter_contents([entity]).reader(index=clock)
    end: Expr = col(clock) <= lit(pa.scalar(hi - 1, type=pa.duration("ns")))
    for in_range in (time_window(clock, pa.duration("ns"), lo - lead_ns, hi - 1), end):
        table: pa.Table = reader.filter(in_range).select(clock, sample, keyframe).to_arrow_table()
        table = table.filter(table[sample].is_valid()).sort_by(clock)
        t_ns: Int64[ndarray, "n"] = table[clock].cast(pa.int64()).to_numpy()
        flags: list[bool] = catalog_keyframes(table[keyframe])
        before_lo: Int64[ndarray, "k"] = np.flatnonzero(np.asarray(flags) & (t_ns <= lo))
        if len(before_lo):
            break
    if not np.any(t_ns >= lo):
        raise ValueError(f"{segment} {entity}: no samples in the window")
    if np.any(np.diff(t_ns) <= 0):
        raise ValueError(f"{segment} {entity}: expected strictly increasing sample times")
    first: int = int(before_lo[-1]) if len(before_lo) else 0  # no keyframe at all: reencode names that
    views: list[UInt8[ndarray, " n_bytes"]] = packet_views(table[sample].slice(first))
    return CatalogVideo(t_ns[first:], views, flags[first:], codec)


def reencode(source_video: CatalogVideo, entity: str, lo: int, hi: int, image: ImageMap) -> tuple[Int64[ndarray, "k"], list[bytes]]:
    """The [lo, hi) window as AV1 of ``image.size``, one frame per sample; decoding starts at the keyframe before it.

    The frames are decoded on NVDEC by ``simplecv.packet_decode`` (an error without it), area-resampled (``image``) on the
    decode device, and piped to ffmpeg as raw RGB, which converts them to BT.709 limited-range YUV
    (tagged so) and encodes them on NVENC through ``video_encoding.encode_raw_to_ivf``. The stream is probed before ffmpeg
    starts.

    Raises:
        ValueError: If the window holds no sample or no keyframe precedes it.
        RuntimeError: If ffmpeg fails or returns another number of frames.
    """
    import torch
    from simplecv.catalog_video_reader import select_decode_device
    from simplecv.nvdec_color import StreamFormat, rgb_from_frame
    from simplecv.ops.gpu_image import area_downscale_uint8
    from simplecv.packet_decode import PacketWindow, open_stream, probe_run
    from torchcodec.decoders import VideoPacketDecoder

    t_ns: Int64[ndarray, "n"] = source_video.t_ns
    first: int = int(np.searchsorted(t_ns, lo))
    last: int = int(np.searchsorted(t_ns, hi))
    if first == last:
        raise ValueError(f"{entity}: no samples in the window")
    keyframes: Int64[ndarray, "j"] = np.flatnonzero(source_video.keyframes[: first + 1])
    if not len(keyframes):
        raise ValueError(f"{entity}: no keyframe at or before sample {first}")
    key: int = int(keyframes[-1])
    samples: list[UInt8[ndarray, "b"]] = source_video.samples[key:last]
    stream: StreamFormat = probe_run(source_video.codec, [s for s, k in zip(samples, source_video.keyframes[key:last], strict=True) if k]).stream
    device: torch.device = torch.device(select_decode_device("cuda"))  # never the CPU: it decodes ~10x slower
    width, height = image.size
    command: list[str] = [
        str(resolve_ffmpeg()), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", "30", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-fps_mode", "passthrough",
        *nvenc_codec_args(gop=GOP, cq=CQ), "-tune", "ll", "-f", "ivf",
    ]  # fmt: skip

    def decoder() -> VideoPacketDecoder:
        return open_stream(source_video.codec, device, stream)

    def frames() -> Iterator[bytes]:
        """A fresh decode of the window per encode attempt, resampled on the decode device; a fresh decoder at each new SPS."""
        with PacketWindow(decoder(), samples, codec=source_video.codec, reopen=decoder) as window:
            for _, raw in window.frames(list(range(first - key, len(samples)))):
                fitted: UInt8[torch.Tensor, "1 3 fh fw"] = area_downscale_uint8(rgb_from_frame(raw, stream)[None], (height, width))
                yield fitted[0].permute(1, 2, 0).contiguous().cpu().numpy().tobytes()

    kept: Int64[ndarray, "k"] = t_ns[first:last]
    encoded: list[bytes] = encode_raw_to_ivf(command, frames, count=len(kept), label=entity, scratch=paths.work_root())
    return kept, encoded


def build_preview(
    entry: DatasetEntry,
    segment: str,
    span_ns: tuple[int, int],
    target: Path,
    card: rrb.Blueprint,
    camera: PreviewCamera | None = None,
    *,
    clock: str = schema.TIMELINE,
) -> PreviewResult:
    """Write the preview layer of one segment to the new file ``target``; it appears complete or not at all.

    Args:
        entry: The catalog dataset that holds the segment, every layer registered; everything is read from it.
        segment: The segment; it is also the recording id of the layer file.
        span_ns: The segment's first and last ``clock`` (its segment-table range); the window is its middle.
        target: New layer file; an existing one is refused.
        card: The dataset's table card (not yet moved under /preview); it decides what is copied.
        camera: The camera whose video the card plays; None chooses by ``segment_camera``.
        clock: The dataset's video clock (``dataset_clock`` of ``video_time``): the window, the samples and the card's rows are on it.

    Raises:
        FileExistsError: If ``target`` exists.
        ValueError: If the camera's video is on another clock than ``clock``.
    """
    from simplecv.catalog_video_reader import VideoSource, video_source

    if target.exists() or target.is_symlink():
        raise FileExistsError(f"refusing to write {target}: it exists")
    # The segment store fetches only the chunks a filter keeps, through the server's chunk index (no file is scanned).
    # Assets stay out: the preview copies the segment's own layers (an old preview layer's /preview paths are never selected).
    store: LazyStore = entry.segment_store(segment, include_assets=False)
    # Without a camera, every static (rig metadata, pinholes, each video's codec) chooses one; with one, its video's codec is enough.
    statics: list[Chunk] = store.stream().filter(content=None if camera is None else [f"+ {camera.video}"], is_static=True).to_chunks()
    camera = camera or segment_camera(statics)
    source: VideoSource = video_source(entry.filter_segments(segment), camera.video)
    if source.clock(schema.TIMELINE) != clock:
        raise ValueError(f"{segment} {camera.video}: its video ({source.entity}) is on {source.clock(schema.TIMELINE)}, not {clock}")
    if not any(str(chunk.entity_path) == source.entity for chunk in statics):  # a pointed video: its codec is a static of the stream it names
        statics += store.stream().filter(content=[f"+ {source.entity}"], is_static=True).to_chunks()
    # The card's entities come from the store's schema (no payload is read), so only they and the camera's video are read:
    # a segment also holds layers no card draws (HO-Cap's depth video, masks and hand meshes: 3.2 GB per segment, the card 4 MB).
    # The stream has no time filter, so these entities come whole; only the video, by far the largest, is read for the window.
    entities: list[str] = [str(path) for path in store.schema().entity_paths()]
    selected: set[str] = card_entities(entity_placeholders(entities), card, camera)  # never the video: window_video reads it
    card_chunks: list[Chunk] = store.stream().filter(content=[f"+ {path}" for path in sorted(selected)]).to_chunks()
    lo, hi = window(*span_ns)
    codecs: list[pa.Array] = [
        batch.column("VideoStream:codec")
        for batch in (chunk.to_record_batch() for chunk in statics if str(chunk.entity_path) == source.entity)
        if "VideoStream:codec" in batch.schema.names
    ]
    video: CatalogVideo = window_video(entry, segment, source.entity, catalog_codec(pa.chunked_array(codecs), source.entity), lo, hi, clock=clock)
    chunks: list[Chunk] = []
    pinhole_rows: list[Chunk] = []
    seeds: dict[tuple[str, tuple[str, ...]], int] = window_seeds(card_chunks, lo, clock)
    for chunk in card_chunks:
        path: str = str(chunk.entity_path)
        if path == camera.pinhole:
            pinhole_rows.append(chunk)
        elif path.startswith(camera.pinhole + "/"):  # the pinhole's 2D children land on the preview pinhole, mapped below
            pinhole_rows.append(chunk)
            continue
        chunks += copy_window(decimated_chunk(chunk), preview_path(path), lo, hi, seed=seeds.get(seed_key(chunk)), clock=clock)
    resolution: list[float] | None = next(
        (
            chunk.to_record_batch().column("Pinhole:resolution").flatten().flatten().to_numpy(zero_copy_only=False)[:2].tolist()
            for chunk in pinhole_rows
            if str(chunk.entity_path) == camera.pinhole and "Pinhole:resolution" in chunk.to_record_batch().schema.names
        ),
        None,
    )
    if resolution is None:  # a camera with no pinhole (an uncalibrated Assembly101 exo session): the frame size is the video's
        from simplecv.packet_decode import probe_run

        stream = probe_run(video.codec, [sample for sample, key in zip(video.samples, video.keyframes, strict=True) if key][:1]).stream
        resolution = [float(stream.width), float(stream.height)]
    image: ImageMap = ImageMap.fit(resolution[0], resolution[1])
    for chunk in pinhole_rows:
        path = str(chunk.entity_path)
        destination: str = PINHOLE + path.removeprefix(camera.pinhole)
        mapped: dict[str, ImageMap] = {"pinhole": image} if path == camera.pinhole else {"points": image}
        chunks += copy_window(chunk, destination, lo, hi, seed=seeds.get(seed_key(chunk)), clock=clock, **mapped)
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
                window_start_ns=[lo],
                window_end_ns=[hi],
                source_camera=[camera.video],
                width=[image.size[0]],
                height=[image.size[1]],
                encoder=["av1_nvenc"],
            ),
        )
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    times, frames = reencode(video, camera.video, lo, hi, image)
    chunks.append(Chunk.from_columns(VIDEO, indexes=[], columns=rr.VideoStream.columns(codec=[rr.components.VideoCodec.AV1])))
    chunks.append(
        Chunk.from_columns(
            VIDEO,
            indexes=[rr.TimeColumn(schema.PREVIEW_TIMELINE, duration=times.astype("timedelta64[ns]"))],
            columns=rr.VideoStream.columns(sample=[np.frombuffer(frame, np.uint8) for frame in frames]),
        )
    )
    with atomic_write(target, exclusive=True) as staged:
        LazyChunkStream.from_iter(chunks).collect(optimize=OptimizationProfile.OBJECT_STORE).write_rrd(
            staged, application_id=APPLICATION_ID, recording_id=segment
        )
    image_bytes: int = sum(c.to_record_batch().nbytes for c in chunks if str(c.entity_path).startswith(PINHOLE + "/") and str(c.entity_path) != VIDEO)
    scene: int = sum(c.to_record_batch().nbytes for c in chunks if not str(c.entity_path).startswith(PINHOLE))
    return PreviewResult(segment, target, camera, lo, hi, image.size, len(frames), sum(map(len, frames)), image_bytes, scene, target.stat().st_size)
