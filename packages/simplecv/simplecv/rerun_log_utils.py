import logging
import os
import shutil
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.chunk as rrc
from jaxtyping import Float32, Float64, Int, Int64
from numpy import ndarray
from pyarrow import RecordBatch

from simplecv.camera_parameters import Fisheye62Parameters, PinholeParameters
from simplecv.rerun_custom_types import (
    PinholeWithDistortion,
)
from simplecv.rerun_custom_types import (
    confidence_scores_to_rgb as confidence_scores_to_rgb,
)
from simplecv.video_encoder import H264_QUALITY, encode_h264

logger: logging.Logger = logging.getLogger(__name__)

def compute_vertex_normals(
    verts: Float32[ndarray, "n_verts 3"],
    faces: Int[ndarray, "n_faces 3"],
    eps: float = 1e-12,
) -> Float32[ndarray, "n_verts 3"]:
    """Compute per-vertex normals for a single mesh.

    Args:
        verts: Float32 array of vertex positions with shape ``(n_verts, 3)``.
        faces: Int array of triangle indices with shape ``(n_faces, 3)``.
        eps: Small epsilon to avoid division by zero when normalizing.

    Returns:
        Float32 array of unit vertex normals with shape ``(n_verts, 3)``; zeros for degenerate vertices.
    """

    # Expand faces to vertex triplets and fetch their positions.
    faces_i: Int[ndarray, "n_faces 3"] = faces.astype(np.int64)
    v0: Float32[ndarray, "n_faces 3"] = verts[faces_i[:, 0]]
    v1: Float32[ndarray, "n_faces 3"] = verts[faces_i[:, 1]]
    v2: Float32[ndarray, "n_faces 3"] = verts[faces_i[:, 2]]

    # Face normal = cross(edge1, edge2).
    e1: Float32[ndarray, "n_faces 3"] = v1 - v0
    e2: Float32[ndarray, "n_faces 3"] = v2 - v0
    face_normals: Float32[ndarray, "n_faces 3"] = np.cross(e1, e2)

    # Accumulate each face normal into its three vertices with a vectorized scatter-add.
    vertex_normals: Float32[ndarray, "n_verts 3"] = np.zeros_like(verts, dtype=np.float32)
    flat_indices: Int[ndarray, "n_faces3"] = faces_i.reshape(-1)
    face_normals_repeated: Float32[ndarray, "n_faces3 3"] = np.repeat(face_normals, 3, axis=0)
    np.add.at(vertex_normals, flat_indices, face_normals_repeated)

    norms: Float32[ndarray, "n_verts 1"] = np.linalg.norm(vertex_normals, axis=-1, keepdims=True)
    denom: Float32[ndarray, "n_verts 1"] = np.maximum(norms, eps).astype(np.float32)
    vn_unit: Float32[ndarray, "n_verts 3"] = (vertex_normals / denom).astype(np.float32)
    mask: ndarray = norms > eps
    vn_unit = np.where(mask, vn_unit, np.float32(0.0))
    return vn_unit


def get_safe_application_id() -> str:
    """Get application ID safely, with fallback if __main__.__file__ doesn't exist"""
    try:
        main = sys.modules.get("__main__")
        if main:
            file_attr = getattr(main, "__file__", None)
            if isinstance(file_attr, str):
                return Path(file_attr).stem
    except Exception:
        pass
    return "rerun-application"  # Default fallback


FILE_FLUSH_TICK_S: float = 30.0
"""Batcher tick of a recording that only goes to a file (`file_batcher_config`), seconds."""


def file_batcher_config() -> rr.ChunkBatcherConfig:
    """The chunk batcher of a recording that only goes to a file.

    A file is read back whole, so batch for the reader, not for latency: the default 200 ms tick cuts a per-frame log
    into chunks of a few rows, and the viewer walks every chunk of a file opened by path on every frame (117k chunks
    cost ~55 ms/frame on an M5). The byte and row limits keep their defaults, and a `RERUN_FLUSH_TICK_SECS` in the
    environment keeps its value.
    """
    return rr.ChunkBatcherConfig(flush_tick=None if "RERUN_FLUSH_TICK_SECS" in os.environ else FILE_FLUSH_TICK_S)


@dataclass
class RerunTyroConfig:
    application_id: str = field(default_factory=get_safe_application_id)
    """Name of the application"""
    recording_id: str | None = None
    """Recording ID; pin one (any stable string) so separate processes/restarts
    land in the same recording instead of forking new ones (tyro cannot parse a
    UUID union member, which made this field non-configurable from the CLI)."""
    connect: bool = False
    """Whether to connect to an existing rerun instance or not"""
    save: Path | None = None
    """Path to save the rerun data, this will make it so no data is visualized but saved"""
    serve: bool = False
    """Serve the rerun data"""
    headless: bool = False
    """Run rerun in headless mode"""
    live: bool = False
    """When combined with ``save``, stream to a spawned viewer AND write the .rrd
    file simultaneously (via ``set_sinks``), instead of ``save`` being file-only.
    Ignored when ``headless`` (no viewer), or when ``serve``/``connect`` is set."""
    port: int = 9876
    """Port of the viewer's gRPC proxy (used by ``spawn``, ``live`` + ``save``, and ``connect``)."""
    server_memory_limit: str = "4GB"
    """Memory budget for the spawned viewer's gRPC proxy buffer. The SDK default
    (~1 GiB) silently drops the oldest messages on long multi-camera recordings
    (e.g. a 46-min EPFL session), so the viewer shows truncated history. Accepts a
    size (``"4GB"``) or a percentage of RAM (``"25%"``)."""
    executable_name: str = field(default_factory=lambda: "rerun-canonical" if shutil.which("rerun-canonical") else "rerun")
    """Executable name passed to ``rerun.spawn`` when launching the viewer: ``rerun-canonical`` (the stock viewer with
    every monorepo extension, packages/canonical-viewer) when it is on PATH, else ``rerun``."""
    executable_path: str | None = None
    """Optional absolute or relative path to the Rerun executable."""

    def __post_init__(self):
        rr.init(
            application_id=self.application_id,
            recording_id=self.recording_id,
            default_enabled=True,
            strict=True,
        )
        file_only = self.save is not None and not self.serve and not self.connect and (not self.live or self.headless)
        if file_only:
            # rr.init takes no batcher config, so reopen its recording id (the pinned one, else the
            # multiprocessing-shared default) with the file's (`file_batcher_config`).
            self.rec_stream: rr.RecordingStream = rr.RecordingStream(
                self.application_id,
                recording_id=self.recording_id or rr.get_recording_id(),
                make_default=True,
                default_enabled=True,
                batcher_config=file_batcher_config(),
            )
        else:
            self.rec_stream = rr.get_global_data_recording()  # type: ignore[assignment]

        if self.serve:
            rr.serve_grpc(server_memory_limit=self.server_memory_limit)
            rr.serve_web_viewer(open_browser=not self.headless)
        elif self.connect:
            # Send logging data to a separate, already-running `rerun` process
            # (honors ``port`` so multiple viewers can coexist on one machine).
            rr.connect_grpc(f"rerun+http://127.0.0.1:{self.port}/proxy")
        elif self.save is not None and self.live and not self.headless:
            # Stream to a spawned viewer AND save to a .rrd at the same time by
            # fanning out through explicit sinks. ``spawn``/``save`` each install a
            # single sink that would replace the other, so we spawn the viewer
            # process without auto-connecting and wire both sinks ourselves.
            # This runs while tyro parses the tool's CLI, before the tool makes any output directory.
            self.save.parent.mkdir(parents=True, exist_ok=True)
            rr.spawn(
                port=self.port,
                connect=False,
                server_memory_limit=self.server_memory_limit,
                executable_name=self.executable_name,
                executable_path=self.executable_path,
            )
            rr.set_sinks(
                rr.GrpcSink(f"rerun+http://127.0.0.1:{self.port}/proxy"),
                rr.FileSink(str(self.save)),
            )
        elif self.save is not None:
            self.save.parent.mkdir(parents=True, exist_ok=True)  # as above: before the tool makes any output directory
            # This config's stream by name: inside another active recording, a bare rr.save would attach the file to that one.
            rr.save(self.save, recording=self.rec_stream)
        elif not self.headless:
            rr.spawn(
                port=self.port,
                server_memory_limit=self.server_memory_limit,
                executable_name=self.executable_name,
                executable_path=self.executable_path,
            )

    def viewer_sinks(self) -> list[rr.GrpcSink]:
        """Sinks that stream another recording to this config's viewer (spawned or connected): for a tool that logs
        through several streams of its own, one per output file. Empty when headless or when ``save`` goes to a file
        only, by ``__post_init__``'s precedence.

        Raises:
            ValueError: With ``serve`` (its server belongs to this config's recording).
        """
        if self.serve:
            raise ValueError("RerunTyroConfig.viewer_sinks does not support serve")
        to_viewer: bool = self.connect or (not self.headless and (self.save is None or self.live))
        return [rr.GrpcSink(f"rerun+http://127.0.0.1:{self.port}/proxy")] if to_viewer else []


def log_pinhole(
    camera: PinholeParameters | Fisheye62Parameters,
    cam_log_path: Path,
    image_plane_distance: int | float = 0.5,
    static: bool = False,
    *,
    recording: rr.RecordingStream | None = None,
    include_distortion: bool = True,
) -> None:
    """
    Logs the pinhole camera parameters and transformation data.

    Parameters:
    camera (PinholeParameters): The pinhole camera parameters including intrinsics and extrinsics.
    cam_log_path (Path): The path where the camera log will be saved.
    image_plane_distance (float, optional): The distance of the image plane from the camera. Defaults to 0.5.
    static (bool, optional): If True, the log data will be marked as static. Defaults to False.

    Returns:
    None
    """
    # camera intrinsics
    rr.log(
        f"{cam_log_path}/pinhole",
        PinholeWithDistortion.from_camera(
            camera,
            image_plane_distance=image_plane_distance,
            include_distortion=include_distortion,
        ),
        static=static,
        recording=recording,
    )
    # camera extrinsics
    rr.log(
        f"{cam_log_path}",
        rr.Transform3D(
            translation=camera.extrinsics.cam_t_world,
            mat3x3=camera.extrinsics.cam_R_world,
            relation=rr.TransformRelation.ChildFromParent,
        ),
        static=static,
        recording=recording,
    )


def log_video(
    video_source: Path,
    video_log_path: Path,
    timeline: str = "video_time",
    *,
    recording: rr.RecordingStream | None = None,
    output_codec: rr.VideoCodec | None = None,
    frame_index: str | None = None,
) -> Int[ndarray, "num_frames"]:
    """
    Logs a video and its frame timestamps.

    Args:
        video_source: Path to an MP4 file.
        video_log_path: The entity path where the video log will be saved.
        timeline: Timeline name for frame timestamps.
        recording: Optional specific recording stream to log to.
        output_codec: Output codec override; ``None`` keeps the source codec.
        frame_index: Also put every temporal chunk on this sequence timeline: sample k (in presentation order) at k.

    Returns:
        Frame timestamps in nanoseconds, sorted ascending.

    Raises:
        RuntimeError: When Rerun cannot ingest or transcode the MP4.
    """
    # get_data_recording also sees a context-local stream (``with rec:``, gradio-rerun's
    # per-request recordings); the global one is unset there.
    target_recording: rr.RecordingStream | None = rr.get_data_recording(recording)
    if target_recording is None:
        raise RuntimeError("No active Rerun recording. Call rr.init() or pass recording= before logging video.")
    # The VideoStream chunks carry the sample times on ``timeline``; they are the frame
    # timestamps, so no separate frame-index probe (which finds no frames in QuickTime-brand .MOV files).
    times: list[Int[ndarray, "rows"]] = []

    def send(try_gpu: bool) -> None:
        reader: rr.experimental.Mp4Reader = rr.experimental.Mp4Reader(
            video_source,
            mode="stream",
            entity_path=str(video_log_path),
            timeline_name=timeline,
            transcode=rr.experimental.Mp4TranscodeOptions(output_codec=output_codec, try_gpu=try_gpu),
        )

        def _chunks_recording_times() -> Iterator[rrc.Chunk]:
            for chunk in reader.stream():
                if chunk.is_static:
                    yield chunk
                    continue
                batch: RecordBatch = chunk.to_record_batch()
                chunk_ns: Int64[ndarray, "rows"] = batch.column(timeline).to_numpy().astype("timedelta64[ns]").astype(np.int64)
                is_sample: bool = "VideoStream:sample" in batch.schema.names
                first: int = sum(len(t) for t in times)
                if is_sample:
                    times.append(chunk_ns)
                if frame_index is None:
                    yield chunk
                    continue
                # Samples arrive in presentation order (stream mode has no B-frames), so sample k sits at index k; the
                # keyframe flags come after every sample and take the index of the sample at their time.
                indices: Int64[ndarray, "rows"] = (
                    np.arange(first, first + len(chunk_ns), dtype=np.int64) if is_sample else np.searchsorted(np.concatenate(times), chunk_ns).astype(np.int64)
                )
                yield _with_sequence_index(batch, chunk.entity_path, frame_index, indices)

        target_recording.send_chunks(_chunks_recording_times())

    # A source Rerun must re-encode (B-frames, a codec override) goes to NVENC; when that fails before any sample was
    # sent (no libnvidia-encode, as on ZeroGPU), libx264 encodes it instead.
    try:
        try:
            send(try_gpu=True)
        except RuntimeError as gpu_error:
            if times:
                raise
            logger.warning("NVENC cannot encode %s, the CPU encodes it (slower): %s", video_source, gpu_error)
            send(try_gpu=False)
    except RuntimeError as exc:
        raise RuntimeError(f"Mp4Reader failed for {video_source}: {exc}") from exc

    frame_timestamps_ns: Int[ndarray, "num_frames"] = np.sort(np.concatenate(times)) if times else np.empty(0, dtype=np.int64)
    return frame_timestamps_ns


def log_video_frames(
    frames: Any,
    video_log_path: Path,
    fps: float,
    timeline: str = "video_time",
    *,
    recording: rr.RecordingStream | None = None,
    frame_index: str | None = None,
    quality: int = H264_QUALITY,
) -> Int[ndarray, "num_frames"]:
    """Log RGB uint8 ``[frames, 3, h, w]`` frames (GPU or host) as a ``VideoStream``, frame k at k / ``fps``: encoded by
    :func:`encode_h264` (NVENC for GPU frames) into a temporary MP4, then :func:`log_video` (no re-encode).

    Returns:
        Frame timestamps in nanoseconds.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        video: Path = encode_h264(frames, fps, Path(scratch) / "frames.mp4", quality=quality)
        return log_video(video, video_log_path, timeline, recording=recording, frame_index=frame_index)


def jpeg_images(images: Any, quality: int = 85) -> list[rr.EncodedImage]:
    """RGB uint8 ``[3, h, w]`` images (a batch tensor or a list) as JPEG ``EncodedImage`` s, encoded where they are
    (nvJPEG for GPU images, through torchvision): only the encoded bytes come back to the host."""
    from torchvision.io import encode_jpeg

    return [rr.EncodedImage(contents=data.cpu().numpy().tobytes(), media_type="image/jpeg") for data in encode_jpeg(list(images), quality=quality)]


def _with_sequence_index(batch: RecordBatch, entity_path: str, name: str, values: Int64[ndarray, "rows"]) -> rrc.Chunk:
    """A temporal chunk (as its record batch) with one more sequence timeline ``name``, its data columns untouched."""
    index_meta: dict[bytes, bytes] = {b"rerun:kind": b"index", b"rerun:is_sorted": b"true", b"rerun:index_name": name.encode()}
    metadata: dict[bytes, bytes] = dict(batch.schema.metadata or {})
    metadata.pop(b"rerun:id", None)  # a new chunk, so a new id
    schema: pa.Schema = pa.schema([*batch.schema, pa.field(name, pa.int64(), metadata=index_meta)], metadata=metadata)
    (chunk,) = rrc.Chunk.from_record_batch(pa.RecordBatch.from_arrays([*batch.columns, pa.array(values, type=pa.int64())], schema=schema), entity_path=entity_path)
    return chunk


def mp4_frame_timestamps_ns(video_path: Path) -> Int64[ndarray, "num_frames"]:
    """Frame timestamps of an MP4 file, sorted ascending: the times :func:`log_video` puts on its timeline.

    They are the presentation times in ``Mp4Reader.info()``'s sample table, which reads the container and decodes
    nothing; stream mode would re-encode a B-frame source through FFmpeg only to read its times.

    Raises:
        RuntimeError: When Rerun cannot parse the MP4 or finds no frames in it.
    """
    pts: Int64[ndarray, "num_frames"] = (
        rr.experimental.Mp4Reader(video_path).info().samples.column("pts").to_numpy().astype("timedelta64[ns]").astype(np.int64)
    )
    if pts.size == 0:
        raise RuntimeError(f"Mp4Reader found no frames in {video_path}")
    return np.sort(pts)


def mesh_bounding_geometry(vertices: Float64[ndarray, "n 3"]) -> tuple[Float64[ndarray, "3"], float]:
    """Return the AABB center and the radius of the vertex bounding sphere around it."""
    center: Float64[ndarray, "3"] = (vertices.min(axis=0) + vertices.max(axis=0)) / 2.0
    radius: float = float(np.linalg.norm(vertices - center, axis=1).max())
    return center, radius


FLOOR_RGBA: tuple[int, int, int, int] = (70, 80, 90, 110)
"""Floor quad colour: a dark slate the bodies and objects stand out on, semi-transparent so frusta below it still show."""
FLOOR_MARGIN_M: float = 2.0
"""Floor beyond the farthest camera."""


def floor_quad(
    plane: tuple[float, float, float, float], camera_centres: Float64[ndarray, "n 3"], *, margin_m: float = FLOOR_MARGIN_M
) -> Float32[ndarray, "4 3"]:
    """Corners of a square floor on ``A x + B y + C z + D = 0``, counter-clockwise about the plane normal that points
    toward the cameras (``(A, B, C)`` or its negation, whichever has the cameras on its side).

    TODO(simplecv): merge its twin into this: ``mamma.viz.stream_logger.StreamLogger.setup``'s inline ground quad (z = 0,
    same square, pinned by ``test_floor_on_z0_is_mammas_square``), once mamma's gate can run beside the change.

    Centred under the rig, not at the world origin (a calibration's origin usually sits at one camera): the centroid of
    ``camera_centres`` projected onto the plane. The half size is the largest in-plane offset of a camera from that
    centre, plus ``margin_m``. The square's first axis is the world x axis projected onto the plane (world y when the
    plane is near-normal to x), so on ``z = 0`` the corners run (-x, -y), (+x, -y), (+x, +y), (-x, +y).
    """
    normal: Float64[ndarray, "3"] = np.asarray(plane[:3], dtype=np.float64)
    scale: float = float(np.linalg.norm(normal))
    normal = normal / scale
    offset: float = plane[3] / scale
    centroid: Float64[ndarray, "3"] = camera_centres.mean(axis=0)
    if normal @ centroid + offset < 0.0:  # a plane fit's sign is arbitrary: face the rig, so every floor winds the same way
        normal, offset = -normal, -offset
    centre: Float64[ndarray, "3"] = centroid - (normal @ centroid + offset) * normal
    reference: Float64[ndarray, "3"] = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u: Float64[ndarray, "3"] = reference - (reference @ normal) * normal
    u /= np.linalg.norm(u)
    v: Float64[ndarray, "3"] = np.cross(normal, u)
    in_plane: Float64[ndarray, "n 2"] = (camera_centres - centre) @ np.stack([u, v]).T
    half: float = float(np.abs(in_plane).max()) + margin_m
    corners: Float64[ndarray, "4 2"] = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    return (centre + corners @ np.stack([u, v])).astype(np.float32)


def floor_mesh(plane: tuple[float, float, float, float], camera_centres: Float64[ndarray, "n 3"], *, margin_m: float = FLOOR_MARGIN_M) -> rr.Mesh3D:
    """The ``floor_quad`` as one two-triangle ``Mesh3D`` in ``FLOOR_RGBA``; log it static."""
    return rr.Mesh3D(
        vertex_positions=floor_quad(plane, camera_centres, margin_m=margin_m),
        triangle_indices=[[0, 1, 2], [0, 2, 3]],
        vertex_colors=[FLOOR_RGBA] * 4,
    )


def orbit_eye_position(
    look_target_xyz: Float64[ndarray, "3"],
    bounding_radius_m: float,
    distance_factor: float,
    direction_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Float64[ndarray, "3"]:
    """Place a 3D-view eye along ``direction_xyz`` at ``distance_factor x bounding_radius_m`` from the target.

    Pairs with ``rrb.archetypes.EyeControls3D``: use the returned position together
    with ``look_target=look_target_xyz`` so the whole bounding sphere stays in frame
    (a ``distance_factor`` around 2.2 tightly fits a default-FOV view).
    """
    direction: Float64[ndarray, "3"] = np.asarray(direction_xyz, dtype=np.float64)
    unit: Float64[ndarray, "3"] = direction / np.linalg.norm(direction)
    return look_target_xyz + distance_factor * bounding_radius_m * unit


def log_open3d_mesh(entity_path: str, mesh: Any, *, static: bool = False, recording: rr.RecordingStream | None = None) -> None:
    """Log an Open3D ``TriangleMesh`` (e.g. from :class:`simplecv.ops.tsdf_depth_fuser.Open3DFuser`) as a ``Mesh3D``.

    Vertex normals are computed if missing. Front-face rendering culls the outward side of TSDF walls (their normals
    point into the free space), so a fused room reads from outside — the same treatment as the ARKit / PromptDA meshes.

    Args:
        entity_path: Where to log the mesh.
        mesh: ``open3d.geometry.TriangleMesh``.
        static: Log as static data (one final mesh) or at the current time (an incrementally growing mesh).
        recording: Target recording; the global one when None.
    """
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    rr.log(
        entity_path,
        rr.Mesh3D(
            vertex_positions=np.asarray(mesh.vertices),
            triangle_indices=np.asarray(mesh.triangles),
            vertex_normals=np.asarray(mesh.vertex_normals),
            vertex_colors=np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None,
            face_rendering=rr.components.MeshFaceRendering.Front,
        ),
        static=static,
        recording=recording,
    )
