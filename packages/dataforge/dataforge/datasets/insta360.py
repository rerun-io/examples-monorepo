"""Insta360 dual-fisheye ``.insv`` clips: one base recording per clip, a sensor_metadata layer for a profiled body, and on request a derived panorama layer.

The base is ``insta360_io.InsvReader``'s chunk stream (packages/insta360-io; the reader's module docstring states its
entities, the device profile and the clock) with ``entity_path`` the rig ``/world/rig_00`` and ``timeline_name``
``video_time`` (``capture:start_time_ns`` is its zero), apart from the lens videos and cameras: each lens is stored
re-encoded to AV1 at most 1920 pixels wide (one halving on the X5, an exception to dataforge's ~3 MP cap) and its Mei
camera scaled to that size (``dual_fisheye_video``). ``cam_00`` and ``cam_01`` are lens 0 and lens 1, whichever track
holds them (``stream_id``). This module adds the exoego:v2 tags (rig node, sensor names, camera sources), the IMU noise
model and the capture properties. A clip without a device profile gets no rig reference and no
IMU noise model, so slam-rs refuses it. The IMU noise model is a placeholder, marked as such in its ``source``.

Panorama layer (``--panorama``; off by default). ``panorama`` holds the RGB equirectangular panorama of every
frameset at ``/world/rig_00/pano`` (``insta360_panorama``: ``W x W/2``, by default ``W`` = twice the lens width, 3840x1920
at 1920), encoded AV1 (NVENC, else SVT-AV1), on the frame times. Each pixel reads its own lens; in a seam band
(``pano_band_deg``, default 5 deg either side of the seam plane) the two lenses are blended, on ``pano_device`` ``cuda``
(the default when torch sees a GPU; the dataforge env) across an optical-flow seam (NVIDIA's flow engine) so near
objects do not ghost, and on ``cpu`` with the plain feather. On ``cuda`` the stage stays on the GPU: NVDEC decode,
remap, flow, blend, NVENC from device memory. It is a derived
output: nothing reads it as input, slam-rs tracks the two lens cameras of the base, and the lens brightness is not
matched beyond the feather. The tables come from the base recording's two cameras as written (float32 statics), so a
later ``--panorama`` run adds the layer beside an existing base without writing the base again.

Cube layer (``--cube``; off by default). ``cube`` holds the six-face cubemap of ``dual_fisheye_cube`` for every
``cube_stride``-th frameset: ``N x N`` pinholes at ONE centre (the midpoint of the two lens centres), cube axes = camera
0's, side faces joined at their centre line from the two lens images (no blend). ``/world/rig_00/cam_02 .. cam_07`` =
``cube6_front0``, ``cube6_front1``, ``cube6_left``, ``cube6_right``, ``cube6_up``, ``cube6_down``, each with its name on
the node, a static face-from-IMU ``Transform3D`` (``ChildFromParent``), a plain ``Pinhole`` (RDF) and an RGB AV1
``VideoStream`` on the source frameset's stamp. The tables come from the base recording's two cameras through
``MeiCamera.project`` and the pictures from its lens videos, so the layer can be added beside an existing base. On ``cube_device`` ``cuda`` (the default when torch sees a GPU) the
stage stays on the GPU (the dataforge env): NVDEC decode, one remap per face, NVENC from device memory (SVT-AV1 from
host memory where NVENC does not encode AV1, e.g. Ampere); ``cpu`` decodes with PyAV and remaps with OpenCV behind the
same API, and encodes on NVENC when the host has it, else SVT-AV1.

Cube view layer (``--cube-view``; off by default). ``cube_view`` holds the same six faces at every
``cube_view_stride``-th frameset (default every one), AV1 at the viewing quality (``cube_view_cq`` 36, a keyframe every
``cube_view_gop`` 30), on ``/world/rig_00/cam_02 .. cam_07/pinhole/video_view`` with the same face poses and pinholes: the
pictures a viewer plays and a run's per-frame viewing rig references, while ``video`` keeps the analysis faces.
It is a second pass over the base (9 s for the X5 office clip's 2,498 framesets on an RTX 5090); one pass would need
twelve encoder sessions at once. The viewing faces end at the last analysis face (a run has no pose after it), so up
to ``cube_stride - 1`` framesets at the end of a clip, and everything past ``cube_max_framesets``, have none.

Panorama frame ``E``. Axes = camera 0's (RDF), origin = the midpoint of the two camera centres. Pixel ``(u, v)`` of a
``W``-wide panorama (pixel centres at integers) looks along longitude ``lon = (u + 0.5) 2 pi / W - pi / 2``,
``lon = atan2(x, z)`` in ``E``, and latitude ``lat = (v + 0.5) 2 pi / W - pi / 2``, ``+y`` down: the left half is camera
0's hemisphere (centre column ``W/4`` = camera 0's ``+Z``), the right half camera 1's (column ``3W/4`` = ``-Z``). Both
lenses are read from the rig centre (only camera 1's rotation in camera 0 enters the tables), so outside the seam band
the panorama ignores the lens-centre baseline (33.3 mm on the X4 Air, 31.9 mm on the X5); in the band the flow seam
takes it up.

From the native poses to the panorama. ``E`` is fixed in the rig: ``T_cam0_E = (I, c1 / 2)``, with ``c1`` camera 1's
centre in camera 0 (the translation of ``cam0_T_cam1``, from the ``cam_00`` and ``cam_01`` ``Transform3D``s,
``ChildFromParent``, as ``cameras_from_recording`` reads them). A COLMAP ``EQUIRECTANGULAR`` camera ``C`` (single
centre; ``u = W (lon_C + pi) / (2 pi)`` in pixel-corner coordinates, image centre = ``+Z_C``, ``+y`` down) sees this
panorama with its columns a quarter turn on, ``lon_E = lon_C + pi / 2``, so ``T_cam0_C = (Ry(+90 deg), c1 / 2)`` with
``Ry(+90 deg) = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]`` (``+Z_C`` is camera 0's ``+X``). slam-rs reports ``world_from_rig``
in the IMU frame ``imu_00`` (the rig reference), so a tracked pose ``T_world_imu`` becomes
``T_world_C = T_world_imu * T_imu_cam0 * T_cam0_C`` (COLMAP's ``cam_from_world`` is its inverse), with ``T_imu_cam0``
the inverse of the ``cam_00`` ``Transform3D``. Every factor is a static of the base, so the transform needs no file of
its own; with the profiles' zero lever arm the midpoint, and so the panorama centre, is the IMU origin.
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Literal

import insta360_io
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import torch
from jaxtyping import Int64
from numpy import ndarray
from rerun.catalog import DatasetEntry
from simplecv.imu_calibration import ImuCalibration, ImuTimeShift
from simplecv.ops.gpu_image import area_downscale_uint8

from dataforge import blueprints, paths, schema, writing
from dataforge.datasets import insta360_panorama
from dataforge.datasets.base import DataforgeDataset, FrameLimitedConfig, RemoteSequence
from dataforge.datasets.insta360_blueprint import PANO_ENTITY, colsfm_view_rig, segment_layout, segment_walk
from dataforge.dual_fisheye_cube import FACE_CAMS, FIRST_FACE_CAM, RIG
from dataforge.dual_fisheye_layers import (
    CUBE_GOP,
    CUBE_LAYER,
    CUBE_STRIDE,
    LENS_BATCH_PIXELS,
    FaceRig,
    LensCameras,
    cameras_from_recording,
    cube_indices,
    encode_and_log,
    encode_faces,
    face_rig,
    layer_device,
    log_face_cameras,
)
from dataforge.dual_fisheye_video import LENS_MAX_SIZE, BaseLensVideos, lens_pictures, read_base_lens_videos
from dataforge.identity import SequenceIdentity
from dataforge.logging_toolkit import log_camera_source, log_rig_node
from dataforge.video_encoding import AV1_CQ, AV1_GOP

PANORAMA_LAYER: str = "panorama"
"""The derived panorama, written only under ``--panorama``: an AV1 ``VideoStream`` at ``PANO_ENTITY`` on the frame times."""
CUBE_VIEW_LAYER: str = "cube_view"
"""The viewing faces, written only under ``--cube-view``: the same six faces at every frameset, on ``video_view``."""
RUN_SOURCE: str = schema.SLAM_RS_SOURCE
"""The run layer the segment-table card shows: slam-rs tracks these clips."""


@dataclass(frozen=True, slots=True)
class ClipSource:
    """One ``.insv`` clip on disk."""

    path: Path
    """The clip."""


@dataclass
class Insta360Config(FrameLimitedConfig):
    """Insta360 dual-fisheye ``.insv`` clips (local device captures) as a two-camera + IMU rig."""

    command: ClassVar[str] = "insta360"
    """Registry key and CLI subcommand."""

    _target: type = field(default_factory=lambda: Insta360Dataset)
    """Dataset class instantiated by ``setup()``."""
    root: Path = field(default_factory=lambda: paths.raw_root() / "insta360")
    """Directory holding the ``.insv`` clips; each clip is one sequence."""
    panorama: bool = False
    """Also write the panorama layer (RGB equirectangular, flow seam, AV1 NVENC). Run again with it to add the layer
    beside bases already written."""
    pano_width: int | None = None
    """Panorama width ``W`` (a multiple of 32; height ``W/2``); None = twice the lens width, its own density (3840 at 1920)."""
    pano_band_deg: float = insta360_panorama.SEAM_BAND_DEG
    """Half-width of the seam band, degrees either side of the seam plane, where the two lenses are blended."""
    pano_device: Literal["cuda", "cpu"] | None = None
    """Where the panorama is decoded and joined: ``cuda`` (NVDEC, CUDA remap, flow seam on NVOF, NVENC from device
    memory; the dataforge env) or ``cpu`` (PyAV, ``cv2.remap``; no NVOF there, so the band is the plain feather;
    NVENC when the host has it, else SVT-AV1). None = ``cuda`` when torch sees a GPU, else ``cpu``."""
    decode_threads: int = 4
    """PyAV threads per lens decoder of the panorama and cube layers on ``cpu``."""
    pano_cq: int = 34
    """NVENC constant-quality target of the panorama: a viewing layer, not an analysis input."""
    pano_gop: int = 30
    """Panorama keyframe interval in frames, about one second."""
    cube: bool = False
    """Also write the cube layer: the six-face cubemap per sampled frameset (RGB remap + AV1 NVENC)."""
    cube_stride: int = CUBE_STRIDE
    """The cube layer samples every this-many framesets, from frameset 0 (default 1: every base frame at the true camera rate)."""
    cube_max_framesets: int | None = None
    """Keep only the first this-many sampled framesets (a sample pack); None keeps all."""
    cube_face_size: int | None = None
    """Face side ``N`` (a multiple of 32); None = ``lens_size * 800 / 1920``."""
    cube_cq: int = 14
    """NVENC constant-quality target of the faces: they feed SfM and splat training, so near visually lossless."""
    cube_gop: int = CUBE_GOP
    """Face keyframe interval in sampled framesets (default 30: ~1 s at 30 Hz)."""
    cube_view: bool = False
    """Also write the cube_view layer: the six faces for viewing, at ``cube_view_stride``, on ``pinhole/video_view``."""
    cube_view_stride: int = 1
    """The viewing faces sample every this-many framesets, from frameset 0 to the last analysis face: every frame, for playback."""
    cube_view_cq: int = 36
    """NVENC constant-quality target of the viewing faces (dataforge's ``AV1_CQ``): pictures to watch, not to measure."""
    cube_view_gop: int = 30
    """Viewing face keyframe interval in sampled framesets, about one second at stride 1."""
    lens_device: Literal["cuda", "cpu"] | None = None
    """Where the base's lens videos are decoded, halved and encoded: ``cuda`` (NVDEC, CUDA box filter, NVENC from device
    memory, or SVT-AV1 where NVENC does not encode AV1; the dataforge env) or ``cpu`` (PyAV, torch on the host,
    NVENC when the host has it, else SVT-AV1). None: ``cuda`` when torch sees a GPU."""
    cube_device: Literal["cuda", "cpu"] | None = None
    """Where the faces are decoded and joined: ``cuda`` (NVDEC, CUDA remap, NVENC from device memory, or SVT-AV1 where NVENC
    does not encode AV1; the dataforge env) or ``cpu`` (PyAV, OpenCV remap; NVENC when the host has it, else software AV1). None: ``cuda`` when torch sees a GPU."""

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        """Two X4 Air clips from two days, 0.72 GB of .insv in all."""
        return (
            "VID_20261125_102732_00_015",  # 107 MB: a short single-file clip
            "VID_20261129_090343_00_020",  # 612 MB: a mid-length clip from another day
        )


def write_sensor_metadata(recording: rr.RecordingStream, noise: insta360_io.ImuNoise) -> None:
    """The sensor_metadata layer: the device profile's IMU noise model and the zero time shift on the IMU."""
    imu_node: str = schema.imu_path(RIG, 0)
    recording.log(
        imu_node,
        ImuCalibration(
            gyro_noise_density=noise.gyro_noise_density,
            accel_noise_density=noise.accel_noise_density,
            gyro_bias_random_walk=noise.gyro_bias_random_walk,
            accel_bias_random_walk=noise.accel_bias_random_walk,
            rate_hz=noise.rate_hz,
            source=noise.source,
        ),
        static=True,
    )
    recording.log(imu_node, ImuTimeShift(applied_ns=0, source="none applied: frames carry the profile's time model"), static=True)


class Insta360Dataset(DataforgeDataset[Insta360Config, ClipSource]):
    """Converts ``.insv`` clips into a base layer (lens videos, IMU, calibration), a sensor_metadata layer (the IMU noise
    model, for a profiled body) and, on request, a panorama layer."""

    layers: tuple[str, ...] = (paths.BASE_LAYER, paths.SENSOR_METADATA_LAYER, PANORAMA_LAYER, CUBE_LAYER, CUBE_VIEW_LAYER)


    def download(self) -> None:
        """Local device captures: check that the clip directory holds a clip."""
        if not any(self.config.root.glob("*.insv")):
            raise FileNotFoundError(f"no .insv clip in {self.config.root}: copy the camera's clips there")

    final_per_raw: ClassVar[float] = 0.28
    """Measured 2026-12-07 on the base (AV1 lenses at 1920, since 2026-11-23), the default convert's only sizeable layer: X4 Air
    clip ``VID_20261118_073341_00_007``, 470.8 MB of base for its first 180.1 s of 1068.6 s (1.67 GB of its 9.92 GB clip),
    0.28 (``scratch/pipelines-package/proof/local-pr1-pr8/df/timing/convert.jsonl``, 2026-11-27); the X5 clip
    ``VID_20261113_145021_00_003`` gave 276.6 MB from 1.98 GB, 0.14 (``scratch/slam-blueprints/x5-dataforge``,
    2026-11-30). The corpus is X4 Air clips, so the X4 Air figure. ``--panorama``, ``--cube`` and ``--cube-view`` add to it."""

    def remote_sequences(self) -> list[RemoteSequence]:
        """Every discovered clip with the bytes of its ``.insv`` file(s); the clips are local and nothing is deleted after convert."""
        rows: list[RemoteSequence] = []
        for identity, source in self.discover():
            lens_1: Path = source.path.with_name(source.path.name.replace("_00_", "_10_", 1))
            files: list[Path] = [source.path, lens_1] if lens_1 != source.path and lens_1.is_file() else [source.path]
            day: str = source.path.name.split("_")[1] if source.path.name.count("_") >= 2 else ""
            # Group by capture day (``VID_<YYYYMMDD>_...``): one day is one outing, one place and its light.
            rows.append(RemoteSequence(key=identity.sequence_key, size_bytes=sum(path.stat().st_size for path in files), files=(), group=day))
        return rows

    def discover(self) -> list[tuple[SequenceIdentity, ClipSource]]:
        """Every ``.insv`` clip directly in the root, named by its file stem; a two-file clip (``…_00_…`` holds lens 0
        and the trailer, ``…_10_…`` lens 1, as ``insta360_io`` pairs them) is one clip, named by its ``_00_`` file."""
        paths: list[Path] = sorted(self.config.root.glob("*.insv"))
        names: set[str] = {path.name for path in paths}

        def is_lens_1_member(path: Path) -> bool:
            parts: list[str] = path.name.split("_")
            field: int | None = next((i for i, part in enumerate(parts) if part in ("00", "10")), None)
            return field is not None and parts[field] == "10" and "_".join([*parts[:field], "00", *parts[field + 1 :]]) in names

        return [(SequenceIdentity(self.config.name, (path.stem,)), ClipSource(path)) for path in paths if not is_lens_1_member(path)]

    def convert(self, identity: SequenceIdentity, source: ClipSource, *, force: bool) -> Path:
        """Write the pending layers of one clip: the base, the sensor_metadata of a profiled body, and the panorama under ``--panorama``."""
        targets, pending = self.pending_layers(identity, force=force, roots=[self.config.root])
        if not self.config.panorama:
            pending = [layer for layer in pending if layer != PANORAMA_LAYER]
        if not self.config.cube:
            pending = [layer for layer in pending if layer != CUBE_LAYER]
        if not self.config.cube_view:
            pending = [layer for layer in pending if layer != CUBE_VIEW_LAYER]
        if pending:
            # The reader logs the cameras at the size the base stores; the lens videos are written re-encoded (write_lens_videos).
            reader: insta360_io.InsvReader = insta360_io.InsvReader(
                source.path,
                entity_path=schema.rig_path(RIG),
                timeline_name=schema.TIMELINE,
                frame_limit=self.config.frame_limit,
                max_lens_size=LENS_MAX_SIZE,
                videos=False,
            )
            writers: dict[str, Callable[[rr.RecordingStream], None]] = {
                paths.BASE_LAYER: lambda recording: self.write_base(recording, identity, reader),
                PANORAMA_LAYER: lambda recording: self.write_panorama(recording, targets[paths.BASE_LAYER]),
                CUBE_LAYER: lambda recording: self.write_cube(recording, targets[paths.BASE_LAYER]),
                CUBE_VIEW_LAYER: lambda recording: self.write_cube_view(recording, targets[paths.BASE_LAYER]),
            }
            noise: insta360_io.ImuNoise | None = reader.rig.imu_noise
            if noise is None:  # an unprofiled body has no noise model, so slam-rs refuses it; nothing to write
                pending = [layer for layer in pending if layer != paths.SENSOR_METADATA_LAYER]
            else:
                writers[paths.SENSOR_METADATA_LAYER] = functools.partial(write_sensor_metadata, noise=noise)
            self.write_layers(
                identity,
                targets,
                pending,
                writers,
                base_blueprint=segment_layout(panorama=PANORAMA_LAYER in pending, view_faces=CUBE_VIEW_LAYER in pending),
            )
        return targets[paths.BASE_LAYER]

    def write_base(self, recording: rr.RecordingStream, identity: SequenceIdentity, reader: insta360_io.InsvReader) -> None:
        """The reader's chunks (cameras at the stored size, exposure, IMU), the lens videos re-encoded, then the exoego:v2
        tags and the capture properties."""
        rig: insta360_io.InsvRig = reader.rig
        width, height = rig.resolution
        stored: tuple[int, int] = reader.stored_size
        for chunk in reader.chunks():
            rr.send_chunks(chunk, recording=recording)
        self.write_lens_videos(recording, rig, stored)
        profiled: bool = rig.profile_name is not None
        # Without a device profile the IMU has no pose in the rig (the reader logged the reason), so no sensor is the
        # rig frame and the IMU gets no noise model: slam-rs refuses such a rig instead of running VIO on it.
        log_rig_node(recording, RIG, reference="imu_00" if profiled else None, num_cameras=2, name=rig.camera_type)
        recording.log(schema.imu_path(RIG, 0), rr.AnyValues(name="imu", kind="imu"), static=True)
        for cam in range(2):
            name: str = f"lens{cam}"
            recording.log(schema.cam_path(RIG, cam), rr.AnyValues(name=name, kind="rgb"), static=True)
            log_camera_source(
                recording,
                RIG,
                cam,
                name=name,
                source_width=width,
                source_height=height,
                video_codec="av1",
                cq=AV1_CQ,
                gop=AV1_GOP,
                stored_width=stored[0],
                stored_height=stored[1],
                stream_id=f"track{rig.lens_track[cam]}",
            )
        frame_ns: Int64[ndarray, " n"] = rig.frame_ns()
        self.timer.capture_s = float(frame_ns[-1] - frame_ns[0]) / 1e9
        writing.send_capture_properties(
            recording,
            identity,
            num_cameras=2,
            num_frames=rig.num_frames,
            start_time_ns=rig.start_ns,
            duration_s=self.timer.capture_s,
            clock_source="Insta360 trailer clock; "
            + ("frames at the middle row's mid-exposure time" if profiled else "frames at the raw exposure-record stamps (no device profile)"),
        )

    def write_lens_videos(self, recording: rr.RecordingStream, rig: insta360_io.InsvRig, stored: tuple[int, int]) -> None:
        """Store both lens videos box-filtered to ``stored`` (width, height) and encoded AV1 (``AV1_CQ``, a keyframe every
        ``AV1_GOP``), on the clip's frame times (``dual_fisheye_video``).

        Lens ``k`` is read through the rig as lens ``k`` (whichever track holds it, its ``stream_id``) and becomes ``cam_0k``.
        On ``lens_device`` ``cuda`` no picture leaves the GPU: NVDEC (``decode_runs``), the box filter, NVENC from device
        memory (SVT-AV1 from host memory where NVENC does not encode AV1).
        """
        width, height = rig.resolution
        device: torch.device = layer_device(self.config.lens_device)
        with self.timer.stage("base:lenses"):
            pictures = lens_pictures(rig, np.arange(rig.num_frames, dtype=np.int64), device, batch=max(1, LENS_BATCH_PIXELS // (width * height)), threads=self.config.decode_threads)
            encode_and_log(
                recording,
                (torch.stack([area_downscale_uint8(lens, (stored[1], stored[0])) for lens in pair]) for pair in pictures),
                [schema.video_path(RIG, lens) for lens in range(2)],
                rig.frame_ns() - rig.start_ns,
                width=stored[0],
                height=stored[1],
                gop=AV1_GOP,
                cq=AV1_CQ,
                device=device,
            )

    def write_panorama(self, recording: rr.RecordingStream, base: Path) -> None:
        """Join every frameset's two lens images into the panorama (frame ``E``, module docstring) and log it as AV1 on the frame times.

        The tables come from the two cameras as the base recording states them (``cameras_from_recording``), the pictures
        from its lens videos (``BaseLensVideos``). On ``pano_device`` ``cuda`` no picture leaves the GPU: NVDEC, remap,
        flow seam, NVENC.
        """
        lenses: LensCameras = cameras_from_recording(base)
        source: BaseLensVideos = read_base_lens_videos(base)
        width: int = self.config.pano_width or insta360_panorama.default_panorama_width(lenses.size[0])
        table: insta360_panorama.PanoramaTable = insta360_panorama.panorama_table(lenses.cameras, lenses.lens1_from_lens0, lenses.size, width, self.config.pano_band_deg)
        width, height = table.size
        device: torch.device = layer_device(self.config.pano_device)
        with contextlib.closing(insta360_panorama.PanoramaJoin(table, lenses.size, device)) as join:
            rr.log(
                PANO_ENTITY,
                rr.AnyValues(
                    video_codec="av1",
                    cq=self.config.pano_cq,
                    gop=self.config.pano_gop,
                    width=width,
                    height=height,
                    seam=join.seam_kind,
                    seam_band_deg=self.config.pano_band_deg,
                ),
                static=True,
                recording=recording,
            )
            with self.timer.stage("panorama"):
                batch: int = max(1, LENS_BATCH_PIXELS // (lenses.size[0] * lenses.size[1]))
                pictures = lens_pictures(source, np.arange(source.num_frames, dtype=np.int64), device, batch=batch, threads=self.config.decode_threads)
                encode_and_log(
                    recording,
                    (join.panoramas(lens0, lens1)[None] for lens0, lens1 in pictures),
                    [PANO_ENTITY],
                    source.times_ns,
                    width=width,
                    height=height,
                    gop=self.config.pano_gop,
                    cq=self.config.pano_cq,
                    device=device,
                )

    def write_cube(self, recording: rr.RecordingStream, base: Path) -> None:
        """Join every ``cube_stride``-th frameset's two lens images into the six cube faces (the analysis faces SfM, the
        masks and splat training read) and log each face as AV1 on the frameset's stamp at ``pinhole/video``."""
        rig: FaceRig = face_rig(base, self.config.cube_face_size)
        indices: Int64[ndarray, " k"] = self.analysis_indices(rig.source.num_frames)
        recording.send_property(
            "cube",
            rr.AnyValues(
                face_size=rig.size, stride=self.config.cube_stride, framesets=int(indices.size), first_cam=FIRST_FACE_CAM,
                faces=[face.name for face in rig.faces], cq=self.config.cube_cq, gop=self.config.cube_gop,
            ),
        )
        log_face_cameras(recording, rig)
        with self.timer.stage("cube:faces"):
            encode_faces(
                recording,
                rig,
                indices,
                [schema.video_path(RIG, cam) for cam in FACE_CAMS],
                cq=self.config.cube_cq,
                gop=self.config.cube_gop,
                device=layer_device(self.config.cube_device),
                threads=self.config.decode_threads,
            )

    def write_cube_view(self, recording: rr.RecordingStream, base: Path) -> None:
        """The same six faces at every ``cube_view_stride``-th frameset up to the last analysis face, for playback: AV1 at
        ``cube_view_cq`` on ``pinhole/video_view``, beside the analysis faces' ``pinhole/video`` (a second decode of the
        base; one pass would hold twelve encoder sessions, past ``DATAFORGE_NVENC_SLOTS`` and a GeForce driver's limit)."""
        rig: FaceRig = face_rig(base, self.config.cube_face_size)
        last: int = int(self.analysis_indices(rig.source.num_frames)[-1])
        indices: Int64[ndarray, " k"] = cube_indices(last + 1, self.config.cube_view_stride, None)
        recording.send_property(
            "cube_view",
            rr.AnyValues(
                face_size=rig.size,
                stride=self.config.cube_view_stride,
                framesets=int(indices.size),
                first_cam=FIRST_FACE_CAM,
                cq=self.config.cube_view_cq,
                gop=self.config.cube_view_gop,
            ),
        )
        log_face_cameras(recording, rig)
        with self.timer.stage("cube_view:faces"):
            entities: list[str] = [schema.video_view_path(RIG, cam) for cam in FACE_CAMS]
            encode_faces(
                recording,
                rig,
                indices,
                entities,
                cq=self.config.cube_view_cq,
                gop=self.config.cube_view_gop,
                device=layer_device(self.config.cube_device),
                threads=self.config.decode_threads,
            )

    def analysis_indices(self, frames: int) -> Int64[ndarray, " k"]:
        """The framesets the analysis faces sample (``cube_stride``, ``cube_max_framesets``); the viewing faces end at the last."""
        return cube_indices(frames, self.config.cube_stride, self.config.cube_max_framesets)

    def default_blueprint(self) -> rrb.Blueprint:
        """The base's layout: no panorama pane, since the panorama is an opt-in derived layer."""
        return segment_layout(panorama=False)

    def catalog_blueprints(self, entry: DatasetEntry) -> tuple[rrb.Blueprint, rrb.Blueprint]:
        """The segment layout shows the panorama tab when any registered segment holds the panorama layer, plays the
        viewing faces when every segment holds the cube_view layer (one layout serves the dataset: a segment without
        them would get empty face panes, while the analysis faces play in every segment), draws colsfm's viewing rig
        when a colsfm layer holds it (``insta360_blueprint.colsfm_view_rig``), and its overviews frame the walk when
        the dataset holds one walked segment (``insta360_blueprint.segment_walk``)."""
        layer_names: list[list[str]] = entry.segment_table().to_arrow_table()["rerun_layer_names"].to_pylist()
        view_faces: bool = bool(layer_names) and all(CUBE_VIEW_LAYER in names for names in layer_names)
        layout: rrb.Blueprint = segment_layout(
            panorama=any(PANORAMA_LAYER in names for names in layer_names),
            view_faces=view_faces,
            view_rig=colsfm_view_rig(entry, view_faces),
            walk=segment_walk(entry),
        )
        return layout, self.table_blueprint()

    def table_blueprint(self) -> rrb.Blueprint:
        """Preview card: the rig beside lens 0."""
        return blueprints.table_blueprint(
            2,
            rig=RIG,
            run_source=RUN_SOURCE,
            chase=blueprints.ChaseEye("+z", 3.0),
            front_pane=blueprints.camera_view("lens0", RIG, 0, contents=[schema.video_path(RIG, 0)]),
        )
