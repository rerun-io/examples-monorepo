"""HO-Cap layer writers using the shared hand, object, mesh and video writers."""

import colorsys
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import rerun as rr
from jaxtyping import Bool, Float32, Float64, Int64, UInt8, UInt16, UInt32
from numpy import ndarray
from simplecv.camera_parameters import BrownConradyDistortion, Extrinsics, Intrinsics, PinholeParameters
from simplecv.ops.mano.mano_np import MANOLayerNP

from dataforge import hands, meshes, objects, schema, writing
from dataforge.archives import MemberSource
from dataforge.datasets.hocap_mesh import textured_glb
from dataforge.datasets.hocap_source import (
    CLOCK_SOURCE,
    DEPTH_UNIT_MM,
    EGO_RIG,
    FRAME_RATE,
    MANO_SIDES,
    MASK_BACKGROUND,
    SOURCE_REVISION,
    HandLabels,
    HocapCamera,
    SequenceData,
    decode_depth_png,
    depth_codes,
    mask_class_lut,
    mask_classes,
    pose_matrices,
    posed_rows,
    present_rows,
    read_labels,
)
from dataforge.depth_video import encode_depth_av1, log_depth_video
from dataforge.identity import SequenceIdentity
from dataforge.logging_toolkit import (
    annotation_context,
    frame_index_column,
    log_camera_node,
    log_camera_source,
    log_pose_track,
    log_rig_node,
    log_video_stream,
    time_column,
)
from dataforge.timing import SequenceTimer
from dataforge.video_encoding import AV1_CQ, AV1_GOP, FrameSource, encode_frames_to_mp4, parallel_clips, work_dir

DEPTH_QP: int = 16
"""Constant QP of the depth video: about 9x smaller than the shipped PNGs, median error under a code (2 mm)."""
DEPTH_GOP: int = 10
"""Keyframe interval of the depth video: a seek decodes at most 10 frames."""
DEPTH_WORKERS: int = 8
"""Cameras decoded and encoded at once: all eight. Frames stream into the encoder, so memory is a frame per camera."""
DEPTH_DECODE_THREADS: int = 4
"""PNG-decoding threads per depth camera, so each encoder gets frames as fast as it encodes them."""
DEPTH_DECODE_WINDOW: int = 32
"""Frames decoded ahead per camera: bounds memory at 32 decoded frames (20 MB) per camera."""
DEPTH_CHUNK_FRAMES: int = 20 * DEPTH_GOP
"""Depth frames per chunk: 20 whole GOPs, about 2 MB, the size of the colour video's chunks (Mp4Reader's)."""
MASK_CHUNK_FRAMES: int = 16
"""Masks per chunk: 16 x 307 KB uncompressed, so showing one frame fetches 16 masks, not the camera's whole sequence."""
MASK_WORKERS: int = 8
"""Cameras whose label files are read at once: one per RealSense camera."""
MASK_OPACITY: float = 0.6
"""Segmentation drawn over the camera image, which stays visible."""

MANO_BATCH: int = 64
"""Frames per MANO forward pass; bounds the vertex buffer of one call."""


def segmentation_class_descriptions(classes: Sequence[str]) -> list[rr.ClassDescription]:
    """The mask classes of ``mask_classes``: 1 + each dataset-wide index, then a transparent background.

    Objects get golden-ratio hues so neighbouring ids differ; the hands keep fixed magenta and cyan in every sequence.
    """
    colors: dict[str, tuple[int, int, int]] = {"RIGHT_HAND": (240, 90, 240), "LEFT_HAND": (90, 230, 230)}
    descriptions: list[rr.ClassDescription] = []
    for index, name in enumerate(classes):
        hue: tuple[float, float, float] = colorsys.hsv_to_rgb((index * 0.61803398875) % 1.0, 0.75, 1.0)
        color: tuple[int, int, int] = colors.get(name, (int(hue[0] * 255), int(hue[1] * 255), int(hue[2] * 255)))
        descriptions.append(rr.ClassDescription(info=rr.AnnotationInfo(id=1 + index, label=name, color=color)))
    descriptions.append(rr.ClassDescription(info=rr.AnnotationInfo(id=MASK_BACKGROUND, label="background", color=(0, 0, 0, 0))))
    return descriptions


def write_base(
    recording: rr.RecordingStream,
    scene: SequenceData,
    subject: MemberSource,
    key: str,
    identity: SequenceIdentity,
    timer: SequenceTimer,
    classes: Sequence[str],
) -> None:
    """Write native color streams, calibrated rigs, a dense PV pose track and the root classes, segmentation classes included."""
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True, recording=recording)
    rr.log("/", annotation_context(segmentation_class_descriptions(classes)), static=True, recording=recording)

    def encode(source: HocapCamera, clip: Path) -> None:
        # A ParallelZipReader: the camera threads read the subject zip side by side (ZipFile.read would make them take turns).
        count: int = encode_frames_to_mp4(
            (subject.read(f"{key}/{source.serial}/color_{index:06d}.jpg") for index in range(scene.count)),
            clip,
            source=FrameSource("jpeg"),
            fps=FRAME_RATE,
            gop=AV1_GOP,
            cq=AV1_CQ,
        )
        if count != scene.count:
            raise ValueError(f"{key}/{source.serial}: encoded {count} frames, expected {scene.count}")

    resolutions: list[str] = []
    with work_dir("hocap-") as work:
        clips: list[Path] = [work / f"{source.serial}.mp4" for source in scene.cameras]
        jobs = [(clip, partial(encode, source, clip)) for source, clip in zip(scene.cameras, clips, strict=True)]
        with parallel_clips(jobs, timer) as encoded:
            for source, color, clip in zip(scene.cameras, scene.intrinsics, encoded, strict=True):
                rig: int = source.rig
                serial: str = source.serial
                log_rig_node(recording, rig, reference=schema.CAM0_REFERENCE if source.kind == "ego" else None, num_cameras=1, name=serial, kind=source.kind)
                transform: Float64[ndarray, "4 4"] = np.eye(4) if source.kind == "ego" else scene.world_T_cam[rig]
                camera: PinholeParameters = PinholeParameters(
                    name=serial,
                    extrinsics=Extrinsics(world_R_cam=transform[:3, :3], world_t_cam=transform[:3, 3]),
                    intrinsics=Intrinsics.from_focal_principal_point(
                        camera_conventions="RDF", fl_x=color.fx, fl_y=color.fy, cx=color.ppx, cy=color.ppy, width=color.width, height=color.height
                    ),
                    distortion=BrownConradyDistortion(*color.coeffs) if color.coeffs else None,
                )
                log_camera_node(recording, rig, 0, camera, name=serial, kind="rgb", image_plane_distance=0.05)
                resolutions.append(
                    log_camera_source(
                        recording, rig, 0, name=serial, source_width=color.width, source_height=color.height, video_codec="av1", cq=AV1_CQ, gop=AV1_GOP
                    )
                )
                log_video_stream(recording, clip, schema.video_path(rig, 0), times_ns=scene.times_ns, frame_indices=scene.frame_indices)
    posed: Bool[ndarray, "n"] = posed_rows(scene.pv)
    log_pose_track(
        recording,
        schema.rig_path(EGO_RIG),
        times_ns=scene.times_ns,
        frame_indices=scene.frame_indices,
        translations_xyz=np.where(posed[:, None], scene.pv[:, 4:], np.float32(np.nan)),
        quaternions_xyzw=np.where(posed[:, None], scene.pv[:, :4], np.float32(np.nan)),
    )
    writing.send_capture_properties(
        recording,
        identity,
        num_frames=scene.count,
        num_cameras=len(scene.cameras),
        source_revision=SOURCE_REVISION,
        clock_source=CLOCK_SOURCE,
        source_num_frames=scene.meta.num_frames,
        source_resolution=pa.array(resolutions),
    )
    recording.send_property(
        "episode",
        rr.AnyValues(
            subject_id=scene.meta.subject_id,
            object_ids=pa.array(scene.meta.object_ids),
            task_id=scene.meta.task_id,
            mano_sides=pa.array(scene.meta.mano_sides),
        ),
    )


def write_depth(recording: rr.RecordingStream, scene: SequenceData, subject: MemberSource, key: str) -> None:
    """Shipped depth of each RealSense camera as a 10-bit AV1 ``DepthVideoStream`` under its pinhole, coloured by its video.

    The PNGs are already registered to the colour camera (the authors' toolkit back-projects them with the colour intrinsics),
    so no depth calibration is logged. Cameras decode and encode concurrently; each encode takes an NVENC slot.
    """

    def encode(camera: HocapCamera) -> list[bytes]:
        def decode(index: int) -> UInt16[ndarray, "h w"]:
            return depth_codes(decode_depth_png(subject.read(f"{key}/{camera.serial}/depth_{index:06d}.png")))

        def frames() -> Iterator[UInt16[ndarray, "h w"]]:
            # The encoder holds an NVENC slot from its first frame to its last, so one decoding thread kept the slots busy
            # waiting for PNGs. A few threads decode a window ahead, in order (zlib and libpng release the GIL).
            with ThreadPoolExecutor(max_workers=DEPTH_DECODE_THREADS) as decoders:
                for start in range(0, scene.count, DEPTH_DECODE_WINDOW):
                    yield from decoders.map(decode, range(start, min(start + DEPTH_DECODE_WINDOW, scene.count)))

        size = scene.meta.realsense  # the depth is registered to the colour image, so it has its size
        return encode_depth_av1(frames, count=scene.count, width=size.width, height=size.height, qp=DEPTH_QP, gop=DEPTH_GOP)

    with ThreadPoolExecutor(max_workers=DEPTH_WORKERS) as pool:
        for camera, samples in zip(scene.exo, pool.map(encode, scene.exo), strict=True):
            log_depth_video(
                recording,
                schema.depth_path(camera.rig, 0),
                samples,
                times_ns=scene.times_ns,
                frame_indices=scene.frame_indices,
                meter=1000.0 / DEPTH_UNIT_MM,
                color_reference=schema.video_path(camera.rig, 0),
                chunk_frames=DEPTH_CHUNK_FRAMES,
            )


def write_masks(
    recording: rr.RecordingStream, scene: SequenceData, labels: MemberSource, key: str, *, members: frozenset[str], classes: Sequence[str]
) -> None:
    """Each label file's ``seg_mask`` as a ``SegmentationImage`` over its RealSense camera, in dataset-wide class ids.

    A missing label file is a missing row, as for the 2D hand labels. The masks stay 640x480: they are renderings of the fitted
    meshes, so no smaller exact version exists.
    """
    lut: UInt8[ndarray, "256"] = mask_class_lut(scene.meta.object_ids, classes)

    def read(camera: HocapCamera) -> tuple[list[int], list[bytes], tuple[int, int]]:
        rows: list[int] = []
        buffers: list[bytes] = []
        shape: tuple[int, int] = (0, 0)
        for index in range(scene.count):
            member: str = f"{key}/{camera.serial}/label_{index:06d}.npz"
            if member not in members:
                continue
            with np.load(BytesIO(labels.read(member)), allow_pickle=False) as label:
                mask: UInt8[ndarray, "h w"] = label["seg_mask"]
                listed: list[str] = [str(name) for name in label["obj_class_names"]]
            try:
                classified: UInt8[ndarray, "h w"] = mask_classes(mask, listed, scene.meta.object_ids, lut)
            except ValueError as error:
                raise ValueError(f"{member}: {error}") from None
            shape = classified.shape
            rows.append(index)
            buffers.append(classified.tobytes())
        return rows, buffers, shape

    # Each label is inflated twice (labels.zip, then the npz's own zip); zlib releases the GIL, so cameras read in parallel.
    with ThreadPoolExecutor(max_workers=MASK_WORKERS) as pool:
        for camera, (rows, buffers, (height, width)) in zip(scene.exo, pool.map(read, scene.exo), strict=True):
            if not rows:
                continue
            entity: str = schema.segmentation_path(camera.rig, 0)
            selected: Int64[ndarray, "m"] = np.asarray(rows, dtype=np.int64)
            rr.log(entity, rr.SegmentationImage.from_fields(opacity=MASK_OPACITY), static=True, recording=recording)
            image_format = rr.components.ImageFormat(width, height, channel_datatype=rr.encodings.ChannelDatatype.U8)
            for start in range(0, len(rows), MASK_CHUNK_FRAMES):
                batch: slice = slice(start, start + MASK_CHUNK_FRAMES)
                chunk_rows: Int64[ndarray, "c"] = selected[batch]
                rr.send_columns(
                    entity,
                    indexes=[time_column(scene.times_ns[chunk_rows]), frame_index_column(scene.frame_indices[chunk_rows])],
                    columns=rr.SegmentationImage.columns(buffer=buffers[batch], format=[image_format] * len(chunk_rows)),
                    recording=recording,
                )


def write_hands(recording: rr.RecordingStream, scene: SequenceData, archive: ZipFile, key: str, *, members: frozenset[str]) -> None:
    """Write shipped 3D/2D labels and every MANO parameter, including missing rows."""
    labels: HandLabels = read_labels(archive, key, scene, members=members)
    hands.log_keypoints3d(recording, times_ns=scene.times_ns, frame_indices=scene.frame_indices, positions=labels.xyz, confidence=None)
    for camera in scene.exo:
        rig: int = camera.rig
        hands.log_keypoints2d(
            recording, schema.coco133_uv_path(rig, 0), times_ns=scene.times_ns, frame_indices=scene.frame_indices, positions=labels.uv[rig], confidence=None
        )
    for side, mano in zip(MANO_SIDES, scene.mano, strict=True):
        parameters: Float32[ndarray, "n 51"] = np.where(present_rows(mano)[:, None], mano, np.float32(np.nan))
        path: str = schema.hand_mano_path(side)
        rr.log(
            path,
            rr.AnyValues(betas=scene.betas, use_pca=True, source="poses_m.npy", present=side in scene.meta.mano_sides),
            static=True,
            recording=recording,
        )
        rr.send_columns(
            path,
            indexes=[time_column(scene.times_ns), frame_index_column(scene.frame_indices)],
            columns=rr.AnyValues.columns(
                global_orient=pa.FixedSizeListArray.from_arrays(pa.array(parameters[:, :3].reshape(-1)), 3),
                pca_coefficients=pa.FixedSizeListArray.from_arrays(pa.array(parameters[:, 3:48].reshape(-1)), 45),
                translation=pa.FixedSizeListArray.from_arrays(pa.array(parameters[:, 48:].reshape(-1)), 3),
            ),
            recording=recording,
        )


def write_hand_meshes(recording: rr.RecordingStream, scene: SequenceData) -> None:
    """Evaluate the shipped PCA parameters in small batches; a static triangle list, and a Clear on rows without a hand."""
    for side, mano in zip(MANO_SIDES, scene.mano, strict=True):
        if side not in scene.meta.mano_sides:
            continue
        model: MANOLayerNP = MANOLayerNP(side=side, betas=scene.betas, use_pca=True)
        path: str = schema.hand_mesh_path(side)
        faces: UInt32[ndarray, "f 3"] = np.asarray(model.f, dtype=np.uint32)
        # The triangle list once, statically (as SOMA-X and DAS-Ego): on a frame row the 0.44 viewer can meet vertices first.
        meshes.log_mesh_topology(recording, path, topology=faces, albedo_factor=hands.HAND_ALBEDO[side])
        for start in range(0, scene.count, MANO_BATCH):
            batch: slice = slice(start, start + MANO_BATCH)
            parameters: Float32[ndarray, "n 51"] = mano[batch]
            valid: Bool[ndarray, "n"] = present_rows(parameters)
            vertices: Float32[ndarray, "k v 3"] = np.empty((0, model.num_verts, 3), dtype=np.float32)
            if np.any(valid):
                result: tuple[Float32[ndarray, "k v 3"], Float32[ndarray, "k 21 3"]] = model(parameters[valid, :48], parameters[valid, 48:])
                vertices = result[0]
            meshes.log_mesh_frames(
                recording, path, times_ns=scene.times_ns[batch], frame_indices=scene.frame_indices[batch], vertices=vertices, trusted=valid.tolist()
            )


def write_object_poses(recording: rr.RecordingStream, scene: SequenceData) -> None:
    """Write shipped object transforms; confidence is 1.0 on valid rows and 0.0 on missing ones."""
    for alias, poses in zip(scene.meta.object_ids, scene.objects, strict=True):
        transforms: Float64[ndarray, "n 4 4"] = pose_matrices(poses)
        confidence: Float32[ndarray, "n"] = posed_rows(poses).astype(np.float32)
        objects.log_object_pose(
            recording, alias, times_ns=scene.times_ns, frame_indices=scene.frame_indices, transforms=transforms, confidence=confidence
        )


def write_object_meshes(recording: rr.RecordingStream, scene: SequenceData, archive: ZipFile) -> None:
    """Write textured meshes, transparent on missing pose rows; the mesh layer never duplicates object transforms."""
    for alias, poses in zip(scene.meta.object_ids, scene.objects, strict=True):
        posed: Bool[ndarray, "n"] = posed_rows(poses)
        objects.log_object_mesh(
            recording,
            alias,
            times_ns=scene.times_ns,
            frame_indices=scene.frame_indices,
            asset=rr.Asset3D(contents=textured_glb(archive, alias), media_type="model/gltf-binary"),
            confidence=posed.astype(np.float32),
            posed=posed,
            trust_threshold=0.0,
        )
