"""Shared sparse object poses and confidence-driven static mesh visibility."""

import json
import struct
from collections.abc import Callable
from typing import Literal

import numpy as np
import rerun as rr
from jaxtyping import Bool, Float32, Float64, Int64
from numpy import ndarray
from scipy.spatial.transform import Rotation

from dataforge import schema
from dataforge.logging_toolkit import frame_index_column, log_dense_pose_track, log_pose_track, time_column


def log_object_pose(
    recording: rr.RecordingStream,
    alias: str,
    *,
    times_ns: Int64[ndarray, "t"],
    frame_indices: Int64[ndarray, "t"],
    transforms: Float64[ndarray, "t 4 4"],
    confidence: Float32[ndarray, "t"] | Float64[ndarray, "t"],
    missing: Literal["skip", "invalidate"] = "skip",
) -> None:
    """Write finite Float64[t,4,4] poses and dense Float32/Float64[t] confidence.

    Missing poses have non-finite transforms; confidence never suppresses a pose.
    The default skips missing poses unchanged; "invalidate" writes dense NaN poses.
    """
    posed: Bool[ndarray, "t"] = np.isfinite(transforms).all(axis=(1, 2))
    if missing == "invalidate":
        log_dense_pose_track(recording, schema.objects_path(alias), times_ns=times_ns, frame_indices=frame_indices, transforms=transforms)
    elif np.any(posed):
        log_pose_track(
            recording,
            schema.objects_path(alias),
            times_ns=times_ns[posed],
            frame_indices=frame_indices[posed],
            translations_xyz=transforms[posed, :3, 3],
            quaternions_xyzw=Rotation.from_matrix(transforms[posed, :3, :3]).as_quat(),
        )
    rr.send_columns(
        schema.object_confidence_path(alias),
        indexes=[time_column(times_ns), frame_index_column(frame_indices)],
        columns=rr.Scalars.columns(scalars=confidence),
        recording=recording,
    )


def log_object_mesh(
    recording: rr.RecordingStream,
    alias: str,
    *,
    times_ns: Int64[ndarray, "t"],
    frame_indices: Int64[ndarray, "t"],
    asset: rr.Asset3D,
    confidence: Float32[ndarray, "t"] | Float64[ndarray, "t"],
    posed: Bool[ndarray, "t"],
    trust_threshold: float,
) -> None:
    """Log geometry visible where Bool[t] posed and Float32/Float64[t] confidence exceeds the threshold."""
    path: str = schema.object_mesh_path(alias)
    rr.log(path, asset, static=True, recording=recording)
    trusted: Bool[ndarray, "t"] = posed & (confidence > trust_threshold)
    if len(trusted):
        # Rows only where visibility changes; latest-at carries them.
        changes: Int64[ndarray, "k"] = np.flatnonzero(np.r_[True, trusted[1:] != trusted[:-1]])
        albedo: Float32[ndarray, "k 4"] = np.ones((len(changes), 4), dtype=np.float32)
        albedo[:, 3] = trusted[changes]
        rr.send_columns(
            path,
            indexes=[time_column(times_ns[changes]), frame_index_column(frame_indices[changes])],
            columns=rr.Asset3D.columns(albedo_factor=albedo),
            recording=recording,
        )
    # The mesh repeats the confidence behind its alpha: one click away in the viewer, one column away in a query
    # (SHOW3D tests assert it). Without a blueprint the auto layout therefore also offers a time series for it.
    rr.send_columns(
        path,
        indexes=[time_column(times_ns), frame_index_column(frame_indices)],
        columns=rr.Scalars.columns(scalars=confidence),
        recording=recording,
    )


def _edit_glb_json(glb: bytes, edit: Callable[[dict], None]) -> bytes:
    """Apply ``edit`` to a GLB's JSON document in place and repack; every binary chunk is kept byte for byte."""
    if len(glb) < 20 or struct.unpack_from("<4sII", glb) != (b"glTF", 2, len(glb)):
        raise ValueError("invalid GLB v2 header")
    length, kind = struct.unpack_from("<I4s", glb, 12)
    if kind != b"JSON" or 20 + length > len(glb):
        raise ValueError("invalid GLB JSON chunk")
    document: dict = json.loads(glb[20 : 20 + length])
    edit(document)
    payload: bytes = json.dumps(document, separators=(",", ":")).encode()
    payload += b" " * (-len(payload) % 4)
    tail: bytes = glb[20 + length :]
    return struct.pack("<4sII", b"glTF", 2, 20 + len(payload) + len(tail)) + struct.pack("<I4s", len(payload), b"JSON") + payload + tail


def strip_texture_transform(glb: bytes) -> bytes:
    """Remove unsupported texture transforms, preserving all other GLB chunks.

    Rerun 0.38.1 rejects glTF files requiring KHR_texture_transform
    (checked with native Viewer pixels on 2026-09-25).

    GLB's open-ended JSON document is edited structurally; binary buffers, node
    scales and unrelated extensions are left intact.
    """

    def edit(document: dict) -> None:
        extension: str = "KHR_texture_transform"
        for key in ("extensionsUsed", "extensionsRequired"):
            names: object = document.get(key)
            if isinstance(names, list):
                document[key] = [name for name in names if name != extension]
                if not document[key]:
                    del document[key]
        # Traverse texture infos, including those inside material extensions.
        materials: object = document.get("materials", [])
        pending: list[object] = list(materials) if isinstance(materials, list) else []
        while pending:
            value: object = pending.pop()
            if isinstance(value, dict):
                extensions: object = value.get("extensions")
                if isinstance(extensions, dict):
                    extensions.pop(extension, None)
                    if not extensions:
                        del value["extensions"]
                pending.extend(value.values())
            elif isinstance(value, list):
                pending.extend(value)

    return _edit_glb_json(glb, edit)


def with_root_transform(glb: bytes, matrix: Float64[ndarray, "4 4"]) -> bytes:
    """Place a whole GLB scene by ``matrix``: a new root node carries it and adopts the old scene roots.

    Like ``strip_texture_transform``, the JSON chunk is edited structurally and every binary chunk is kept, so the
    asset's meshes, materials and textures are unchanged; only where the scene sits moves.
    """

    def edit(document: dict) -> None:
        scene: dict = document["scenes"][document.get("scene", 0)]
        column_major: list[float] = matrix.T.ravel().tolist()  # glTF stores matrices column-major
        document["nodes"].append({"name": "placement", "matrix": column_major, "children": scene["nodes"]})
        scene["nodes"] = [len(document["nodes"]) - 1]

    return _edit_glb_json(glb, edit)
