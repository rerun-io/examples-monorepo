"""Shared contracts, aligned-body loader, LBS skinning transfer, and poke-through checks for Round-2 person parts."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rerun as rr
from jaxtyping import Bool, Float32, Int64, UInt8
from PIL import Image
from scipy.spatial import cKDTree  # pyrefly: ignore[missing-module-attribute]
from serde import serde

from simtwin.adapter_form_hoi import FormHoiEpisodeData
from simtwin.person_eval import RenderPart

VISIBLE_PART_NAMES: tuple[str, ...] = ("body_skin", "hair", "top", "trousers", "shoes", "glasses")
ALL_PART_NAMES: tuple[str, ...] = ("body_skin", "body_collision", "hair", "top", "trousers", "shoes", "glasses")


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class PersonPartSpec:
    """Metadata and asset paths for one separate Round-2 person mesh part."""

    part_name: str
    mesh_glb_path: str
    texture_path: str | None
    alpha_path: str | None
    track_rrd_path: str
    num_vertices: int
    num_faces: int
    tex_size: int
    visible_by_default: bool
    mjcf_body_group: str
    material_thickness_mm: float
    material_density_kg_m3: float
    material_friction: float
    poke_through_verts_max: int
    notes: str = ""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class PersonPartsManifest:
    """Combined manifest of all separate Round-2 person parts for an episode."""

    episode_id: str
    num_frames: int
    body_driver: str
    parts: list[PersonPartSpec]
    total_poke_through_verts_max: int
    poke_through_checked_frames: int
    notes: str = ""


@dataclass(frozen=True, slots=True)
class AlignedBodyMid:
    """Loaded Step 1 aligned SOMA-X mid-LOD body track from aligned_body_mid.rrd."""

    verts: Float32[np.ndarray, "t 18056 3"]
    joints: Float32[np.ndarray, "t 77 3"]
    faces: Int64[np.ndarray, "36108 3"]
    uv_st2: Float32[np.ndarray, "36108 3 2"]
    poses: Float32[np.ndarray, "t 77 3"]
    transl: Float32[np.ndarray, "t 3"]


def load_aligned_body_mid(rrd_path: Path) -> AlignedBodyMid:
    """Read aligned SOMA-X mid-LOD vertices, joints, faces, UVs, and refined poses from Step 1 RRD."""
    faces: np.ndarray | None = None
    uv_st2: np.ndarray | None = None
    v_map: dict[int, np.ndarray] = {}
    j_map: dict[int, np.ndarray] = {}
    p_map: dict[int, np.ndarray] = {}
    t_map: dict[int, np.ndarray] = {}

    for chunk in rr.chunk.RrdReader(rrd_path).stream():
        epath = str(chunk.entity_path)
        batch = chunk.to_record_batch()
        if chunk.is_static:
            if epath.endswith("/body_mid/mesh") and "Mesh3D:triangle_indices" in batch.schema.names:
                faces = batch.column("Mesh3D:triangle_indices")[0].values.flatten().to_numpy().reshape(-1, 3).astype(np.int64)
            if epath.endswith("/body_mid/mesh") and "uv_coord_st2" in batch.schema.names:
                uv_st2 = batch.column("uv_coord_st2")[0].values.to_numpy().reshape(-1, 3, 2).astype(np.float32)
            continue
        if "frame_index" not in batch.schema.names:
            continue
        fidx = batch.column("frame_index").to_numpy()
        if epath.endswith("/body_mid/mesh") and "Mesh3D:vertex_positions" in batch.schema.names:
            col = batch.column("Mesh3D:vertex_positions")
            for k, fi in enumerate(fidx):
                v_map[int(fi)] = col[k].values.flatten().to_numpy().reshape(-1, 3).astype(np.float32)
        elif epath.endswith("/joints") and "Points3D:positions" in batch.schema.names:
            col = batch.column("Points3D:positions")
            for k, fi in enumerate(fidx):
                j_map[int(fi)] = col[k].values.flatten().to_numpy().reshape(-1, 3).astype(np.float32)
        elif epath.endswith("/soma_params"):
            for name, target in (("poses", p_map), ("transl", t_map)):
                if name in batch.schema.names:
                    for k, fi in enumerate(fidx):
                        values = batch.column(name)[k].values.to_numpy().astype(np.float32)
                        target[int(fi)] = values.reshape(77, 3) if name == "poses" else values.reshape(3)

    if faces is None or uv_st2 is None or not v_map:
        raise ValueError(f"Incomplete aligned_body_mid.rrd: {rrd_path}")
    ordered = sorted(v_map.keys())
    return AlignedBodyMid(
        verts=np.stack([v_map[i] for i in ordered], axis=0).astype(np.float32),
        joints=np.stack([j_map[i] for i in ordered], axis=0).astype(np.float32),
        faces=faces,
        uv_st2=uv_st2,
        poses=np.stack([p_map[i] for i in ordered], axis=0).astype(np.float32),
        transl=np.stack([t_map[i] for i in ordered], axis=0).astype(np.float32),
    )


def save_part_track_rrd(
    rrd_path: Path,
    ep: FormHoiEpisodeData,
    part_name: str,
    verts_seq: Float32[np.ndarray, "t n_verts 3"],
    faces: Int64[np.ndarray, "n_faces 3"],
    uv_per_face: Float32[np.ndarray, "n_faces 3 2"],
    texture: UInt8[np.ndarray, "h w 3"] | None = None,
) -> None:
    """Save one separate person part mesh track as an optimized Rerun RRD on both timelines."""
    rrd_path.parent.mkdir(parents=True, exist_ok=True)
    raw = rrd_path.with_suffix(".raw.rrd")
    rec = rr.RecordingStream(f"simtwin_part_{part_name}")
    rec.save(raw)
    rec.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    ent = f"person_r2/parts/{part_name}/mesh"
    tri_split = np.arange(faces.size, dtype=np.int64).reshape(-1, 3)
    uv_flat = uv_per_face.reshape(-1, 2).astype(np.float32)
    if texture is not None:
        h, w = texture.shape[:2]
        rec.log(
            ent,
            rr.Mesh3D.from_fields(
                triangle_indices=tri_split,
                vertex_texcoords=uv_flat,
                albedo_texture_buffer=np.ascontiguousarray(texture).tobytes(),
                albedo_texture_format=rr.encodings.ImageFormat(width=w, height=h, color_model="RGB", channel_datatype="U8"),
            ),
            static=True,
        )
    else:
        rec.log(ent, rr.Mesh3D.from_fields(triangle_indices=tri_split, albedo_factor=[140, 140, 140, 255]), static=True)
    # Also store indexed faces + per-face UV so evaluators/re-texturers can load indexed topology cleanly.
    rec.log(
        f"person_r2/parts/{part_name}/topology",
        rr.AnyValues(faces=faces.flatten(), uv_per_face=uv_per_face.flatten()),
        static=True,
    )
    flat_idx = faces.ravel()
    n_frames = len(verts_seq)
    for start in range(0, n_frames, 32):
        sl = slice(start, min(start + 32, n_frames))
        pts = verts_seq[sl][:, flat_idx]
        indexes = [
            rr.TimeColumn("frame_index", sequence=ep.frame_indices[sl]),
            rr.TimeColumn("video_time", duration=ep.times_ns[sl].astype("timedelta64[ns]")),
        ]
        cols = rr.Mesh3D.columns(vertex_positions=pts.reshape(-1, 3)).partition([pts.shape[1]] * len(pts))
        rec.send_columns(ent, indexes=indexes, columns=cols)
    rec.flush()
    rec.disconnect()
    subprocess.run(["rerun", "rrd", "optimize", "--output", str(rrd_path), str(raw)], check=True)
    raw.unlink()


def load_part_render_frames(
    rrd_path: Path,
    part_name: str,
    frames: tuple[int, ...],
    texture_override: Path | None = None,
) -> dict[int, RenderPart]:
    """Load one part's RenderPart geometry and texture for a requested set of frame indices."""
    frame_set = set(frames)
    tri_split: np.ndarray | None = None
    uv_flat: np.ndarray | None = None
    tex: np.ndarray | None = None
    v_map: dict[int, np.ndarray] = {}

    if texture_override is not None and texture_override.is_file():
        with Image.open(texture_override) as im:
            tex = np.asarray(im.convert("RGB"), dtype=np.uint8)

    for chunk in rr.chunk.RrdReader(rrd_path).stream():
        epath = str(chunk.entity_path)
        if not epath.endswith(f"/{part_name}/mesh"):
            continue
        batch = chunk.to_record_batch()
        if chunk.is_static:
            if "Mesh3D:triangle_indices" in batch.schema.names:
                tri_split = batch.column("Mesh3D:triangle_indices")[0].values.flatten().to_numpy().reshape(-1, 3).astype(np.int64)
            if "Mesh3D:vertex_texcoords" in batch.schema.names:
                uv_flat = batch.column("Mesh3D:vertex_texcoords")[0].values.flatten().to_numpy().reshape(-1, 2).astype(np.float32)
            if tex is None and "Mesh3D:albedo_texture_buffer" in batch.schema.names:
                buf = batch.column("Mesh3D:albedo_texture_buffer")[0].values.flatten().to_numpy().astype(np.uint8)
                fmt = batch.column("Mesh3D:albedo_texture_format")[0].values[0].as_py()
                tex = buf.reshape(int(fmt["height"]), int(fmt["width"]), 3)
        else:
            fidx = batch.column("frame_index").to_numpy()
            col = batch.column("Mesh3D:vertex_positions")
            for k, fi in enumerate(fidx):
                fi_int = int(fi)
                if fi_int in frame_set:
                    v_map[fi_int] = col[k].values.flatten().to_numpy().reshape(-1, 3).astype(np.float32)

    if part_name == "body_collision" and tri_split is not None and uv_flat is None:
        uv_flat = np.zeros((tri_split.size, 2), dtype=np.float32)
    if tri_split is None or uv_flat is None:
        raise ValueError(f"Missing static mesh/UV in {rrd_path} for {part_name}")
    if tex is None:
        tex = np.full((16, 16, 3), 140, dtype=np.uint8)
    uv_per_face = uv_flat[tri_split].astype(np.float32)
    return {t: RenderPart(part_name, v_map[t], tri_split, uv_per_face, tex) for t in frames if t in v_map}


def compute_local_frame_skinning(
    part_rest_verts: Float32[np.ndarray, "m 3"],
    body_ref_verts: Float32[np.ndarray, "n 3"],
    body_seq_verts: Float32[np.ndarray, "t n 3"],
    k_neighbors: int = 8,
    min_clearance_m: float = 0.0,
) -> Float32[np.ndarray, "t m 3"]:
    """Transfer smooth rigid+nonrigid motion from a reference body pose to a separate part mesh via local frames.

    For each part vertex, computes inverse-distance weights over the k nearest body vertices in the
    reference frame, estimates a local rigid rotation+translation per frame via weighted Kabsch SVD
    from the local neighborhood (fallback: weighted displacement), and optionally enforces positive
    outward clearance over the nearest body surface.
    """
    tree = cKDTree(body_ref_verts)
    dists, nn_idx = tree.query(part_rest_verts, k=k_neighbors)
    dists = np.maximum(dists, 1e-4).astype(np.float32)
    w = (1.0 / dists) ** 2
    w /= w.sum(axis=1, keepdims=True)
    # Reference centroid & local offset in reference frame.
    ref_nbr = body_ref_verts[nn_idx]  # (m, k, 3)
    ref_cen = (ref_nbr * w[:, :, None]).sum(axis=1)  # (m, 3)
    ref_rel = ref_nbr - ref_cen[:, None, :]  # (m, k, 3)
    part_rel = part_rest_verts - ref_cen  # (m, 3)

    t_count = len(body_seq_verts)
    out = np.empty((t_count, len(part_rest_verts), 3), dtype=np.float32)
    for t in range(t_count):
        cur_nbr = body_seq_verts[t, nn_idx]  # (m, k, 3)
        cur_cen = (cur_nbr * w[:, :, None]).sum(axis=1)  # (m, 3)
        cur_rel = cur_nbr - cur_cen[:, None, :]  # (m, k, 3)
        # Batched 3x3 cross-covariance H = sum_k w_k * ref_rel^T @ cur_rel.
        H = np.einsum("mk,mki,mkj->mij", w, ref_rel, cur_rel)
        U, _, Vt = np.linalg.svd(H)
        R = np.einsum("mji,mkj->mik", Vt, U)  # V @ U^T
        det = np.linalg.det(R)
        fix = det < 0
        if fix.any():
            Vt[fix, -1, :] *= -1.0
            R[fix] = np.einsum("mji,mkj->mik", Vt[fix], U[fix])
        deformed = cur_cen + np.einsum("mij,mj->mi", R, part_rel)
        if min_clearance_m > 0.0:
            # Push any vertex that dipped below min_clearance_m back outward along nearest-body vector.
            nearest_b = cur_nbr[:, 0, :]
            delta = deformed - nearest_b
            dn = np.linalg.norm(delta, axis=1, keepdims=True)
            too_close = (dn[:, 0] < min_clearance_m) & (dn[:, 0] > 1e-6)
            if too_close.any():
                deformed[too_close] = nearest_b[too_close] + delta[too_close] / dn[too_close] * min_clearance_m
        out[t] = deformed.astype(np.float32)
    return out


def count_poke_through_vertices(
    body_verts: Float32[np.ndarray, "n 3"],
    body_normals: Float32[np.ndarray, "n 3"],
    covered_body_mask: Bool[np.ndarray, "n"],
    garment_verts: Float32[np.ndarray, "m 3"],
    margin_m: float = 0.0015,
) -> int:
    """Count covered body vertices whose surface pokes outside the nearest garment surface."""
    if not covered_body_mask.any() or len(garment_verts) == 0:
        return 0
    bv = body_verts[covered_body_mask]
    bn = body_normals[covered_body_mask]
    tree = cKDTree(garment_verts)
    dists, idx = tree.query(bv, k=1)
    # Signed outward distance of body relative to nearest garment vertex: > margin_m means body pokes outside garment.
    signed = ((bv - garment_verts[idx]) * bn).sum(axis=1)
    # Only count vertices genuinely near the garment (< 6 cm away) to avoid unrelated limbs.
    poking = (dists < 0.06) & (signed > margin_m)
    return int(poking.sum())
