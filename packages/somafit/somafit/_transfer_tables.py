"""The transfer tables (``somafit._static_tables``): MANO's model, the barycentric transfers from MANO to the fit level and
from it to the output level, the template skeleton transfers of both levels, and the per-frame skeleton transfer (the
pose inversion's RBF joint regressors and rotation stage), with their exporter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from jaxtyping import Float32, Float64, Int32, Int64
from numpy import ndarray
from soma.fitting.pose_inversion import PoseInversion
from soma.hand import SOMAHandLayer
from torch import Tensor

from somafit._table_layout import NUM_JOINTS, StaticChunkTable, csr_offsets, make_chunks
from somafit.mano import MANO_VERTICES, ManoModel


def _frames_3x4(frames: Float32[ndarray, "j 4 4"]) -> Float32[ndarray, "j 12"]:
    """Pack ``(J, 4, 4)`` SE(3) transforms into 3x4 row-major ``(J, 12)`` float32 (16-byte aligned rows)."""
    return np.ascontiguousarray(frames[:, :3, :4].reshape(len(frames), 12), dtype=np.float32)


def _local_frames(world: Float64[ndarray, "j 4 4"], parents: list[int]) -> Float64[ndarray, "j 4 4"]:
    """Convert world bind transforms to parent-local transforms."""
    local: Float64[ndarray, "j 4 4"] = world.copy()
    for j in range(1, len(world)):
        p: Float64[ndarray, "4 4"] = world[parents[j]]
        inv: Float64[ndarray, "4 4"] = np.eye(4, dtype=np.float64)
        inv[:3, :3] = p[:3, :3].T
        inv[:3, 3] = -p[:3, :3].T @ p[:3, 3]
        local[j] = inv @ world[j]
    return local


@dataclass(frozen=True, slots=True)
class StaticTemplateSkelTables:
    """CSR regressor + ragged rotation stage for template skeleton transfer (mid or XLO)."""

    reg_off: Int32[ndarray, "26"]
    """CSR row offsets over mid vertex IDs."""
    reg_col: Int32[ndarray, "nnz"]
    """CSR column (mid vertex) indices."""
    reg_val: Float32[ndarray, "nnz"]
    """CSR regressor weights."""
    reg_chunks: StaticChunkTable
    """Warp chunks for regressor matvec."""
    rs_nk: int
    """Number of aligned non-end joints (20)."""
    rs_joint: Int32[ndarray, "20"]
    """Global joint indices."""
    rs_seg_off: Int32[ndarray, "21"]
    """CSR offsets per joint."""
    rs_vid: Int32[ndarray, "s"]
    """Mid vertex indices."""
    rs_centered: Float32[ndarray, "s 3"]
    """Template-centered offsets."""
    rs_chunks: StaticChunkTable
    """Warp chunks for rotation stage covariance."""


@dataclass(frozen=True, slots=True)
class _RotationStage:
    """A skeleton transfer's ragged rotation stage (py-soma-x's warp stage 1): the skinned vertices of each aligned joint."""

    joint: Int32[ndarray, "nk"]
    """The aligned (non-end) joints."""
    seg_off: Int32[ndarray, "nk1"]
    """CSR offsets of each joint's vertices."""
    vid: Int32[ndarray, "s"]
    """The vertices, renumbered into the kernels' mid vertex order."""
    centered: Float32[ndarray, "s 3"]
    """The template's centred offsets of the vertices."""


def _rotation_stage(st: Any, mid_of_raw: Int64[ndarray, "r"]) -> _RotationStage:
    """The rotation stage of skeleton transfer ``st``, its vertex ids mapped through ``mid_of_raw``."""
    raw_vids: Int64[ndarray, "s"] = st._warp_stage1_skinned_vids_flat.detach().cpu().numpy().astype(np.int64)
    return _RotationStage(
        joint=st._warp_stage1_joint_indices.detach().cpu().numpy().astype(np.int32),
        seg_off=csr_offsets(st._warp_stage1_counts.detach().cpu().numpy().astype(np.int32)),
        vid=mid_of_raw[raw_vids].astype(np.int32),
        centered=st._warp_stage1_skinned_orig_centered.detach().cpu().numpy().astype(np.float32),
    )


def _extract_template_skel(
    st: Any,
    perm_new_of_old: Int64[ndarray, "v"],
    mid_to_low: Int64[ndarray, "l"] | None,
) -> StaticTemplateSkelTables:
    """Extract CSR joint regressor and ragged rotation stage for mid or low->mid template transfer."""
    v_skel: int = int(st.bind_shape.shape[0])
    dense: Float32[ndarray, "25 v"] = np.zeros((NUM_JOINTS, v_skel), dtype=np.float32)
    for j, rbf in enumerate(st.joint_pos_regressors):
        if rbf is None:
            continue
        query: Tensor = st.bind_world_transforms[j, :3, 3].to(dtype=rbf.dtype)
        w: Tensor = rbf.get_basis_weights(query)
        cols_t: Tensor = torch.where(st.regressor_mask[:, j])[0]
        dense[j, cols_t.cpu().numpy()] = w.detach().cpu().numpy().astype(np.float32)

    if mid_to_low is None:
        # mid LOD: permute columns into renumbered mid vertex space
        inv_perm: Int64[ndarray, "v"] = np.empty_like(perm_new_of_old)
        inv_perm[perm_new_of_old] = np.arange(len(perm_new_of_old), dtype=np.int64)
        dense = dense[:, inv_perm]

    cols_l: list[ndarray] = []
    vals_l: list[ndarray] = []
    cnts_l: list[int] = []
    for j in range(NUM_JOINTS):
        nz: ndarray = np.nonzero(dense[j])[0]
        cols_l.append(nz.astype(np.int32) if mid_to_low is None else mid_to_low[nz].astype(np.int32))
        vals_l.append(dense[j, nz].astype(np.float32))
        cnts_l.append(len(nz))
    reg_off: Int32[ndarray, "26"] = csr_offsets(np.array(cnts_l, dtype=np.int32))
    reg_col: Int32[ndarray, "nnz"] = np.concatenate(cols_l).astype(np.int32)
    reg_val: Float32[ndarray, "nnz"] = np.concatenate(vals_l).astype(np.float32)

    rs: _RotationStage = _rotation_stage(st, perm_new_of_old if mid_to_low is None else mid_to_low)

    return StaticTemplateSkelTables(
        reg_off=np.ascontiguousarray(reg_off),
        reg_col=np.ascontiguousarray(reg_col),
        reg_val=np.ascontiguousarray(reg_val),
        reg_chunks=make_chunks(reg_off),
        rs_nk=int(len(rs.joint)),
        rs_joint=np.ascontiguousarray(rs.joint),
        rs_seg_off=np.ascontiguousarray(rs.seg_off),
        rs_vid=np.ascontiguousarray(rs.vid),
        rs_centered=np.ascontiguousarray(rs.centered),
        rs_chunks=make_chunks(rs.seg_off),
    )


@dataclass(frozen=True, slots=True)
class TransferTables:
    """MANO's model and the transfers from its mesh to SOMA-X's levels and skeleton (the fit-level vertices renumbered by
    bone set)."""

    mano_v_template: Float32[ndarray, "778 3"]
    """MANO template vertices."""
    mano_shapedirs: Float32[ndarray, "778 3 10"]
    """MANO shape blendshapes (with optional left fix applied)."""
    mano_J_regressor: Float32[ndarray, "16 778"]
    """MANO J_regressor (row 0: the wrist)."""
    mano_posedirs_t: Float32[ndarray, "135 2334"]
    """MANO pose blend shapes, feature-major so the kernels read them coalesced."""
    mano_weights: Float32[ndarray, "778 16"]
    """MANO skinning weights."""
    mano_tri: Int32[ndarray, "V 3"]
    """MANO triangle vertex indices per renumbered mid vertex."""
    mano_bary: Float32[ndarray, "V 4"]
    """Barycentric coords for MANO -> renumbered mid."""
    xlo_tri: Int32[ndarray, "X 3"]
    """Renumbered mid triangle indices per XLO vertex."""
    xlo_bary: Float32[ndarray, "X 4"]
    """Barycentric coords for mid -> XLO."""
    mid_tmpl: StaticTemplateSkelTables
    """Template skeleton transfer tables for mid LOD."""
    xlo_tmpl: StaticTemplateSkelTables
    """Template skeleton transfer tables for XLO LOD (remapped into mid vertices)."""
    tmpl_bind: Float32[ndarray, "25 12"]
    """3x4 row-major template bind world frames."""
    tmpl_local: Float32[ndarray, "25 12"]
    """3x4 row-major template bind local frames."""
    rbf_off: Int32[ndarray, "26"]
    """CSR offsets of control vertices per joint."""
    rbf_col: Int32[ndarray, "nr"]
    """Renumbered mid vertex IDs per joint."""
    rbf_nnz: int
    """Total RBF regressor nonzeros across 25 joints."""
    rbf_chunks: StaticChunkTable
    """Warp chunks for per-frame RBF regression."""
    rbf_A_off: Int32[ndarray, "26"]
    """Float offsets of padded 32x32-tiled null-space systems."""
    rbf_A_size: int
    """Total float scratch size for all 25 tiled RBF matrices."""
    rs_nk: int
    """Number of aligned non-end joints in inversion rotation stage (20)."""
    rs_joint: Int32[ndarray, "20"]
    """Global joint indices."""
    rs_seg_off: Int32[ndarray, "21"]
    """CSR offsets per joint."""
    rs_vid: Int32[ndarray, "s"]
    """Renumbered mid vertex indices."""
    rs_chunks: StaticChunkTable
    """Warp chunks for inversion rotation stage."""


def transfer_tables(
    fit_layer: SOMAHandLayer,
    xlo: SOMAHandLayer,
    inversion: PoseInversion,
    mano: ManoModel,
    perm: Int64[ndarray, "v"],
    new_of_old: Int64[ndarray, "v"],
    parents: list[int],
) -> TransferTables:
    """The transfer tables of py-soma-x's layers at the fit level (``fit_layer``, its ``inversion``) and the output level
    (``xlo``), fit-level vertex ``v`` renumbered to ``new_of_old[v]`` (``perm``: the inverse)."""
    # MANO + barycentric transfers (remapped into renumbered mid space)
    id_model = fit_layer.identity_model
    mano_posedirs_t: Float32[ndarray, "135 2334"] = np.ascontiguousarray(mano.posedirs.reshape(MANO_VERTICES * 3, -1).T)

    m2m_interp = id_model._to_soma_interp
    m2m_faces: Int64[ndarray, "v"] = m2m_interp.face_ids.detach().cpu().numpy().astype(np.int64)
    m2m_tri_raw: Int32[ndarray, "v 3"] = m2m_interp.F_src_torch.detach().cpu().numpy()[m2m_faces].astype(np.int32)
    m2m_bary_raw: Float32[ndarray, "v 4"] = m2m_interp.bary_coords.detach().cpu().numpy().astype(np.float32)
    mano_tri_np: Int32[ndarray, "v 3"] = np.ascontiguousarray(m2m_tri_raw[perm], dtype=np.int32)
    mano_bary_np: Float32[ndarray, "v 4"] = np.ascontiguousarray(m2m_bary_raw[perm], dtype=np.float32)

    m2x_interp = xlo.identity_lod_transfer
    assert m2x_interp is not None, "py-soma-x sets it at the XLO level"
    m2x_faces: Int64[ndarray, "x"] = m2x_interp.face_ids.detach().cpu().numpy().astype(np.int64)
    m2x_tri_raw: Int64[ndarray, "x 3"] = m2x_interp.F_src_torch.detach().cpu().numpy()[m2x_faces].astype(np.int64)
    xlo_tri_np: Int32[ndarray, "x 3"] = new_of_old[m2x_tri_raw].astype(np.int32)
    xlo_bary_np: Float32[ndarray, "x 4"] = m2x_interp.bary_coords.detach().cpu().numpy().astype(np.float32)

    assert xlo.xlo_skeleton_mid_to_low is not None, "py-soma-x sets it at the XLO level"
    mid_to_low_raw: Int64[ndarray, "l"] = xlo.xlo_skeleton_mid_to_low.detach().cpu().numpy().astype(np.int64)
    mid_to_low_ren: Int64[ndarray, "l"] = new_of_old[mid_to_low_raw]

    # Template bind world & local frames (3x4 row-major)
    tmpl_world_f64: Float64[ndarray, "25 4 4"] = fit_layer.skeleton_transfer.bind_world_transforms.detach().cpu().numpy().astype(np.float64)
    tmpl_bind_np: Float32[ndarray, "25 12"] = _frames_3x4(tmpl_world_f64.astype(np.float32))
    tmpl_local_np: Float32[ndarray, "25 12"] = _frames_3x4(_local_frames(tmpl_world_f64, parents).astype(np.float32))

    mid_tmpl: StaticTemplateSkelTables = _extract_template_skel(fit_layer.skeleton_transfer, new_of_old, None)
    xlo_tmpl: StaticTemplateSkelTables = _extract_template_skel(xlo.skeleton_transfer, new_of_old, mid_to_low_ren)

    # Inversion RBF CSR + 32x32 tiled null-space offsets + inversion rotation stage
    inv_st = inversion._skel_transfer
    assert inv_st is not None
    reg_mask_np: ndarray = inv_st.regressor_mask.detach().cpu().numpy()[perm]
    rbf_off_np: Int32[ndarray, "26"] = csr_offsets(reg_mask_np.sum(axis=0).astype(np.int32))
    rbf_col_np: Int32[ndarray, "nnz"] = np.concatenate([np.nonzero(reg_mask_np[:, j])[0] for j in range(NUM_JOINTS)]).astype(np.int32)
    padded_tiles: Int64[ndarray, "25"] = 32 * ((np.diff(rbf_off_np).astype(np.int64) - 4 + 31) // 32)
    rbf_A_off_np: Int32[ndarray, "26"] = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(padded_tiles * padded_tiles)]).astype(np.int32)
    rbf_A_size: int = int(rbf_A_off_np[-1])

    inv_rs: _RotationStage = _rotation_stage(inv_st, new_of_old)

    return TransferTables(
        mano_v_template=np.ascontiguousarray(mano.v_template),
        mano_shapedirs=np.ascontiguousarray(mano.shapedirs),
        mano_J_regressor=np.ascontiguousarray(mano.J_regressor),
        mano_posedirs_t=np.ascontiguousarray(mano_posedirs_t),
        mano_weights=np.ascontiguousarray(mano.weights),
        mano_tri=np.ascontiguousarray(mano_tri_np),
        mano_bary=np.ascontiguousarray(mano_bary_np),
        xlo_tri=np.ascontiguousarray(xlo_tri_np),
        xlo_bary=np.ascontiguousarray(xlo_bary_np),
        mid_tmpl=mid_tmpl,
        xlo_tmpl=xlo_tmpl,
        tmpl_bind=np.ascontiguousarray(tmpl_bind_np),
        tmpl_local=np.ascontiguousarray(tmpl_local_np),
        rbf_off=np.ascontiguousarray(rbf_off_np),
        rbf_col=np.ascontiguousarray(rbf_col_np),
        rbf_nnz=int(rbf_off_np[-1]),
        rbf_chunks=make_chunks(rbf_off_np),
        rbf_A_off=np.ascontiguousarray(rbf_A_off_np),
        rbf_A_size=rbf_A_size,
        rs_nk=int(len(inv_rs.joint)),
        rs_joint=np.ascontiguousarray(inv_rs.joint),
        rs_seg_off=np.ascontiguousarray(inv_rs.seg_off),
        rs_vid=np.ascontiguousarray(inv_rs.vid),
        rs_chunks=make_chunks(inv_rs.seg_off),
    )
