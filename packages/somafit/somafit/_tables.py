"""One-time extraction of identity-independent tables from py-soma-x's SOMAHandLayer into named C-contiguous numpy arrays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import torch
from jaxtyping import Bool, Float32, Float64, Int32, Int64, UInt32
from numpy import ndarray
from pxr import Usd
from soma.fitting.pose_inversion import PoseInversion
from soma.hand import SOMAHandLayer
from torch import Tensor

from somafit import _somafit_mojo
from somafit.mano import MANO_VERTICES, ManoModel, Side

Lod = Literal["mid", "low", "xlo"]
TorchDevice = Literal["cpu", "cuda"]

FIT_LOD: Final[Lod] = "mid"
LOD: Final[Lod] = "xlo"
NUM_JOINTS: int = 25
CHUNK_SIZE: int = 128

_USD_STAGES: Usd.StageCache = Usd.StageCache()


def csr_offsets(counts: Int32[ndarray, "s"] | Int64[ndarray, "s"]) -> Int32[ndarray, "s1"]:
    return np.concatenate([np.zeros(1, dtype=np.int32), np.cumsum(counts, dtype=np.int32)]).astype(np.int32)


def chunk_segments(offsets: Int32[ndarray, "s1"], size: int = CHUNK_SIZE) -> tuple[Int32[ndarray, "c"], Int32[ndarray, "c"], Int32[ndarray, "c"]]:
    seg: list[int] = []
    start: list[int] = []
    length: list[int] = []
    for s in range(len(offsets) - 1):
        s0, s1 = int(offsets[s]), int(offsets[s + 1])
        for b in range(s0, s1, size):
            seg.append(s)
            start.append(b)
            length.append(min(size, s1 - b))
    return np.array(seg, dtype=np.int32), np.array(start, dtype=np.int32), np.array(length, dtype=np.int32)


def _compact_nonzero(
    weights: Float32[ndarray, "v k"], indices: Int32[ndarray, "v k"], width: int, source: str
) -> tuple[Int32[ndarray, "v"], Int32[ndarray, "v w"], Float32[ndarray, "v w"]]:
    keep: Bool[ndarray, "v k"] = weights > 0.0
    counts: Int32[ndarray, "v"] = keep.sum(axis=1).astype(np.int32)
    if int(counts.max(initial=0)) > width:
        raise ValueError(f"{source}: a vertex has {int(counts.max())} positive skin weights, the tables hold {width}")
    order: Int64[ndarray, "v w"] = np.argsort(~keep, axis=1, kind="stable")[:, :width]
    used: Bool[ndarray, "v w"] = np.arange(width) < counts[:, None]
    ci: Int32[ndarray, "v w"] = np.where(used, np.take_along_axis(indices, order, axis=1), 0).astype(np.int32)
    cw: Float32[ndarray, "v w"] = np.where(used, np.take_along_axis(weights, order, axis=1), 0.0).astype(np.float32)
    return counts, ci, cw


def _build_sparse_chol_pattern(
    blk_j: Int32[ndarray, "nb"], blk_k: Int32[ndarray, "nb"], blk_off: Int32[ndarray, "nb1"]
) -> tuple[int, dict[str, ndarray]]:
    """Symbolic 3x3 block Cholesky in children-first order (p = 24 - j -> 139 lower blocks)."""
    adj: list[set[int]] = [{p} for p in range(NUM_JOINTS)]
    for bk in range(len(blk_j)):
        if blk_off[bk] != blk_off[bk + 1]:
            pi, pj = 24 - int(blk_j[bk]), 24 - int(blk_k[bk])
            adj[min(pi, pj)].add(max(pi, pj))
    cols: list[list[int]] = []
    for pk in range(NUM_JOINTS):
        below: list[int] = sorted(r for r in adj[pk] if r > pk)
        cols.append(below)
        for i, ra in enumerate(below):
            for rb in below[i + 1 :]:
                adj[ra].add(rb)
    slot_mat: Int32[ndarray, "25 25"] = np.full((NUM_JOINTS, NUM_JOINTS), -1, dtype=np.int32)
    diag_slot: Int32[ndarray, "25"] = np.zeros(NUM_JOINTS, dtype=np.int32)
    block_rc: list[tuple[int, int]] = []
    for pj in range(NUM_JOINTS):
        slot_mat[pj, pj] = diag_slot[pj] = len(block_rc)
        block_rc.append((pj, pj))
        for pi in cols[pj]:
            slot_mat[pi, pj] = len(block_rc)
            block_rc.append((pi, pj))
    col_rows = [pi for pj in range(NUM_JOINTS) for pi in cols[pj]]
    col_slots = [int(slot_mat[pi, pj]) for pj in range(NUM_JOINTS) for pi in cols[pj]]
    pair_entries = [
        [(int(slot_mat[pi, pk]), int(slot_mat[pj, pk])) for pk in range(pj) if slot_mat[pi, pk] >= 0 and slot_mat[pj, pk] >= 0] for pi, pj in block_rc
    ]
    b2s: Int32[ndarray, "nb"] = np.full(len(blk_j), -1, dtype=np.int32)
    for bk in range(len(blk_j)):
        if blk_off[bk] != blk_off[bk + 1]:
            pi, pj = 24 - int(blk_j[bk]), 24 - int(blk_k[bk])
            b2s[bk] = int(slot_mat[max(pi, pj), min(pi, pj)])
    return len(block_rc), {
        "chol_diag_slot": diag_slot,
        "chol_col_off": csr_offsets(np.array([len(c) for c in cols], dtype=np.int32)),
        "chol_col_rows": np.array(col_rows, dtype=np.int32),
        "chol_col_slots": np.array(col_slots, dtype=np.int32),
        "chol_pair_off": csr_offsets(np.array([len(p) for p in pair_entries], dtype=np.int32)),
        "chol_pair_a": np.array([a for p in pair_entries for a, _ in p], dtype=np.int32),
        "chol_pair_b": np.array([b for p in pair_entries for _, b in p], dtype=np.int32),
        "blk_to_chol_slot": b2s,
    }


def _extract_template_skel(
    st: Any, new_of_old: Int64[ndarray, "v"], mid_to_low: Int64[ndarray, "l"] | None, prefix: str
) -> tuple[dict[str, ndarray], dict[str, int]]:
    v_skel: int = int(st.bind_shape.shape[0])
    dense: Float32[ndarray, "25 v"] = np.zeros((NUM_JOINTS, v_skel), dtype=np.float32)
    for j, rbf in enumerate(st.joint_pos_regressors):
        if rbf is None:
            continue
        w: Tensor = rbf.get_basis_weights(st.bind_world_transforms[j, :3, 3].to(dtype=rbf.dtype))
        dense[j, torch.where(st.regressor_mask[:, j])[0].cpu().numpy()] = w.detach().cpu().numpy().astype(np.float32)
    if mid_to_low is None:
        inv_p: Int64[ndarray, "v"] = np.empty_like(new_of_old)
        inv_p[new_of_old] = np.arange(len(new_of_old), dtype=np.int64)
        dense = dense[:, inv_p]
    cols_l, vals_l, cnts_l = [], [], []
    for j in range(NUM_JOINTS):
        nz = np.nonzero(dense[j])[0]
        cols_l.append(nz.astype(np.int32) if mid_to_low is None else mid_to_low[nz].astype(np.int32))
        vals_l.append(dense[j, nz].astype(np.float32))
        cnts_l.append(len(nz))
    reg_off = csr_offsets(np.array(cnts_l, dtype=np.int32))
    reg_seg, reg_st, reg_ln = chunk_segments(reg_off)
    vid_map = new_of_old if mid_to_low is None else mid_to_low
    rs_joint = st._warp_stage1_joint_indices.detach().cpu().numpy().astype(np.int32)
    rs_off = csr_offsets(st._warp_stage1_counts.detach().cpu().numpy().astype(np.int32))
    rs_vid = vid_map[st._warp_stage1_skinned_vids_flat.detach().cpu().numpy().astype(np.int64)].astype(np.int32)
    rs_cent = st._warp_stage1_skinned_orig_centered.detach().cpu().numpy().astype(np.float32)
    rs_seg, rs_st, rs_ln = chunk_segments(rs_off)
    bufs = {
        f"{prefix}_reg_col": np.concatenate(cols_l).astype(np.int32),
        f"{prefix}_reg_val": np.concatenate(vals_l).astype(np.float32),
        f"{prefix}_reg_c_seg": reg_seg,
        f"{prefix}_reg_c_start": reg_st,
        f"{prefix}_reg_c_len": reg_ln,
        f"{prefix}_rs_joint": rs_joint,
        f"{prefix}_rs_seg_off": rs_off,
        f"{prefix}_rs_vid": rs_vid,
        f"{prefix}_rs_centered": rs_cent,
        f"{prefix}_rs_c_seg": rs_seg,
        f"{prefix}_rs_c_start": rs_st,
        f"{prefix}_rs_c_len": rs_ln,
    }
    return bufs, {f"{prefix}_reg_nc": len(reg_seg), f"{prefix}_rs_nk": len(rs_joint), f"{prefix}_rs_nc": len(rs_seg)}


@dataclass(frozen=True, slots=True)
class StaticHandTables:
    faces: UInt32[ndarray, "f 3"]
    parents: Int64[ndarray, "25"]
    joint_names: tuple[str, ...]
    V: int
    X: int
    rbf_nnz: int
    buffers: dict[str, ndarray]
    counts: dict[str, int]


@dataclass(frozen=True, slots=True)
class CompiledDims:
    num_joints: int
    mid_verts: int
    xlo_verts: int
    kept_verts: int
    mano_verts: int
    mano_joints: int
    mano_pose_features: int
    num_betas: int
    lbs_k: int
    refit_k: int
    refit_levels: int
    refit_level_joints: int
    rbf_max_n: int
    npair_max: int
    out_width: int

    @classmethod
    def native(cls) -> CompiledDims:
        return cls(**_somafit_mojo.compiled_dims())


def check_tables(tables: StaticHandTables, dims: CompiledDims, *, soma_source: str, mano_source: str) -> None:
    b, c = tables.buffers, tables.counts
    lvl_j: Int32[ndarray, "l"] = np.diff(b["lvl_joint_off"])
    ctrls: Int32[ndarray, "j"] = np.diff(b["rbf_off"])
    soma_checks: tuple[tuple[bool, str], ...] = (
        (len(tables.parents) == dims.num_joints, f"{len(tables.parents)} joints, not {dims.num_joints}"),
        (dims.mid_verts == tables.V, f"{tables.V} {FIT_LOD} vertices, not {dims.mid_verts}"),
        (dims.xlo_verts == tables.X, f"{tables.X} {LOD} vertices, not {dims.xlo_verts}"),
        (len(b["kept_vids"]) == dims.kept_verts, f"{len(b['kept_vids'])} kept {FIT_LOD} vertices, not {dims.kept_verts}"),
        (
            b["l8i"].shape[0] == dims.lbs_k and b["x_lbs_idx"].shape == (tables.X, dims.lbs_k),
            f"top skinning of {b['l8i'].shape[0]} and {b['x_lbs_idx'].shape[1]} bones per vertex, not {dims.lbs_k}",
        ),
        (
            b["row_subw"].shape[0] == dims.refit_k and b["row_nonw"].shape[0] == dims.refit_k,
            f"{b['row_subw'].shape[0]} refit weights per row, not {dims.refit_k}",
        ),
        (
            len(lvl_j) == dims.refit_levels and int(lvl_j.max(initial=0)) <= dims.refit_level_joints,
            f"refit levels of {lvl_j.tolist()} joints, not {dims.refit_levels} levels of at most {dims.refit_level_joints}",
        ),
        (
            len(ctrls) == dims.num_joints and bool(((ctrls > 4) & (ctrls <= dims.rbf_max_n)).all()),
            f"RBF control vertices per joint {ctrls.tolist()}, each must be in 5..{dims.rbf_max_n}",
        ),
        (c["npairs"] <= dims.npair_max, f"{c['npairs']} co-occurring bone pairs, more than {dims.npair_max}"),
        (
            int(b["xlo_tri"].max(initial=0)) < tables.V and int(b["mano_tri"].max(initial=0)) < dims.mano_verts,
            f"mesh transfers index past the {FIT_LOD} level or MANO's {dims.mano_verts} vertices",
        ),
    )
    soma: list[str] = [message for fits, message in soma_checks if not fits]
    mano_expected = (
        ("v_template", b["mano_v_template"], (dims.mano_verts, 3)),
        ("shapedirs", b["mano_shapedirs"], (dims.mano_verts, 3, dims.num_betas)),
        ("J_regressor", b["mano_J_regressor"], (dims.mano_joints, dims.mano_verts)),
        ("posedirs", b["mano_posedirs_t"], (dims.mano_pose_features, dims.mano_verts * 3)),
        ("weights", b["mano_weights"], (dims.mano_verts, dims.mano_joints)),
    )
    mano_err = [f"{n} has shape {a.shape}, not {s}" for n, a, s in mano_expected if a.shape != s]
    for src, probs in ((soma_source, soma), (mano_source, mano_err)):
        if probs:
            raise ValueError(f"{src}: does not fit somafit's compiled kernels: {'; '.join(probs)}")


def soma_layers(
    side: Side, *, mano_model: Path, soma_assets: Path, fix_left_shapedirs: bool, device: TorchDevice
) -> tuple[SOMAHandLayer, SOMAHandLayer]:
    settings: dict[str, object] = {
        "data_root": str(soma_assets),
        "hand_type": side,
        "device": device,
        "identity_model_type": "mano",
        "identity_model_kwargs": {"model_path": str(mano_model)},
        "correctives_model_path": None,
    }
    with Usd.StageCacheContext(_USD_STAGES):
        fit_layer: SOMAHandLayer = SOMAHandLayer(**settings, lod=FIT_LOD).to(device)  # type: ignore[arg-type]
        xlo: SOMAHandLayer = SOMAHandLayer(**settings, lod=LOD).to(device)  # type: ignore[arg-type]
    if fix_left_shapedirs and side == "left":
        for layer in (fit_layer, xlo):
            sd = layer.identity_model._shapedirs
            assert isinstance(sd, Tensor)
            sd[:, 0, :] *= -1.0
    return fit_layer, xlo


def build_static_tables(side: Side, *, mano: ManoModel, mano_model: Path, soma_assets: Path, fix_left_shapedirs: bool) -> StaticHandTables:
    fit_layer, xlo = soma_layers(side, mano_model=mano_model, soma_assets=soma_assets, fix_left_shapedirs=fix_left_shapedirs, device="cpu")
    inv: PoseInversion = PoseInversion(fit_layer, low_lod=False)
    with torch.no_grad():
        inv.prepare_identity(torch.zeros((1, 10), dtype=torch.float32))
    parents_np: Int64[ndarray, "25"] = np.asarray(torch.as_tensor(xlo.joint_parent_ids).cpu().tolist(), dtype=np.int64)
    parents: list[int] = parents_np.tolist()
    if parents != _somafit_mojo.hand_parents():
        raise ValueError(f"{soma_assets}: SOMA-X's {side} hand tree {parents} is not the kernels' {_somafit_mojo.hand_parents()}")

    W_raw: Float32[ndarray, "v 25"] = fit_layer.skinning_weights.detach().cpu().numpy().astype(np.float32)
    l8_bw_raw: Float32[ndarray, "v 8"] = fit_layer.batched_skinning.get_bone_weights().detach().cpu().numpy().astype(np.float32)
    l8_bi_t = fit_layer.batched_skinning.get_bone_indices()
    assert l8_bi_t is not None
    l8_bi_raw: Int32[ndarray, "v 8"] = l8_bi_t.detach().cpu().numpy().astype(np.int32)
    V: int = len(W_raw)
    perm: Int64[ndarray, "v"] = np.lexsort(
        [np.arange(V, dtype=np.int64), *[l8_bi_raw[:, s] * (l8_bw_raw[:, s] > 0.0) for s in range(7, -1, -1)]]
    ).astype(np.int64)
    new_of_old: Int64[ndarray, "v"] = np.empty(V, dtype=np.int64)
    new_of_old[perm] = np.arange(V, dtype=np.int64)
    W_np, l8_bw, l8_bi = W_raw[perm], l8_bw_raw[perm], l8_bi_raw[perm]
    soma_src = f"{soma_assets} ({side} hand)"

    # Skinning tables
    dn, di_r, dw_r = _compact_nonzero(W_np, np.broadcast_to(np.arange(NUM_JOINTS, dtype=np.int32), W_np.shape), 10, f"{soma_src} mid")
    l8n, l8i_r, l8w_r = _compact_nonzero(l8_bw, l8_bi, 8, f"{soma_src} mid")
    bw_nz = [np.nonzero(W_np[:, j])[0] for j in range(NUM_JOINTS)]
    bw_off = csr_offsets(np.array([len(z) for z in bw_nz], dtype=np.int32))
    bw_seg, bw_st, bw_ln = chunk_segments(bw_off)
    x_bi_t = xlo.batched_skinning.get_bone_indices()
    assert x_bi_t is not None
    x_n, x_bi, x_bw = _compact_nonzero(
        xlo.batched_skinning.get_bone_weights().detach().cpu().numpy().astype(np.float32),
        x_bi_t.detach().cpu().numpy().astype(np.int32),
        8,
        f"{soma_src} xlo",
    )
    kept = np.ones(V, dtype=bool)
    if fit_layer.excluded_vert_ids is not None:
        kept[new_of_old[fit_layer.excluded_vert_ids.detach().cpu().numpy().astype(np.int64)]] = False

    # Transfers
    m2m = fit_layer.identity_model._to_soma_interp
    m2x = xlo.identity_lod_transfer
    assert m2x is not None and xlo.xlo_skeleton_mid_to_low is not None
    mano_tri = m2m.F_src_torch.detach().cpu().numpy()[m2m.face_ids.detach().cpu().numpy().astype(np.int64)].astype(np.int32)[perm]
    mano_bary = m2m.bary_coords.detach().cpu().numpy().astype(np.float32)[perm]
    xlo_tri = new_of_old[m2x.F_src_torch.detach().cpu().numpy()[m2x.face_ids.detach().cpu().numpy().astype(np.int64)].astype(np.int64)].astype(
        np.int32
    )
    xlo_bary = m2x.bary_coords.detach().cpu().numpy().astype(np.float32)
    mid_to_low = new_of_old[xlo.xlo_skeleton_mid_to_low.detach().cpu().numpy().astype(np.int64)]
    tw: Float64[ndarray, "25 4 4"] = fit_layer.skeleton_transfer.bind_world_transforms.detach().cpu().numpy().astype(np.float64)
    tl = tw.copy()
    for j in range(1, NUM_JOINTS):
        p = tw[parents[j]]
        inv_p = np.eye(4, dtype=np.float64)
        inv_p[:3, :3], inv_p[:3, 3] = p[:3, :3].T, -p[:3, :3].T @ p[:3, 3]
        tl[j] = inv_p @ tw[j]
    mt_bufs, mt_cnts = _extract_template_skel(fit_layer.skeleton_transfer, new_of_old, None, "m")
    xt_bufs, xt_cnts = _extract_template_skel(xlo.skeleton_transfer, new_of_old, mid_to_low, "x")
    inv_st = inv._skel_transfer
    assert inv_st is not None
    reg_mask = inv_st.regressor_mask.detach().cpu().numpy()[perm]
    rbf_off = csr_offsets(reg_mask.sum(axis=0).astype(np.int32))
    rbf_col = np.concatenate([np.nonzero(reg_mask[:, j])[0] for j in range(NUM_JOINTS)]).astype(np.int32)
    rbf_seg, rbf_st, rbf_ln = chunk_segments(rbf_off)
    rs_joint = inv_st._warp_stage1_joint_indices.detach().cpu().numpy().astype(np.int32)
    rs_off = csr_offsets(inv_st._warp_stage1_counts.detach().cpu().numpy().astype(np.int32))
    rs_vid = new_of_old[inv_st._warp_stage1_skinned_vids_flat.detach().cpu().numpy().astype(np.int64)].astype(np.int32)
    rs_seg, rs_st, rs_ln = chunk_segments(rs_off)

    # Refit + root + GN pairs + sparse Cholesky
    cache = inv._cache
    assert cache is not None
    all_ld: list[dict[str, Any]] = [ld for ld in cache["all_level_data"] if ld is not None]
    lvl_joints = np.concatenate([ld["joint_indices"].cpu().numpy() for ld in all_ld]).astype(np.int32)
    lvl_joff = csr_offsets(np.array([len(ld["joint_list"]) for ld in all_ld], dtype=np.int32))
    lvl_jrow = csr_offsets(np.concatenate([ld["counts"].cpu().numpy() for ld in all_ld]).astype(np.int32))
    rc_seg, rc_st, rc_ln = chunk_segments(lvl_jrow)
    lvl_coff = csr_offsets(np.bincount(np.searchsorted(lvl_joff, rc_seg, side="right") - 1, minlength=len(all_ld)).astype(np.int32))
    raw_vids = new_of_old[np.concatenate([ld["arm_vids_cat"].cpu().numpy() for ld in all_ld]).astype(np.int64)].astype(np.int32)
    order = np.arange(len(raw_vids), dtype=np.int64)
    for g in range(len(lvl_jrow) - 1):
        r0, r1 = int(lvl_jrow[g]) + 2, int(lvl_jrow[g + 1])
        if r1 > r0:
            order[r0:r1] = r0 + np.argsort(raw_vids[r0:r1], kind="stable")
    jc0 = cache["joint_cache"][0]
    r0_sw, r0_si = jc0["sub_bone_weights"].detach().cpu().numpy().astype(np.float32), jc0["sub_bone_indices"].detach().cpu().numpy().astype(np.int32)
    r0_v = new_of_old[jc0["arm_vids"].detach().cpu().numpy().astype(np.int64)].astype(np.int32)
    r5_hits = [np.nonzero((r0_si == j) & (r0_sw != 0.0)) for j in range(NUM_JOINTS)]
    r5_off = csr_offsets(np.array([len(r) for r, _ in r5_hits], dtype=np.int32))

    anc: list[list[int]] = []
    for j in range(NUM_JOINTS):
        ch, cur = [j], j
        while parents[cur] != cur:
            cur = parents[cur]
            ch.append(cur)
        anc.append(ch)
    sub = [[k for k in range(NUM_JOINTS) if j in anc[k]] for j in range(NUM_JOINTS)]
    pairs = sorted({(int(x), int(y)) for v in range(V) for x in di_r[v, : dn[v]] for y in di_r[v, : dn[v]] if x <= y})
    pair_both = [np.nonzero((W_np[:, x] > 0.0) & (W_np[:, y] > 0.0))[0] for x, y in pairs]
    inc: list[list[tuple[int, int]]] = [[] for _ in range(NUM_JOINTS)]
    for pi, (x, y) in enumerate(pairs):
        if x == y:
            inc[x].append((pi, 2))
        else:
            inc[x].append((pi, 0))
            inc[y].append((pi, 1))
    blocks = [(j, k) for j in range(NUM_JOINTS) for k in range(j, NUM_JOINTS)]
    blk_lists: dict[tuple[int, int], list[tuple[int, int]]] = {b: [] for b in blocks}
    for pi, (x, y) in enumerate(pairs):
        for a, b, o in ((x, y, 0), (y, x, 1)) if x != y else ((x, y, 0),):
            for j in anc[a]:
                for k in anc[b]:
                    if j <= k:
                        blk_lists[(j, k)].append((pi, o))
    sub_w = np.stack([W_np[:, sub[j]].astype(np.float64).sum(axis=1) for j in range(NUM_JOINTS)])
    blk_j = np.array([j for j, _ in blocks], dtype=np.int32)
    blk_k = np.array([k for _, k in blocks], dtype=np.int32)
    blk_off = csr_offsets(np.array([len(blk_lists[b]) for b in blocks], dtype=np.int32))
    blkc_blk, blkc_st, blkc_ln = chunk_segments(blk_off, size=8)
    chol_n, chol_bufs = _build_sparse_chol_pattern(blk_j, blk_k, blk_off)

    raw_bufs: dict[str, ndarray] = {
        "mano_v_template": mano.v_template,
        "mano_shapedirs": mano.shapedirs,
        "mano_J_regressor": mano.J_regressor,
        "mano_posedirs_t": mano.posedirs.reshape(MANO_VERTICES * 3, -1).T,
        "mano_weights": mano.weights,
        "mano_tri": mano_tri,
        "mano_bary": mano_bary,
        "xlo_tri": xlo_tri,
        "xlo_bary": xlo_bary,
        "tmpl_bind": tw[:, :3, :4].reshape(NUM_JOINTS, 12).astype(np.float32),
        "tmpl_local": tl[:, :3, :4].reshape(NUM_JOINTS, 12).astype(np.float32),
        "rbf_off": rbf_off,
        "rbf_col": rbf_col,
        "rbf_c_seg": rbf_seg,
        "rbf_c_start": rbf_st,
        "rbf_c_len": rbf_ln,
        "rs_joint": rs_joint,
        "rs_seg_off": rs_off,
        "rs_vid": rs_vid,
        "rs_c_seg": rs_seg,
        "rs_c_start": rs_st,
        "rs_c_len": rs_ln,
        "lvl_joint_off": lvl_joff,
        "lvl_joints": lvl_joints,
        "lvl_jrow_off": lvl_jrow,
        "lvl_chunk_off": lvl_coff,
        "rc_seg": rc_seg,
        "rc_start": rc_st,
        "rc_len": rc_ln,
        "row_vid": raw_vids[order],
        "row_subw": np.concatenate([ld["sub_bw_cat"].cpu().numpy() for ld in all_ld], axis=0).astype(np.float32)[order].T,
        "row_subi": np.concatenate([ld["sub_bi_cat"].cpu().numpy() for ld in all_ld], axis=0).astype(np.int32)[order].T,
        "row_nonw": np.concatenate([ld["non_bw_cat"].cpu().numpy() for ld in all_ld], axis=0).astype(np.float32)[order].T,
        "row_noni": np.concatenate([ld["non_bi_cat"].cpu().numpy() for ld in all_ld], axis=0).astype(np.int32)[order].T,
        "row_sw": np.concatenate([ld["sub_w_sum_cat"].cpu().numpy() for ld in all_ld], axis=0).astype(np.float32)[order],
        "bw_v": np.concatenate(bw_nz).astype(np.int32),
        "bw_w": np.concatenate([W_np[z, j] for j, z in enumerate(bw_nz)]).astype(np.float32),
        "bw_c_seg": bw_seg,
        "bw_c_start": bw_st,
        "bw_c_len": bw_ln,
        "pair_a": np.array([x for x, _ in pairs], dtype=np.int32),
        "pair_b": np.array([y for _, y in pairs], dtype=np.int32),
        "pair_off": csr_offsets(np.array([len(b) for b in pair_both], dtype=np.int32)),
        "pair_v": np.concatenate(pair_both).astype(np.int32),
        "pair_w": np.concatenate([(W_np[b, x] * W_np[b, y]).astype(np.float32) for (x, y), b in zip(pairs, pair_both, strict=True)]),
        "r5_off": r5_off,
        "r5_v": np.concatenate([r0_v[r] for r, _ in r5_hits]).astype(np.int32),
        "r5_w": np.concatenate([r0_sw[r, s] for r, s in r5_hits]).astype(np.float32),
        "binc_off": csr_offsets(np.array([len(items) for items in inc], dtype=np.int32)),
        "binc_pair": np.array([p for items in inc for p, _ in items], dtype=np.int32),
        "binc_role": np.array([r for items in inc for _, r in items], dtype=np.int32),
        "blk_j": blk_j,
        "blk_k": blk_k,
        "blk_s": np.array([(sub_w[j] * sub_w[k]).sum() for j, k in blocks], dtype=np.float32),
        "blk_off": blk_off,
        "blk_pair": np.array([p for b in blocks for p, _ in blk_lists[b]], dtype=np.int32),
        "blk_orient": np.array([o for b in blocks for _, o in blk_lists[b]], dtype=np.int32),
        "blkc_blk": blkc_blk,
        "blkc_start": blkc_st,
        "blkc_len": blkc_ln,
        "sub_off": csr_offsets(np.array([len(s) for s in sub], dtype=np.int32)),
        "sub_list": np.concatenate([np.array(s, dtype=np.int32) for s in sub]),
        "dn": dn,
        "di": di_r.T,
        "dw": dw_r.T,
        "l8n": l8n,
        "l8i": l8i_r.T,
        "l8w": l8w_r.T,
        "kept_vids": np.flatnonzero(kept).astype(np.int32),
        "x_lbs_idx": x_bi,
        "x_lbs_w": x_bw,
        "x_lbs_n": x_n,
        **mt_bufs,
        **xt_bufs,
        **chol_bufs,
    }
    bufs = {k: np.ascontiguousarray(v) for k, v in raw_bufs.items()}
    counts = {
        "rbf_nc": len(rbf_seg),
        "rs_nk": len(rs_joint),
        "rs_nc": len(rs_seg),
        "nrows": len(raw_vids),
        "bw_nc": len(bw_seg),
        "npairs": len(pairs),
        "blkc_n": len(blkc_blk),
        "chol_nblocks": chol_n,
        **mt_cnts,
        **xt_cnts,
    }
    faces = xlo.faces
    assert isinstance(faces, Tensor)
    tables = StaticHandTables(
        faces=faces.cpu().numpy().astype(np.uint32),
        parents=parents_np,
        joint_names=tuple(xlo.rig_data["joint_names"]),
        V=V,
        X=len(x_n),
        rbf_nnz=int(rbf_off[-1]),
        buffers=bufs,
        counts=counts,
    )
    check_tables(tables, CompiledDims.native(), soma_source=soma_src, mano_source=str(mano_model))
    return tables
