"""The solver tables (``somafit._static_tables``): the 5-level analytical refit, the root update, the Gauss-Newton bone pairs
with their incidence, the joint-block gather of the normal equations and the packed block triangle, and the CPU's
children-first sparse block Cholesky, with their exporter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from jaxtyping import Float32, Float64, Int32, Int64, UInt16
from numpy import ndarray
from soma.fitting.pose_inversion import PoseInversion
from torch import Tensor

from somafit._skin_tables import SkinTables
from somafit._table_layout import NUM_JOINTS, StaticChunkTable, chunk_segments, csr_offsets, make_chunks


@dataclass(frozen=True, slots=True)
class CholPattern:
    """The symbolic 3x3 block Cholesky of the CPU solver, children first (``p = 24 - j``): 139 lower blocks."""

    nblocks: int
    """Lower-triangle blocks."""
    diag_slot: Int32[ndarray, "25"]
    """Slot of each diagonal block ``(p, p)``."""
    col_off: Int32[ndarray, "26"]
    """CSR offsets of the strictly below-diagonal rows of each column."""
    col_rows: Int32[ndarray, "m"]
    """Row ``pi > pj`` of each entry, per column."""
    col_slots: Int32[ndarray, "m"]
    """Slot of ``(pi, pj)``, per column."""
    row_off: Int32[ndarray, "26"]
    """CSR offsets of the strictly left-of-diagonal columns of each row."""
    row_cols: Int32[ndarray, "m"]
    """Column ``pj < pi`` of each entry, per row."""
    row_slots: Int32[ndarray, "m"]
    """Slot of ``(pi, pj)``, per row."""
    pair_off: Int32[ndarray, "s1"]
    """CSR offsets of the common prior column pairs of each slot."""
    pair_a: Int32[ndarray, "q"]
    """Slot ``(pi, pk)`` of each Schur-complement term."""
    pair_b: Int32[ndarray, "q"]
    """Slot ``(pj, pk)`` of each Schur-complement term."""
    blk_to_slot: Int32[ndarray, "nb"]
    """Sparse slot of each upper block ``bk`` (-1: structurally empty)."""
    nz_blks: Int32[ndarray, "z"]
    """The non-empty upper blocks ``bk``."""


def _build_sparse_chol_pattern(
    blk_j: Int32[ndarray, "nb"],
    blk_k: Int32[ndarray, "nb"],
    blk_off: Int32[ndarray, "nb1"],
) -> CholPattern:
    """Symbolic 3x3 block Cholesky in children-first order (``p = 24 - j`` -> 139 lower blocks)."""
    adj: list[set[int]] = [{p} for p in range(NUM_JOINTS)]
    for bk in range(len(blk_j)):
        if blk_off[bk] == blk_off[bk + 1]:
            continue
        pi: int = 24 - int(blk_j[bk])
        pj: int = 24 - int(blk_k[bk])
        lo: int = min(pi, pj)
        hi: int = max(pi, pj)
        adj[lo].add(hi)

    # Symbolic elimination: for each column pk, connect all pairs of rows below pk
    cols: list[list[int]] = [[] for _ in range(NUM_JOINTS)]
    for pk in range(NUM_JOINTS):
        rows_below: list[int] = sorted(r for r in adj[pk] if r > pk)
        cols[pk] = rows_below
        for idx_a in range(len(rows_below)):
            ra: int = rows_below[idx_a]
            for idx_b in range(idx_a + 1, len(rows_below)):
                rb: int = rows_below[idx_b]
                adj[ra].add(rb)

    slot_mat: Int32[ndarray, "25 25"] = np.full((NUM_JOINTS, NUM_JOINTS), -1, dtype=np.int32)
    diag_slot: Int32[ndarray, "25"] = np.zeros(NUM_JOINTS, dtype=np.int32)
    block_rc: list[tuple[int, int]] = []
    for pj in range(NUM_JOINTS):
        slot_mat[pj, pj] = len(block_rc)
        diag_slot[pj] = len(block_rc)
        block_rc.append((pj, pj))
        for pi in cols[pj]:
            slot_mat[pi, pj] = len(block_rc)
            block_rc.append((pi, pj))

    n_chol: int = len(block_rc)
    col_rows: list[int] = []
    col_slots: list[int] = []
    col_cnt: list[int] = []
    for pj in range(NUM_JOINTS):
        col_cnt.append(len(cols[pj]))
        for pi in cols[pj]:
            col_rows.append(pi)
            col_slots.append(int(slot_mat[pi, pj]))

    row_cols: list[int] = []
    row_slots: list[int] = []
    row_cnt: list[int] = []
    for pi in range(NUM_JOINTS):
        c_list: list[int] = [pj for pj in range(pi) if slot_mat[pi, pj] >= 0]
        row_cnt.append(len(c_list))
        for pj in c_list:
            row_cols.append(pj)
            row_slots.append(int(slot_mat[pi, pj]))

    # For each sparse slot s = (pi, pj), list all pk < pj where both (pi, pk) and (pj, pk) exist
    pair_a_l: list[int] = []
    pair_b_l: list[int] = []
    pair_cnt: list[int] = []
    for pi, pj in block_rc:
        cnt_p: int = 0
        for pk in range(pj):
            sa: int = int(slot_mat[pi, pk])
            sb: int = int(slot_mat[pj, pk])
            if sa >= 0 and sb >= 0:
                pair_a_l.append(sa)
                pair_b_l.append(sb)
                cnt_p += 1
        pair_cnt.append(cnt_p)

    # Map each upper block bk = (j, k) to its sparse slot (or -1 if structurally empty)
    blk_to_slot: Int32[ndarray, "nb"] = np.full(len(blk_j), -1, dtype=np.int32)
    nz_blks: list[int] = []
    for bk in range(len(blk_j)):
        if blk_off[bk] == blk_off[bk + 1]:
            continue
        pi = 24 - int(blk_j[bk])
        pj = 24 - int(blk_k[bk])
        hi = max(pi, pj)
        lo = min(pi, pj)
        s_idx: int = int(slot_mat[hi, lo])
        assert s_idx >= 0
        blk_to_slot[bk] = s_idx
        nz_blks.append(bk)

    return CholPattern(
        nblocks=n_chol,
        diag_slot=diag_slot,
        col_off=csr_offsets(np.array(col_cnt, dtype=np.int32)),
        col_rows=np.array(col_rows, dtype=np.int32),
        col_slots=np.array(col_slots, dtype=np.int32),
        row_off=csr_offsets(np.array(row_cnt, dtype=np.int32)),
        row_cols=np.array(row_cols, dtype=np.int32),
        row_slots=np.array(row_slots, dtype=np.int32),
        pair_off=csr_offsets(np.array(pair_cnt, dtype=np.int32)),
        pair_a=np.array(pair_a_l, dtype=np.int32),
        pair_b=np.array(pair_b_l, dtype=np.int32),
        blk_to_slot=blk_to_slot,
        nz_blks=np.array(nz_blks, dtype=np.int32),
    )


@dataclass(frozen=True, slots=True)
class SolverTables:
    """The refit, the root update and the Gauss-Newton normal equations and their solve, in the layouts the kernels read."""

    nrows: int
    """Total concatenated refit rows across all levels."""
    lvl_joint_off: Int32[ndarray, "6"]
    """Joint offsets per level."""
    lvl_joints: Int32[ndarray, "20"]
    """Global joint IDs across all levels."""
    lvl_jrow_off: Int32[ndarray, "21"]
    """Row offsets per level-joint."""
    lvl_chunk_off: Int32[ndarray, "6"]
    """Chunk offsets per level."""
    refit_chunks: StaticChunkTable
    """Warp chunks for 5-level refit."""
    row_vid: Int32[ndarray, "nrows"]
    """Renumbered mid vertex IDs."""
    row_subw: Float32[ndarray, "5 nrows"]
    """Slot-major subtree skin weights."""
    row_subi: Int32[ndarray, "5 nrows"]
    """Slot-major subtree bone indices."""
    row_nonw: Float32[ndarray, "5 nrows"]
    """Slot-major non-subtree skin weights."""
    row_noni: Int32[ndarray, "5 nrows"]
    """Slot-major non-subtree bone indices."""
    row_sw: Float32[ndarray, "nrows"]
    """Subtree weight sum per row."""
    r5_off: Int32[ndarray, "26"]
    """CSR offsets by bone for root level top-5 weights."""
    r5_v: Int32[ndarray, "n5"]
    """Renumbered mid vertex IDs."""
    r5_w: Float32[ndarray, "n5"]
    """Root top-5 weights."""
    r5_chunks: StaticChunkTable
    """Warp chunks for root moments computation."""
    npairs: int
    """Number of co-occurring bone pairs ``a <= b`` (106)."""
    pair_a: Int32[ndarray, "npairs"]
    """First bone index."""
    pair_b: Int32[ndarray, "npairs"]
    """Second bone index."""
    pair_off: Int32[ndarray, "p1"]
    """CSR offsets over shared vertices."""
    pair_v: Int32[ndarray, "np"]
    """Shared mid vertex IDs."""
    pair_w: Float32[ndarray, "np"]
    """``W[v, a] * W[v, b]``."""
    pair_chunks: StaticChunkTable
    """Warp chunks for per-identity 10-moment calculation."""
    binc_off: Int32[ndarray, "26"]
    """Incidence offsets per bone."""
    binc_pair: Int32[ndarray, "mi"]
    """Incident pair indices."""
    binc_role: Int32[ndarray, "mi"]
    """Role (0: first, 1: second, 2: diagonal)."""
    blk_j: Int32[ndarray, "325"]
    """Block row ``j``."""
    blk_k: Int32[ndarray, "325"]
    """Block col ``k``."""
    blk_s: Float32[ndarray, "325"]
    """Static subtree weight dot product ``sum_v s_j(v) s_k(v)``."""
    blk_off: Int32[ndarray, "326"]
    """CSR offsets of pair entries per block."""
    blk_pair: Int32[ndarray, "mb"]
    """Pair indices per block."""
    blk_orient: Int32[ndarray, "mb"]
    """Orientation (0: direct, 1: transposed)."""
    blkc_n: int
    """Number of <=8-entry JtJ gather chunks."""
    blkc_blk: Int32[ndarray, "c"]
    """Block index per gather chunk."""
    blkc_start: Int32[ndarray, "c"]
    """Start offset into ``blk_pair``."""
    blkc_len: Int32[ndarray, "c"]
    """Entry count per gather chunk."""
    pk_rc: UInt16[ndarray, "325"]
    """Column-major packed lower block triangle ``bi | (bj << 8)``."""
    sub_off: Int32[ndarray, "26"]
    """CSR offsets for joint subtrees."""
    sub_list: Int32[ndarray, "ms"]
    """Joint IDs in each subtree."""
    chol_nblocks: int
    """Number of lower-triangle 3x3 blocks in children-first sparse Cholesky (139)."""
    chol_diag_slot: Int32[ndarray, "25"]
    """Slot index of each diagonal block ``(p, p)``."""
    chol_col_off: Int32[ndarray, "26"]
    """CSR offsets of strictly below-diagonal rows per column."""
    chol_col_rows: Int32[ndarray, "mc"]
    """Row indices ``pi > pj`` per column."""
    chol_col_slots: Int32[ndarray, "mc"]
    """Slot indices of ``(pi, pj)`` per column."""
    chol_row_off: Int32[ndarray, "26"]
    """CSR offsets of strictly left-of-diagonal cols per row."""
    chol_row_cols: Int32[ndarray, "mr"]
    """Col indices ``pj < pi`` per row."""
    chol_row_slots: Int32[ndarray, "mr"]
    """Slot indices of ``(pi, pj)`` per row."""
    chol_pair_off: Int32[ndarray, "b1"]
    """CSR offsets of common prior column pairs per slot."""
    chol_pair_a: Int32[ndarray, "mp"]
    """Slot ``(pi, pk)`` for each Schur-complement term."""
    chol_pair_b: Int32[ndarray, "mp"]
    """Slot ``(pj, pk)`` for each Schur-complement term."""
    blk_to_chol_slot: Int32[ndarray, "325"]
    """Map from upper block index ``bk`` to sparse Cholesky slot (or -1)."""
    nz_blks: Int32[ndarray, "z"]
    """Indices of non-empty upper blocks ``bk``."""


def solver_tables(inversion: PoseInversion, W_np: Float32[ndarray, "v 25"], skin: SkinTables, new_of_old: Int64[ndarray, "v"], parents: list[int]) -> SolverTables:
    """The solver tables from the pose inversion's refit levels (``inversion``, its identity prepared), the fit level's
    renumbered dense weights (``W_np``, and their compacted form in ``skin``) and the joint tree."""
    V: int = len(W_np)
    dn_np: Int32[ndarray, "v"] = skin.dn
    di_row: Int32[ndarray, "v 10"] = skin.di.T
    # 5-level analytical refit (rows remapped and sorted by vertex ID except first 2 per joint)
    cache = inversion._cache
    assert cache is not None
    all_ld: list[dict[str, Any]] = [ld for ld in cache["all_level_data"] if ld is not None]  # their count: check_tables

    lvl_joints_np: Int32[ndarray, "20"] = np.concatenate([ld["joint_indices"].cpu().numpy() for ld in all_ld]).astype(np.int32)
    lvl_joint_off_np: Int32[ndarray, "6"] = csr_offsets(np.array([len(ld["joint_list"]) for ld in all_ld], dtype=np.int32))
    lvl_jrow_off_np: Int32[ndarray, "21"] = csr_offsets(np.concatenate([ld["counts"].cpu().numpy() for ld in all_ld]).astype(np.int32))
    refit_seg, refit_start, refit_len = chunk_segments(lvl_jrow_off_np)
    chunk_level: ndarray = np.searchsorted(lvl_joint_off_np, refit_seg, side="right") - 1
    lvl_chunk_off_np: Int32[ndarray, "6"] = csr_offsets(np.bincount(chunk_level, minlength=len(all_ld)).astype(np.int32))

    raw_arm_vids: Int32[ndarray, "nr"] = new_of_old[
        np.concatenate([ld["arm_vids_cat"].cpu().numpy() for ld in all_ld]).astype(np.int64)
    ].astype(np.int32)
    nrows: int = int(len(raw_arm_vids))
    order: Int64[ndarray, "nr"] = np.arange(nrows, dtype=np.int64)
    for g in range(len(lvl_jrow_off_np) - 1):
        r0: int = int(lvl_jrow_off_np[g]) + 2
        r1: int = int(lvl_jrow_off_np[g + 1])
        if r1 > r0:
            order[r0:r1] = r0 + np.argsort(raw_arm_vids[r0:r1], kind="stable")

    row_vid_np: Int32[ndarray, "nr"] = np.ascontiguousarray(raw_arm_vids[order], dtype=np.int32)
    row_subw_np: Float32[ndarray, "5 nr"] = np.ascontiguousarray(
        np.concatenate([ld["sub_bw_cat"].cpu().numpy() for ld in all_ld], axis=0).astype(np.float32)[order].T
    )
    row_subi_np: Int32[ndarray, "5 nr"] = np.ascontiguousarray(
        np.concatenate([ld["sub_bi_cat"].cpu().numpy() for ld in all_ld], axis=0).astype(np.int32)[order].T
    )
    row_nonw_np: Float32[ndarray, "5 nr"] = np.ascontiguousarray(
        np.concatenate([ld["non_bw_cat"].cpu().numpy() for ld in all_ld], axis=0).astype(np.float32)[order].T
    )
    row_noni_np: Int32[ndarray, "5 nr"] = np.ascontiguousarray(
        np.concatenate([ld["non_bi_cat"].cpu().numpy() for ld in all_ld], axis=0).astype(np.int32)[order].T
    )
    row_sw_np: Float32[ndarray, "nr"] = np.ascontiguousarray(
        np.concatenate([ld["sub_w_sum_cat"].cpu().numpy() for ld in all_ld], axis=0).astype(np.float32)[order]
    )

    # Root translation update: level-0 top-5 subtree weights by bone (for O(25) per-identity mu[25, 4])
    jc0: dict[str, Tensor] = cache["joint_cache"][0]
    r0_subw: Float32[ndarray, "v 5"] = jc0["sub_bone_weights"].detach().cpu().numpy().astype(np.float32)
    r0_subi: Int32[ndarray, "v 5"] = jc0["sub_bone_indices"].detach().cpu().numpy().astype(np.int32)
    r0_vids: Int32[ndarray, "v"] = new_of_old[jc0["arm_vids"].detach().cpu().numpy().astype(np.int64)].astype(np.int32)
    r5_v_l: list[ndarray] = []
    r5_w_l: list[ndarray] = []
    r5_cnt_l: list[int] = []
    for j in range(NUM_JOINTS):
        rows_j, slots_j = np.nonzero((r0_subi == j) & (r0_subw != 0.0))
        r5_v_l.append(r0_vids[rows_j].astype(np.int32))
        r5_w_l.append(r0_subw[rows_j, slots_j].astype(np.float32))
        r5_cnt_l.append(len(rows_j))
    r5_off_np: Int32[ndarray, "26"] = csr_offsets(np.array(r5_cnt_l, dtype=np.int32))
    r5_v_np: Int32[ndarray, "nnz"] = np.concatenate(r5_v_l).astype(np.int32)
    r5_w_np: Float32[ndarray, "nnz"] = np.concatenate(r5_w_l).astype(np.float32)

    # Ancestors & subtrees
    ancestors: list[list[int]] = []
    for j in range(NUM_JOINTS):
        chain: list[int] = [j]
        cur: int = j
        while parents[cur] != cur:
            cur = parents[cur]
            chain.append(cur)
        ancestors.append(chain)
    subtree: list[list[int]] = [[k for k in range(NUM_JOINTS) if j in ancestors[k]] for j in range(NUM_JOINTS)]

    # Gauss-Newton co-occurring bone pairs (a <= b), incidence per bone, JtJ block gather lists
    pairs: list[tuple[int, int]] = sorted(
        {(int(x), int(y)) for v in range(V) for x in di_row[v, : dn_np[v]] for y in di_row[v, : dn_np[v]] if x <= y}
    )
    npairs: int = len(pairs)  # at most the kernels' pair capacity: check_tables
    pair_a_np: Int32[ndarray, "p"] = np.array([x for x, _ in pairs], dtype=np.int32)
    pair_b_np: Int32[ndarray, "p"] = np.array([y for _, y in pairs], dtype=np.int32)
    pv_l: list[ndarray] = []
    pw_l: list[ndarray] = []
    pcnt_l: list[int] = []
    for x, y in pairs:
        both = np.nonzero((W_np[:, x] > 0.0) & (W_np[:, y] > 0.0))[0]
        pv_l.append(both.astype(np.int32))
        pw_l.append((W_np[both, x] * W_np[both, y]).astype(np.float32))
        pcnt_l.append(len(both))
    pair_off_np: Int32[ndarray, "p1"] = csr_offsets(np.array(pcnt_l, dtype=np.int32))
    pair_v_np: Int32[ndarray, "nnz"] = np.concatenate(pv_l).astype(np.int32)
    pair_w_np: Float32[ndarray, "nnz"] = np.concatenate(pw_l).astype(np.float32)

    inc: list[list[tuple[int, int]]] = [[] for _ in range(NUM_JOINTS)]
    for p_idx, (x, y) in enumerate(pairs):
        if x == y:
            inc[x].append((p_idx, 2))
        else:
            inc[x].append((p_idx, 0))
            inc[y].append((p_idx, 1))
    binc_off_np: Int32[ndarray, "26"] = csr_offsets(np.array([len(lst) for lst in inc], dtype=np.int32))
    binc_pair_np: Int32[ndarray, "m"] = np.array([p_idx for lst in inc for p_idx, _ in lst], dtype=np.int32)
    binc_role_np: Int32[ndarray, "m"] = np.array([role for lst in inc for _, role in lst], dtype=np.int32)

    ordered: list[tuple[int, int, int, int]] = []
    for p_idx, (x, y) in enumerate(pairs):
        ordered.append((x, y, p_idx, 0))
        if x != y:
            ordered.append((y, x, p_idx, 1))

    blocks: list[tuple[int, int]] = [(j, k) for j in range(NUM_JOINTS) for k in range(j, NUM_JOINTS)]
    blk_lists: dict[tuple[int, int], list[tuple[int, int]]] = {b: [] for b in blocks}
    for x, y, p_idx, orient in ordered:
        for j in ancestors[x]:
            for k in ancestors[y]:
                if j <= k:
                    blk_lists[(j, k)].append((p_idx, orient))

    sub_weight: Float64[ndarray, "25 v"] = np.stack([W_np[:, subtree[j]].astype(np.float64).sum(axis=1) for j in range(NUM_JOINTS)])
    blk_j_np: Int32[ndarray, "325"] = np.array([j for j, _ in blocks], dtype=np.int32)
    blk_k_np: Int32[ndarray, "325"] = np.array([k for _, k in blocks], dtype=np.int32)
    blk_s_np: Float32[ndarray, "325"] = np.array([(sub_weight[j] * sub_weight[k]).sum() for j, k in blocks], dtype=np.float32)
    blk_off_np: Int32[ndarray, "326"] = csr_offsets(np.array([len(blk_lists[b]) for b in blocks], dtype=np.int32))
    blk_pair_np: Int32[ndarray, "m"] = np.array([p_idx for b in blocks for p_idx, _ in blk_lists[b]], dtype=np.int32)
    blk_orient_np: Int32[ndarray, "m"] = np.array([orient for b in blocks for _, orient in blk_lists[b]], dtype=np.int32)
    blkc_blk_np, blkc_start_np, blkc_len_np = chunk_segments(blk_off_np, size=8)

    pk_rc_np: UInt16[ndarray, "325"] = np.array([i | (j << 8) for j in range(NUM_JOINTS) for i in range(j, NUM_JOINTS)], dtype=np.uint16)
    sub_off_np: Int32[ndarray, "26"] = csr_offsets(np.array([len(s) for s in subtree], dtype=np.int32))
    sub_list_np: Int32[ndarray, "m"] = np.concatenate([np.array(s, dtype=np.int32) for s in subtree]).astype(np.int32)

    # CPU symbolic sparse Cholesky tables (139 blocks, children-first)
    chol: CholPattern = _build_sparse_chol_pattern(blk_j_np, blk_k_np, blk_off_np)

    return SolverTables(
        nrows=nrows,
        lvl_joint_off=np.ascontiguousarray(lvl_joint_off_np),
        lvl_joints=np.ascontiguousarray(lvl_joints_np),
        lvl_jrow_off=np.ascontiguousarray(lvl_jrow_off_np),
        lvl_chunk_off=np.ascontiguousarray(lvl_chunk_off_np),
        refit_chunks=StaticChunkTable(
            n=int(len(refit_seg)),
            seg=np.ascontiguousarray(refit_seg),
            start=np.ascontiguousarray(refit_start),
            length=np.ascontiguousarray(refit_len),
        ),
        row_vid=np.ascontiguousarray(row_vid_np),
        row_subw=np.ascontiguousarray(row_subw_np),
        row_subi=np.ascontiguousarray(row_subi_np),
        row_nonw=np.ascontiguousarray(row_nonw_np),
        row_noni=np.ascontiguousarray(row_noni_np),
        row_sw=np.ascontiguousarray(row_sw_np),
        r5_off=np.ascontiguousarray(r5_off_np),
        r5_v=np.ascontiguousarray(r5_v_np),
        r5_w=np.ascontiguousarray(r5_w_np),
        r5_chunks=make_chunks(r5_off_np),
        npairs=npairs,
        pair_a=np.ascontiguousarray(pair_a_np),
        pair_b=np.ascontiguousarray(pair_b_np),
        pair_off=np.ascontiguousarray(pair_off_np),
        pair_v=np.ascontiguousarray(pair_v_np),
        pair_w=np.ascontiguousarray(pair_w_np),
        pair_chunks=make_chunks(pair_off_np),
        binc_off=np.ascontiguousarray(binc_off_np),
        binc_pair=np.ascontiguousarray(binc_pair_np),
        binc_role=np.ascontiguousarray(binc_role_np),
        blk_j=np.ascontiguousarray(blk_j_np),
        blk_k=np.ascontiguousarray(blk_k_np),
        blk_s=np.ascontiguousarray(blk_s_np),
        blk_off=np.ascontiguousarray(blk_off_np),
        blk_pair=np.ascontiguousarray(blk_pair_np),
        blk_orient=np.ascontiguousarray(blk_orient_np),
        blkc_n=int(len(blkc_blk_np)),
        blkc_blk=np.ascontiguousarray(blkc_blk_np),
        blkc_start=np.ascontiguousarray(blkc_start_np),
        blkc_len=np.ascontiguousarray(blkc_len_np),
        pk_rc=np.ascontiguousarray(pk_rc_np),
        sub_off=np.ascontiguousarray(sub_off_np),
        sub_list=np.ascontiguousarray(sub_list_np),
        chol_nblocks=chol.nblocks,
        chol_diag_slot=np.ascontiguousarray(chol.diag_slot),
        chol_col_off=np.ascontiguousarray(chol.col_off),
        chol_col_rows=np.ascontiguousarray(chol.col_rows),
        chol_col_slots=np.ascontiguousarray(chol.col_slots),
        chol_row_off=np.ascontiguousarray(chol.row_off),
        chol_row_cols=np.ascontiguousarray(chol.row_cols),
        chol_row_slots=np.ascontiguousarray(chol.row_slots),
        chol_pair_off=np.ascontiguousarray(chol.pair_off),
        chol_pair_a=np.ascontiguousarray(chol.pair_a),
        chol_pair_b=np.ascontiguousarray(chol.pair_b),
        blk_to_chol_slot=np.ascontiguousarray(chol.blk_to_slot),
        nz_blks=np.ascontiguousarray(chol.nz_blks),
    )
