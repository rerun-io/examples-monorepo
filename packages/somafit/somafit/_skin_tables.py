"""The skinning tables (``somafit._static_tables``): the fit level's dense weights (slot-major, and by bone for the target
moments) and top-8 weights (slot-major, row-major for the template repose, and in contiguous groups of one bone set for the
CPU), the output level's top-8 weights, and the kept vertices of the fit error, with their exporter."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float32, Int32, Int64, UInt8
from numpy import ndarray
from soma.hand import SOMAHandLayer
from torch import Tensor

from somafit._table_layout import NUM_JOINTS, StaticChunkTable, csr_offsets, make_chunks


def _compact_nonzero(
    weights: Float32[ndarray, "v k"], indices: Int32[ndarray, "v k"], width: int, source: str
) -> tuple[Int32[ndarray, "v"], Int32[ndarray, "v w"], Float32[ndarray, "v w"]]:
    """Each row's positive weights and their indices moved to the front, in order, zero-padded to ``width``: the count, the
    indices and the weights per row. Raises ``ValueError`` naming ``source`` when a row has more than ``width``."""
    keep: Bool[ndarray, "v k"] = weights > 0.0
    counts: Int32[ndarray, "v"] = keep.sum(axis=1).astype(np.int32)
    if int(counts.max(initial=0)) > width:
        raise ValueError(f"{source}: a vertex has {int(counts.max())} positive skin weights, the tables hold {width}")
    order: Int64[ndarray, "v w"] = np.argsort(~keep, axis=1, kind="stable")[:, :width]
    used: Bool[ndarray, "v w"] = np.arange(width) < counts[:, None]
    compact_indices: Int32[ndarray, "v w"] = np.where(used, np.take_along_axis(indices, order, axis=1), 0).astype(np.int32)
    compact_weights: Float32[ndarray, "v w"] = np.where(used, np.take_along_axis(weights, order, axis=1), 0.0).astype(np.float32)
    return counts, compact_indices, compact_weights


def _build_skin_groups(
    counts: Int32[ndarray, "v"],
    indices_slot_major: Int32[ndarray, "k v"],
    k_max: int,
) -> tuple[Int32[ndarray, "g"], Int32[ndarray, "g"], Int32[ndarray, "g"], Int32[ndarray, "g k"]]:
    """Group contiguous vertices (already sorted by bone set) sharing the exact same active bone tuple."""
    v_cnt: int = int(counts.shape[0])
    starts: list[int] = []
    lens: list[int] = []
    ks: list[int] = []
    bones_l: list[list[int]] = []

    v: int = 0
    while v < v_cnt:
        k: int = int(counts[v])
        key: tuple[int, ...] = tuple(int(indices_slot_major[s, v]) for s in range(k))
        v1: int = v + 1
        while v1 < v_cnt and int(counts[v1]) == k:
            if tuple(int(indices_slot_major[s, v1]) for s in range(k)) != key:
                break
            v1 += 1
        starts.append(v)
        lens.append(v1 - v)
        ks.append(k)
        row: list[int] = list(key) + [0] * (k_max - k)
        bones_l.append(row)
        v = v1

    return (
        np.array(starts, dtype=np.int32),
        np.array(lens, dtype=np.int32),
        np.array(ks, dtype=np.int32),
        np.array(bones_l, dtype=np.int32),
    )


@dataclass(frozen=True, slots=True)
class SkinTables:
    """The skinning weights of both levels in the layouts the kernels read, and the vertices the fit error counts."""

    dn: Int32[ndarray, "V"]
    """Dense nonzero bone count per mid vertex."""
    di: Int32[ndarray, "10 V"]
    """Slot-major dense bone indices."""
    dw: Float32[ndarray, "10 V"]
    """Slot-major dense bone weights."""
    bw_off: Int32[ndarray, "26"]
    """CSC offsets by bone for dense weights."""
    bw_v: Int32[ndarray, "nb"]
    """Mid vertex indices by bone."""
    bw_w: Float32[ndarray, "nb"]
    """Dense skin weights by bone."""
    bw_chunks: StaticChunkTable
    """Warp chunks for per-frame target moments."""
    l8n: Int32[ndarray, "V"]
    """Nonzero top-8 bone count per mid vertex."""
    l8i: Int32[ndarray, "8 V"]
    """Slot-major top-8 bone indices."""
    l8w: Float32[ndarray, "8 V"]
    """Slot-major top-8 bone weights."""
    mlbs_idx: Int32[ndarray, "V 8"]
    """Row-major top-8 bone indices (for template repose)."""
    mlbs_w: Float32[ndarray, "V 8"]
    """Row-major top-8 bone weights (for template repose)."""
    x_lbs_idx: Int32[ndarray, "X 8"]
    """Row-major XLO top-8 bone indices."""
    x_lbs_w: Float32[ndarray, "X 8"]
    """Row-major XLO top-8 bone weights."""
    x_lbs_n: Int32[ndarray, "X"]
    """Nonzero XLO bone count per vertex."""
    kept: UInt8[ndarray, "V"]
    """Mask (1 if kept, 0 if excluded)."""
    kept_vids: Int32[ndarray, "k"]
    """Sorted kept mid vertex indices."""
    l8_ngroups: int
    """Number of contiguous top-8 bone-set vertex groups."""
    l8_grp_start: Int32[ndarray, "g"]
    """Start vertex index of each skin group."""
    l8_grp_len: Int32[ndarray, "g"]
    """Vertex count of each skin group."""
    l8_grp_k: Int32[ndarray, "g"]
    """Bone count ``K`` (1..8) of each skin group."""
    l8_grp_bones: Int32[ndarray, "g 8"]
    """Bone indices of each skin group."""


def skin_tables(
    fit_layer: SOMAHandLayer,
    xlo: SOMAHandLayer,
    W_np: Float32[ndarray, "v 25"],
    l8_bw_ren: Float32[ndarray, "v 8"],
    l8_bi_ren: Int32[ndarray, "v 8"],
    new_of_old: Int64[ndarray, "v"],
    soma_source: str,
) -> SkinTables:
    """The skinning tables from the fit level's renumbered dense (``W_np``) and top-8 weights, the output level's own, and
    ``fit_layer``'s excluded vertices; a vertex with more weights than a layout holds raises ``ValueError`` naming
    ``soma_source``."""
    V: int = len(W_np)
    dn_np, di_row, dw_row = _compact_nonzero(W_np, np.broadcast_to(np.arange(NUM_JOINTS, dtype=np.int32), W_np.shape), 10, f"{soma_source} mid")
    di_np: Int32[ndarray, "10 v"] = np.ascontiguousarray(di_row.T)
    dw_np: Float32[ndarray, "10 v"] = np.ascontiguousarray(dw_row.T)

    bw_v_l: list[ndarray] = []
    bw_w_l: list[ndarray] = []
    bw_cnt_l: list[int] = []
    for j in range(NUM_JOINTS):
        nz = np.nonzero(W_np[:, j])[0]
        bw_v_l.append(nz.astype(np.int32))
        bw_w_l.append(W_np[nz, j].astype(np.float32))
        bw_cnt_l.append(len(nz))
    bw_off_np: Int32[ndarray, "26"] = csr_offsets(np.array(bw_cnt_l, dtype=np.int32))
    bw_v_np: Int32[ndarray, "nnz"] = np.concatenate(bw_v_l).astype(np.int32)
    bw_w_np: Float32[ndarray, "nnz"] = np.concatenate(bw_w_l).astype(np.float32)

    # Top-8 renormalized skinning (compacted slot-major for mid + contiguous skin groups for CPU)
    l8n_np, l8i_row, l8w_row = _compact_nonzero(l8_bw_ren, l8_bi_ren, 8, f"{soma_source} mid")
    l8i_np: Int32[ndarray, "8 v"] = np.ascontiguousarray(l8i_row.T)
    l8w_np: Float32[ndarray, "8 v"] = np.ascontiguousarray(l8w_row.T)
    l8_grp_start, l8_grp_len, l8_grp_k, l8_grp_bones = _build_skin_groups(l8n_np, l8i_np, 8)

    # XLO top-8 skinning
    x_bw_raw: Float32[ndarray, "x 8"] = xlo.batched_skinning.get_bone_weights().detach().cpu().numpy().astype(np.float32)
    x_bi: Tensor | None = xlo.batched_skinning.get_bone_indices()
    assert x_bi is not None
    x_bi_raw: Int32[ndarray, "x 8"] = x_bi.detach().cpu().numpy().astype(np.int32)
    x_n_np, x_bi_comp, x_bw_comp = _compact_nonzero(x_bw_raw, x_bi_raw, 8, f"{soma_source} xlo")

    # Excluded / kept mid vertices
    excluded_raw = fit_layer.excluded_vert_ids
    kept_np: UInt8[ndarray, "v"] = np.ones(V, dtype=np.uint8)
    if excluded_raw is not None:
        excl_new: Int64[ndarray, "e"] = new_of_old[excluded_raw.detach().cpu().numpy().astype(np.int64)]
        kept_np[excl_new] = 0
    kept_vids_np: Int32[ndarray, "nk"] = np.flatnonzero(kept_np).astype(np.int32)

    return SkinTables(
        dn=np.ascontiguousarray(dn_np),
        di=np.ascontiguousarray(di_np),
        dw=np.ascontiguousarray(dw_np),
        bw_off=np.ascontiguousarray(bw_off_np),
        bw_v=np.ascontiguousarray(bw_v_np),
        bw_w=np.ascontiguousarray(bw_w_np),
        bw_chunks=make_chunks(bw_off_np),
        l8n=np.ascontiguousarray(l8n_np),
        l8i=np.ascontiguousarray(l8i_np),
        l8w=np.ascontiguousarray(l8w_np),
        mlbs_idx=np.ascontiguousarray(l8_bi_ren),
        mlbs_w=np.ascontiguousarray(l8_bw_ren),
        x_lbs_idx=np.ascontiguousarray(x_bi_comp),
        x_lbs_w=np.ascontiguousarray(x_bw_comp),
        x_lbs_n=np.ascontiguousarray(x_n_np),
        kept=np.ascontiguousarray(kept_np),
        kept_vids=np.ascontiguousarray(kept_vids_np),
        l8_ngroups=int(len(l8_grp_start)),
        l8_grp_start=np.ascontiguousarray(l8_grp_start),
        l8_grp_len=np.ascontiguousarray(l8_grp_len),
        l8_grp_k=np.ascontiguousarray(l8_grp_k),
        l8_grp_bones=np.ascontiguousarray(l8_grp_bones),
    )
