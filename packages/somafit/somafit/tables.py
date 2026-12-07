"""Precomputed SOMA-X hand-fitting tables: typed schema (``HandTables``), door validation, and safetensors loader."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Final, Literal

import numpy as np
import orjson
from jaxtyping import Float32, Int32, Int64, UInt32
from numpy import ndarray
from safetensors import SafetensorError, safe_open
from serde import SerdeError, from_dict, serde

from somafit import _somafit_mojo
from somafit.mano import ManoModel, Side

Lod = Literal["mid", "low", "xlo"]
"""SOMA-X mesh level of detail."""

FIT_LOD: Final[Lod] = "mid"
"""Level of detail at which pose inversion runs."""
LOD: Final[Lod] = "xlo"
"""Level of detail of the logged output mesh."""
NUM_JOINTS: Final[int] = 25
"""Number of SOMA-X hand joints."""
CHUNK_SIZE: Final[int] = 128
"""Default segment chunk size for GPU parallel CSR reductions."""
LAYOUT_VERSION: Final[int] = 1
"""On-disk safetensors schema version; bump whenever table fields or semantics change."""
SOMA_X_REPO_ID: Final[str] = "nvidia/SOMA-X"
"""Upstream SOMA-X Hugging Face repository from which the tables are exported."""
SOMA_X_REVISION: Final[str] = "f81a01796f652260ff930d5318d6c6b845a505ed"
"""Pinned upstream SOMA-X v0.3.0 snapshot revision."""
EXPECTED_SOMA_ASSET_HASH: Final[str] = "204aaf21af8b422641ec42c81f8a9fba300a4ceee349663f703eea7145e37562"
"""SHA-256 fingerprint of the pinned SOMA-X hand asset files baked into the tables."""
TABLES_REPO_ID: Final[str] = "pablovela5620/somafit-tables"
"""Private Hugging Face model repository hosting the precomputed safetensors tables."""
TABLES_REVISION: Final[str] = "0a975f3e890c87aad64c8de140bd4d84b9deedde"
"""Pinned commit SHA of ``TABLES_REPO_ID`` for ``LAYOUT_VERSION`` and ``SOMA_X_REVISION``."""
TABLES_FILENAME: Final[str] = "somafit_tables.safetensors"
"""Filename inside ``TABLES_REPO_ID`` containing both left and right SOMA-X tables."""


def csr_offsets(counts: Int32[ndarray, "s"] | Int64[ndarray, "s"]) -> Int32[ndarray, "s1"]:
    """Prefix-sum segment counts into a length ``s + 1`` CSR offset array."""
    return np.concatenate([np.zeros(1, dtype=np.int32), np.cumsum(counts, dtype=np.int32)]).astype(np.int32)


def chunk_segments(offsets: Int32[ndarray, "s1"], size: int = CHUNK_SIZE) -> tuple[Int32[ndarray, "c"], Int32[ndarray, "c"], Int32[ndarray, "c"]]:
    """Split each CSR segment in ``offsets`` into fixed-size chunks ``(segment, start, length)`` for parallel GPU scans."""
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


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class CompiledDims:
    """Compile-time array sizes baked into ``_somafit_mojo`` kernels."""

    num_joints: int
    """Number of SOMA-X hand joints (25)."""
    mid_verts: int
    """Number of ``mid``-LOD vertices (2859)."""
    xlo_verts: int
    """Number of ``xlo``-LOD vertices (134)."""
    kept_verts: int
    """Number of ``mid``-LOD vertices with MANO correspondence (2821)."""
    mano_verts: int
    """Number of MANO hand vertices (778)."""
    mano_joints: int
    """Number of MANO joints (16)."""
    mano_pose_features: int
    """Number of MANO pose blend-shape features (135)."""
    num_betas: int
    """Number of MANO shape coefficients (10)."""
    lbs_k: int
    """Maximum top skinning influences per vertex (8)."""
    refit_k: int
    """Maximum refit bone weights per vertex row (5)."""
    refit_levels: int
    """Number of kinematic hierarchy levels in analytical refit (5)."""
    refit_level_joints: int
    """Maximum joints per analytical refit level (5)."""
    rbf_max_n: int
    """Maximum RBF control vertices per joint (320)."""
    npair_max: int
    """Maximum co-occurring bone pairs for Gauss-Newton moments (112)."""
    out_width: int
    """Flattened float32 output width per frame across all ``Fitted`` fields."""

    @classmethod
    def native(cls) -> CompiledDims:
        """Query the compiled dimensions directly from the loaded Mojo extension."""
        return cls(**_somafit_mojo.compiled_dims())

    def soma_header_dims(self) -> dict[str, int]:
        """The SOMA-dependent compiled dimensions recorded in the safetensors header."""
        return {
            "num_joints": self.num_joints,
            "mid_verts": self.mid_verts,
            "xlo_verts": self.xlo_verts,
            "kept_verts": self.kept_verts,
            "mano_verts": self.mano_verts,
            "lbs_k": self.lbs_k,
            "refit_k": self.refit_k,
            "refit_levels": self.refit_levels,
            "refit_level_joints": self.refit_level_joints,
            "rbf_max_n": self.rbf_max_n,
            "npair_max": self.npair_max,
        }


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class HandTables:
    """Precomputed SOMA-X static tables for one hand side, validated on load via ``pyserde``."""

    # --- Metadata ---
    side: Side
    """Hand side (``left`` or ``right``)."""
    soma_revision: str
    """Upstream ``nvidia/SOMA-X`` snapshot revision from which these tables were exported."""
    soma_asset_hash: str
    """SHA-256 fingerprint of the upstream SOMA-X hand asset files."""
    layout_version: int
    """Table layout schema version; must match ``LAYOUT_VERSION``."""
    joint_names: tuple[str, ...]
    """25 SOMA-X hand joint names in skeleton order."""

    # --- Topology & template rig ---
    faces: UInt32[ndarray, "f 3"]
    """XLO output surface triangle indices; from ``SOMAHandLayer(lod='xlo').faces``; exposed on ``HandFitter.faces``."""
    parents: Int64[ndarray, "25"]
    """Parent joint index for each of the 25 joints; from ``xlo.joint_parent_ids``; checked against kernel tree and exposed on ``HandFitter.parents``."""
    tmpl_bind: Float32[ndarray, "25 12"]
    """Template world 3x4 bind transforms (row-major); from ``fit_layer.skeleton_transfer.bind_world_transforms``; read by CPU identity."""
    tmpl_local: Float32[ndarray, "25 12"]
    """Template parent-relative 3x4 bind transforms; derived from ``tmpl_bind`` and ``parents``; read by CPU identity."""

    # --- Mesh barycentric transfers ---
    mano_tri: Int32[ndarray, "v 3"]
    """MANO triangle vertex indices for each permuted ``mid`` vertex; from ``_to_soma_interp``; read by CPU identity and phase 0 target wrap."""
    mano_bary: Float32[ndarray, "v 4"]
    """Barycentric weights + signed normal offset for ``mano_tri``; from ``_to_soma_interp``; read by CPU identity and phase 0 target wrap."""
    xlo_tri: Int32[ndarray, "x 3"]
    """Permuted ``mid`` triangle vertex indices for each ``xlo`` vertex; from ``xlo.identity_lod_transfer``; read by CPU identity."""
    xlo_bary: Float32[ndarray, "x 4"]
    """Barycentric weights + signed normal offset for ``xlo_tri``; from ``xlo.identity_lod_transfer``; read by CPU identity."""

    # --- Compact skinning & error mask ---
    dn: Int32[ndarray, "v"]
    """Number of positive dense ``mid`` skinning weights per vertex (<=10); compacted from ``fit_layer.skinning_weights``; read by phase 4/6/7."""
    di: Int32[ndarray, "10 v"]
    """Dense ``mid`` skinning bone indices (slot-major); compacted from ``fit_layer.skinning_weights``; read by phase 4/6/7."""
    dw: Float32[ndarray, "10 v"]
    """Dense ``mid`` skinning bone weights (slot-major); compacted from ``fit_layer.skinning_weights``; read by phase 4/6/7."""
    l8n: Int32[ndarray, "v"]
    """Number of positive top-8 ``mid`` skinning weights per vertex; compacted from ``fit_layer.batched_skinning``; read by phase 6/7."""
    l8i: Int32[ndarray, "8 v"]
    """Top-8 ``mid`` skinning bone indices (slot-major); compacted from ``fit_layer.batched_skinning``; read by phase 6/7."""
    l8w: Float32[ndarray, "8 v"]
    """Top-8 ``mid`` skinning bone weights (slot-major); compacted from ``fit_layer.batched_skinning``; read by phase 6/7."""
    kept_vids: Int32[ndarray, "vk"]
    """Permuted ``mid`` vertex indices with MANO correspondence (excludes wrist cut); from ``excluded_vert_ids``; read by phase 7 median error."""
    x_lbs_n: Int32[ndarray, "x"]
    """Number of positive top-8 ``xlo`` skinning weights per vertex; compacted from ``xlo.batched_skinning``; read by final XLO LBS."""
    x_lbs_idx: Int32[ndarray, "x 8"]
    """Top-8 ``xlo`` skinning bone indices; compacted from ``xlo.batched_skinning``; read by final XLO LBS."""
    x_lbs_w: Float32[ndarray, "x 8"]
    """Top-8 ``xlo`` skinning bone weights; compacted from ``xlo.batched_skinning``; read by final XLO LBS."""

    # --- Template skeleton reposing CSR (mid & xlo, CPU identity) ---
    m_reg_off: Int32[ndarray, "26"]
    """CSR joint offsets for ``mid`` template joint-position regressor; derived from ``fit_layer.skeleton_transfer``; read by CPU identity."""
    m_reg_col: Int32[ndarray, "m_reg_nnz"]
    """Permuted ``mid`` vertex indices for ``m_reg_off``; derived from ``fit_layer.skeleton_transfer``; read by CPU identity."""
    m_reg_val: Float32[ndarray, "m_reg_nnz"]
    """RBF basis weights for ``m_reg_col``; derived from ``fit_layer.skeleton_transfer``; read by CPU identity."""
    m_rs_joint: Int32[ndarray, "m_rs_nk"]
    """Joint indices with stage-1 rotation-skinning vertices at ``mid``; from ``fit_layer.skeleton_transfer``; read by CPU identity."""
    m_rs_seg_off: Int32[ndarray, "m_rs_nk1"]
    """CSR offsets per entry in ``m_rs_joint``; from ``_warp_stage1_counts``; read by CPU identity."""
    m_rs_vid: Int32[ndarray, "m_rs_nnz"]
    """Permuted ``mid`` vertex indices per rotation-skinning segment; from ``_warp_stage1_skinned_vids_flat``; read by CPU identity."""
    m_rs_centered: Float32[ndarray, "m_rs_nnz 3"]
    """Template centered vertex offsets for ``m_rs_vid``; from ``_warp_stage1_skinned_orig_centered``; read by CPU identity."""
    x_reg_off: Int32[ndarray, "26"]
    """CSR joint offsets for ``xlo`` template joint-position regressor; derived from ``xlo.skeleton_transfer``; read by CPU identity."""
    x_reg_col: Int32[ndarray, "x_reg_nnz"]
    """Permuted ``mid`` vertex indices for ``x_reg_off`` (via ``mid_to_low``); derived from ``xlo.skeleton_transfer``; read by CPU identity."""
    x_reg_val: Float32[ndarray, "x_reg_nnz"]
    """RBF basis weights for ``x_reg_col``; derived from ``xlo.skeleton_transfer``; read by CPU identity."""
    x_rs_joint: Int32[ndarray, "x_rs_nk"]
    """Joint indices with stage-1 rotation-skinning vertices at ``xlo``; from ``xlo.skeleton_transfer``; read by CPU identity."""
    x_rs_seg_off: Int32[ndarray, "x_rs_nk1"]
    """CSR offsets per entry in ``x_rs_joint``; from ``_warp_stage1_counts``; read by CPU identity."""
    x_rs_vid: Int32[ndarray, "x_rs_nnz"]
    """Permuted ``mid`` vertex indices for ``xlo`` rotation-skinning (via ``mid_to_low``); from ``xlo.skeleton_transfer``; read by CPU identity."""
    x_rs_centered: Float32[ndarray, "x_rs_nnz 3"]
    """Template centered vertex offsets for ``x_rs_vid``; from ``xlo.skeleton_transfer``; read by CPU identity."""

    # --- Pose-inversion skeleton transfer CSR ---
    rbf_off: Int32[ndarray, "26"]
    """CSR joint offsets for per-identity RBF control vertices; from ``inv._skel_transfer.regressor_mask``; read by CPU identity and phase 1."""
    rbf_col: Int32[ndarray, "rbf_nnz"]
    """Permuted ``mid`` control vertex indices for ``rbf_off``; from ``regressor_mask``; read by CPU identity and phase 1."""
    rs_joint: Int32[ndarray, "rs_nk"]
    """Joint indices for pose-inversion stage-1 rotation estimation; from ``inv._skel_transfer``; read by phase 1."""
    rs_seg_off: Int32[ndarray, "rs_nk1"]
    """CSR segment offsets for ``rs_joint``; from ``inv._skel_transfer._warp_stage1_counts``; read by phase 1."""
    rs_vid: Int32[ndarray, "rs_nnz"]
    """Permuted ``mid`` vertex indices for ``rs_seg_off``; from ``inv._skel_transfer._warp_stage1_skinned_vids_flat``; read by phase 1."""

    # --- Analytical 5-level refit ---
    lvl_joint_off: Int32[ndarray, "l1"]
    """CSR level offsets into ``lvl_joints``; from ``PoseInversion._cache['all_level_data']``; read by phase 2 refit."""
    lvl_joints: Int32[ndarray, "lj"]
    """Joint indices grouped by kinematic depth level; from ``all_level_data``; read by phase 2 refit."""
    lvl_jrow_off: Int32[ndarray, "lj1"]
    """CSR row offsets per joint in ``lvl_joints``; from ``all_level_data``; read by phase 2 refit."""
    row_vid: Int32[ndarray, "nrows"]
    """Permuted ``mid`` vertex index per refit row (sorted per joint after first 2); from ``arm_vids_cat``; read by phase 2 refit."""
    row_subw: Float32[ndarray, "5 nrows"]
    """Subtree bone skinning weights per refit row (slot-major); from ``sub_bw_cat``; read by phase 2 refit."""
    row_subi: Int32[ndarray, "5 nrows"]
    """Subtree bone indices per refit row (slot-major); from ``sub_bi_cat``; read by phase 2 refit."""
    row_nonw: Float32[ndarray, "5 nrows"]
    """Non-subtree bone skinning weights per refit row (slot-major); from ``non_bw_cat``; read by phase 2 refit."""
    row_noni: Int32[ndarray, "5 nrows"]
    """Non-subtree bone indices per refit row (slot-major); from ``non_bi_cat``; read by phase 2 refit."""
    row_sw: Float32[ndarray, "nrows"]
    """Sum of subtree weights per refit row; from ``sub_w_sum_cat``; read by phase 2 refit."""

    # --- Target moments, Gauss-Newton bone pairs & subtrees ---
    bw_off: Int32[ndarray, "26"]
    """CSR joint offsets into ``bw_v``/``bw_w`` for target centroid sums; derived from ``W_np``; read by phase 3 target moments."""
    bw_v: Int32[ndarray, "bw_nnz"]
    """Permuted ``mid`` vertex indices influenced by each bone; derived from ``W_np``; read by phase 3 target moments."""
    bw_w: Float32[ndarray, "bw_nnz"]
    """Skinning weights for ``bw_v``; derived from ``W_np``; read by phase 3 target moments."""
    pair_a: Int32[ndarray, "npairs"]
    """First bone index of each co-occurring skinning bone pair (``a <= b``); derived from ``W_np``; read by CPU identity and phase 3/4."""
    pair_b: Int32[ndarray, "npairs"]
    """Second bone index of each co-occurring skinning bone pair; derived from ``W_np``; read by CPU identity and phase 3/4."""
    pair_off: Int32[ndarray, "npairs1"]
    """CSR vertex offsets per bone pair; derived from ``W_np``; read by CPU identity moment precomputation."""
    pair_v: Int32[ndarray, "pair_nnz"]
    """Permuted ``mid`` vertices weighted by both ``pair_a`` and ``pair_b``; derived from ``W_np``; read by CPU identity."""
    pair_w: Float32[ndarray, "pair_nnz"]
    """Product weights ``W[v, a] * W[v, b]`` for ``pair_v``; derived from ``W_np``; read by CPU identity."""
    r5_off: Int32[ndarray, "26"]
    """CSR joint offsets for root-joint weighted centroid ``mu``; derived from ``joint_cache[0]``; read by CPU identity."""
    r5_v: Int32[ndarray, "r5_nnz"]
    """Permuted ``mid`` vertex indices for root ``mu``; derived from ``joint_cache[0]``; read by CPU identity."""
    r5_w: Float32[ndarray, "r5_nnz"]
    """Subtree bone weights for ``r5_v``; derived from ``joint_cache[0]``; read by CPU identity."""
    binc_off: Int32[ndarray, "26"]
    """CSR incidence offsets mapping each bone to its bone pairs; derived from ``pair_a``/``pair_b``; read by phase 4 GN build."""
    binc_pair: Int32[ndarray, "binc_nnz"]
    """Bone-pair index for each incidence entry; derived from ``pair_a``/``pair_b``; read by phase 4 GN build."""
    binc_role: Int32[ndarray, "binc_nnz"]
    """Role of the bone in ``binc_pair`` (0=first, 1=second, 2=diagonal); derived from ``pair_a``/``pair_b``; read by phase 4 GN build."""
    blk_j: Int32[ndarray, "nblk"]
    """Row joint ``j`` of each upper-triangular 3x3 Gauss-Newton block (``j <= k``); all 325 pairs; read by phase 4 GN build."""
    blk_k: Int32[ndarray, "nblk"]
    """Column joint ``k`` of each upper-triangular 3x3 Gauss-Newton block; all 325 pairs; read by phase 4 GN build."""
    blk_s: Float32[ndarray, "nblk"]
    """Precomputed subtree weight inner product ``sum_v sub_w[j, v] * sub_w[k, v]`` per block; derived from ``W_np``; read by phase 4 GN build."""
    blk_off: Int32[ndarray, "nblk1"]
    """CSR offsets mapping each (j, k) GN block to contributing bone pairs; derived from ancestor chains; read by phase 4 GN build."""
    blk_pair: Int32[ndarray, "blk_nnz"]
    """Bone-pair index contributing to a GN block; derived from ancestor chains; read by phase 4 GN build."""
    blk_orient: Int32[ndarray, "blk_nnz"]
    """Orientation flag (0=as-is, 1=transposed moment) for ``blk_pair``; derived from ancestor chains; read by phase 4 GN build."""
    sub_off: Int32[ndarray, "26"]
    """CSR offsets into ``sub_list`` for each joint's kinematic subtree; derived from ``parents``; read by phase 4 GN build."""
    sub_list: Int32[ndarray, "sub_nnz"]
    """Descendant joint indices (including self) for each joint; derived from ``parents``; read by phase 4 GN build."""

    # --- Sparse 3x3 block Cholesky pattern (children-first p = 24 - j) ---
    chol_diag_slot: Int32[ndarray, "25"]
    """Sparse Cholesky slot index of each diagonal 3x3 block ``(p, p)``; symbolic elimination of ``blk_off``; read by phase 5 GN solve."""
    chol_col_off: Int32[ndarray, "26"]
    """CSR column offsets for strictly lower sparse Cholesky blocks; symbolic elimination of ``blk_off``; read by phase 5 GN solve."""
    chol_col_rows: Int32[ndarray, "cnz"]
    """Row index ``pi > pj`` for each off-diagonal sparse Cholesky block; symbolic elimination of ``blk_off``; read by phase 5 GN solve."""
    chol_col_slots: Int32[ndarray, "cnz"]
    """Flat slot index for each off-diagonal sparse Cholesky block; symbolic elimination of ``blk_off``; read by phase 5 GN solve."""
    chol_pair_off: Int32[ndarray, "cb1"]
    """CSR offsets of prior-column Schur-product slot pairs per Cholesky block; symbolic elimination; read by phase 5 GN solve."""
    chol_pair_a: Int32[ndarray, "cp"]
    """Left operand slot ``(pi, pk)`` in Schur update for each block; symbolic elimination; read by phase 5 GN solve."""
    chol_pair_b: Int32[ndarray, "cp"]
    """Right operand slot ``(pj, pk)`` in Schur update for each block; symbolic elimination; read by phase 5 GN solve."""
    blk_to_chol_slot: Int32[ndarray, "nblk"]
    """Map from dense upper block index (0..324) to sparse Cholesky slot (-1 if structurally zero); symbolic elimination; read by phase 4/5."""

    def __post_init__(self) -> None:
        check_tables(self, CompiledDims.native(), source=f"HandTables({self.side})")

    @property
    def num_mid_verts(self) -> int:
        """Number of ``mid``-LOD vertices (``V``)."""
        return len(self.dn)

    @property
    def num_xlo_verts(self) -> int:
        """Number of ``xlo``-LOD vertices (``X``)."""
        return len(self.x_lbs_n)

    @property
    def rbf_nnz(self) -> int:
        """Total RBF control-vertex entries across all 25 joints."""
        return int(self.rbf_off[-1])

    def runtime_buffers(self) -> tuple[dict[str, ndarray], dict[str, int]]:
        """The flat C-contiguous buffers the native runtimes take by name (every table plus the GPU chunk schedules derived
        from its CSR offsets), and their count table."""
        arrays: dict[str, ndarray] = {f.name: np.ascontiguousarray(v) for f in fields(self) if isinstance(v := getattr(self, f.name), ndarray)}
        schedules: dict[str, Int32[ndarray, "s1"]] = {
            "rbf_c_": self.rbf_off,
            "rs_c_": self.rs_seg_off,
            "m_reg_c_": self.m_reg_off,
            "m_rs_c_": self.m_rs_seg_off,
            "x_reg_c_": self.x_reg_off,
            "x_rs_c_": self.x_rs_seg_off,
            "bw_c_": self.bw_off,
            "rc_": self.lvl_jrow_off,
        }
        for prefix, offsets in schedules.items():
            arrays[f"{prefix}seg"], arrays[f"{prefix}start"], arrays[f"{prefix}len"] = chunk_segments(offsets)
        arrays["blkc_blk"], arrays["blkc_start"], arrays["blkc_len"] = chunk_segments(self.blk_off, size=8)
        level_of_chunk: Int64[ndarray, "c"] = np.searchsorted(self.lvl_joint_off, arrays["rc_seg"], side="right") - 1
        arrays["lvl_chunk_off"] = csr_offsets(np.bincount(level_of_chunk, minlength=len(self.lvl_joint_off) - 1).astype(np.int32))
        counts: dict[str, int] = {
            "rbf_nc": len(arrays["rbf_c_seg"]),
            "rs_nk": len(self.rs_joint),
            "rs_nc": len(arrays["rs_c_seg"]),
            "nrows": len(self.row_vid),
            "bw_nc": len(arrays["bw_c_seg"]),
            "npairs": len(self.pair_a),
            "blkc_n": len(arrays["blkc_blk"]),
            "chol_nblocks": len(self.chol_pair_off) - 1,
            "m_reg_nc": len(arrays["m_reg_c_seg"]),
            "m_rs_nk": len(self.m_rs_joint),
            "m_rs_nc": len(arrays["m_rs_c_seg"]),
            "x_reg_nc": len(arrays["x_reg_c_seg"]),
            "x_rs_nk": len(self.x_rs_joint),
            "x_rs_nc": len(arrays["x_rs_c_seg"]),
        }
        return arrays, counts


def check_tables(tables: HandTables, dims: CompiledDims, *, source: str) -> None:
    """Validate that ``tables`` fit the compiled Mojo kernel dimensions ``dims``."""
    v: int = tables.num_mid_verts
    x: int = tables.num_xlo_verts
    lvl_j: Int32[ndarray, "l"] = np.diff(tables.lvl_joint_off)
    ctrls: Int32[ndarray, "j"] = np.diff(tables.rbf_off)
    checks: tuple[tuple[bool, str], ...] = (
        (len(tables.parents) == dims.num_joints, f"{len(tables.parents)} joints, not {dims.num_joints}"),
        (tables.parents.tolist() == _somafit_mojo.hand_parents(), f"hand tree {tables.parents.tolist()} != kernel {_somafit_mojo.hand_parents()}"),
        (len(tables.joint_names) == dims.num_joints, f"{len(tables.joint_names)} joint names, not {dims.num_joints}"),
        (dims.mid_verts == v, f"{v} {FIT_LOD} vertices, not {dims.mid_verts}"),
        (dims.xlo_verts == x, f"{x} {LOD} vertices, not {dims.xlo_verts}"),
        (len(tables.kept_vids) == dims.kept_verts, f"{len(tables.kept_vids)} kept {FIT_LOD} vertices, not {dims.kept_verts}"),
        (
            tables.l8i.shape[0] == dims.lbs_k and tables.x_lbs_idx.shape == (x, dims.lbs_k),
            f"top skinning of {tables.l8i.shape[0]} and {tables.x_lbs_idx.shape[1]} bones per vertex, not {dims.lbs_k}",
        ),
        (
            tables.row_subw.shape[0] == dims.refit_k and tables.row_nonw.shape[0] == dims.refit_k,
            f"{tables.row_subw.shape[0]} refit weights per row, not {dims.refit_k}",
        ),
        (
            len(lvl_j) == dims.refit_levels and int(lvl_j.max(initial=0)) <= dims.refit_level_joints,
            f"refit levels of {lvl_j.tolist()} joints, not {dims.refit_levels} levels of at most {dims.refit_level_joints}",
        ),
        (
            len(ctrls) == dims.num_joints and bool(((ctrls > 4) & (ctrls <= dims.rbf_max_n)).all()),
            f"RBF control vertices per joint {ctrls.tolist()}, each must be in 5..{dims.rbf_max_n}",
        ),
        (len(tables.pair_a) <= dims.npair_max, f"{len(tables.pair_a)} co-occurring bone pairs, more than {dims.npair_max}"),
        (
            int(tables.xlo_tri.max(initial=0)) < v and int(tables.mano_tri.max(initial=0)) < dims.mano_verts,
            f"mesh transfers index past the {FIT_LOD} level or MANO's {dims.mano_verts} vertices",
        ),
    )
    problems: list[str] = [message for fits, message in checks if not fits]
    if problems:
        raise ValueError(f"{source}: does not fit somafit's compiled kernels: {'; '.join(problems)}")


def check_mano(mano: ManoModel, dims: CompiledDims, *, source: str) -> None:
    """Validate that a loaded ``ManoModel`` fits the compiled Mojo kernel dimensions ``dims``."""
    expected: tuple[tuple[str, ndarray, tuple[int, ...]], ...] = (
        ("v_template", mano.v_template, (dims.mano_verts, 3)),
        ("shapedirs", mano.shapedirs, (dims.mano_verts, 3, dims.num_betas)),
        ("J_regressor", mano.J_regressor, (dims.mano_joints, dims.mano_verts)),
        ("posedirs", mano.posedirs.reshape(dims.mano_verts * 3, -1).T, (dims.mano_pose_features, dims.mano_verts * 3)),
        ("weights", mano.weights, (dims.mano_verts, dims.mano_joints)),
    )
    problems: list[str] = [f"{name} has shape {arr.shape}, not {shape}" for name, arr, shape in expected if arr.shape != shape]
    if problems:
        raise ValueError(f"{source}: does not fit somafit's compiled kernels: {'; '.join(problems)}")


def load_tables(
    path: Path,
    side: Side,
    *,
    expected_soma_hash: str = EXPECTED_SOMA_ASSET_HASH,
) -> HandTables:
    """Load and validate one side's ``HandTables`` from a precomputed ``somafit_tables.safetensors`` file.

    Refuses any file whose layout version, SOMA-X asset hash, compiled dims, or array dtypes/shapes do not match.
    """
    if side not in ("left", "right"):
        raise ValueError(f"{path}: side must be 'left' or 'right', got {side!r}")
    if not path.is_file():
        raise FileNotFoundError(f"somafit tables file not found: {path}")
    try:
        with safe_open(str(path), framework="numpy") as f:
            meta: dict[str, str] | None = f.metadata()
            if not meta:
                raise ValueError(f"{path}: missing safetensors header metadata")
            layout_version: int = int(meta["layout_version"])
            if layout_version != LAYOUT_VERSION:
                raise ValueError(f"{path}: layout_version {layout_version} != expected {LAYOUT_VERSION}")
            soma_asset_hash: str = meta["soma_asset_hash"]
            if soma_asset_hash != expected_soma_hash:
                raise ValueError(f"{path}: soma_asset_hash {soma_asset_hash!r} != expected {expected_soma_hash!r}")
            header_dims: dict[str, int] = orjson.loads(meta["dims"])
            native_dims: dict[str, int] = CompiledDims.native().soma_header_dims()
            if header_dims != native_dims:
                raise ValueError(f"{path}: header dims {header_dims} != compiled dims {native_dims}")
            joint_names: tuple[str, ...] = tuple(orjson.loads(meta[f"joint_names_{side}"]))
            prefix: str = f"{side}."
            payload: dict[str, object] = {
                "side": side,
                "soma_revision": meta["soma_revision"],
                "soma_asset_hash": soma_asset_hash,
                "layout_version": layout_version,
                "joint_names": joint_names,
            }
            for key in list(f.keys()):
                if key.startswith(prefix):
                    payload[key[len(prefix) :]] = f.get_tensor(key)
        return from_dict(HandTables, payload)
    except (SafetensorError, SerdeError, orjson.JSONDecodeError, KeyError) as error:
        raise ValueError(f"{path} ({side} hand): invalid somafit tables: {error}") from error
