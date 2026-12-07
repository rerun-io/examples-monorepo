"""The math under somafit's kernels: the moment form of the Gauss-Newton normal equations, the table helpers, and the Mojo
3x3 rotation fit and matrix-to-axis-angle on the CPU (unit) and the GPU (integration)."""

from __future__ import annotations

import numpy as np
import pytest
from helpers import needs
from jaxtyping import Float32, Float64
from numpy import ndarray
from scipy.spatial.transform import Rotation


def test_algebraic_moment_normal_equations_match_dense_formula() -> None:
    """Verify the bone-pair moment formula for JtJ and Jte matches dense Jacobian assembly to machine precision."""
    rng: np.random.Generator = np.random.default_rng(7)
    n_verts: int = 128
    n_joints: int = 25
    parents: list[int] = [0, 0, 1, 2, 3, 0, 5, 6, 7, 8, 0, 10, 11, 12, 13, 0, 15, 16, 17, 18, 0, 20, 21, 22, 23]
    A: Float64[ndarray, "25 25"] = np.zeros((n_joints, n_joints), dtype=np.float64)
    for k in range(n_joints):
        cur: int = k
        while True:
            A[cur, k] = 1.0
            if parents[cur] == cur:
                break
            cur = parents[cur]

    W: Float64[ndarray, "v 25"] = np.zeros((n_verts, n_joints), dtype=np.float64)
    for v in range(n_verts):
        bones = rng.choice(n_joints, size=3, replace=False)
        ws = rng.uniform(0.1, 1.0, size=3)
        W[v, bones] = ws / ws.sum()

    v_bind: Float64[ndarray, "v 3"] = rng.normal(size=(n_verts, 3))
    target: Float64[ndarray, "v 3"] = rng.normal(size=(n_verts, 3))
    R_D: Float64[ndarray, "25 3 3"] = rng.normal(size=(n_joints, 3, 3))
    t_D: Float64[ndarray, "25 3"] = rng.normal(size=(n_joints, 3))
    c: Float64[ndarray, "25 3"] = rng.normal(size=(n_joints, 3))

    p_world: Float64[ndarray, "25 v 3"] = np.einsum("jmn,vn->jvm", R_D, v_bind) + t_D[:, None, :]
    v_curr: Float64[ndarray, "v 3"] = np.einsum("vj,jvm->vm", W, p_world)
    res: Float64[ndarray, "v 3"] = target - v_curr
    AW: Float64[ndarray, "25 v"] = A @ W.T
    AWP: Float64[ndarray, "25 v 3"] = np.einsum("jk,vk,kvm->jvm", A, W, p_world)
    q: Float64[ndarray, "25 v 3"] = AWP - AW[:, :, None] * c[:, None, :]
    Jte_ref: Float64[ndarray, "25 3"] = np.cross(q, res[None, :, :]).sum(axis=1)
    dot_sum: Float64[ndarray, "25 25"] = np.einsum("jvm,kvm->jk", q, q)
    outer_sum: Float64[ndarray, "25 25 3 3"] = np.einsum("jvn,kvm->jkmn", q, q)
    JtJ_ref: Float64[ndarray, "75 75"] = (dot_sum[:, :, None, None] * np.eye(3) - outer_sum).transpose(0, 2, 1, 3).reshape(75, 75)

    S0: Float64[ndarray, "25 25"] = W.T @ W
    S1: Float64[ndarray, "25 25 3"] = np.einsum("va,vb,vd->abd", W, W, v_bind)
    S2: Float64[ndarray, "25 25 3 3"] = np.einsum("va,vb,vd,ve->abde", W, W, v_bind, v_bind)
    T1: Float64[ndarray, "25 3"] = np.einsum("va,vd->ad", W, target)
    T2: Float64[ndarray, "25 3 3"] = np.einsum("va,vd,ve->ade", W, v_bind, target)

    RS1: Float64[ndarray, "25 25 3"] = np.einsum("amn,abn->abm", R_D, S1)
    m_ab: Float64[ndarray, "25 25 3"] = RS1 + S0[:, :, None] * t_D[:, None, :]
    C_ab: Float64[ndarray, "25 25 3 3"] = (
        np.einsum("amr,abrs,bns->abmn", R_D, S2, R_D)
        + np.einsum("abm,bn->abmn", RS1, t_D)
        + np.einsum("am,ban->abmn", t_D, RS1)
        + S0[:, :, None, None] * np.einsum("am,bn->abmn", t_D, t_D)
    )
    U: Float64[ndarray, "25 25 3 3"] = np.einsum("ja,kb,abmn->jkmn", A, A, C_ab)
    Vm: Float64[ndarray, "25 25 3"] = np.einsum("ja,kb,abm->jkm", A, A, m_ab)
    Wjk: Float64[ndarray, "25 25"] = A @ S0 @ A.T

    outer_m: Float64[ndarray, "25 25 3 3"] = (
        U.transpose(1, 0, 2, 3)
        - np.einsum("km,jkn->jkmn", c, Vm)
        - np.einsum("kjm,jn->jkmn", Vm, c)
        + Wjk[:, :, None, None] * np.einsum("km,jn->jkmn", c, c)
    )
    tr_outer: Float64[ndarray, "25 25"] = np.trace(outer_m, axis1=-2, axis2=-1)
    JtJ_alg: Float64[ndarray, "75 75"] = (tr_outer[:, :, None, None] * np.eye(3) - outer_m).transpose(0, 2, 1, 3).reshape(75, 75)

    M_a: Float64[ndarray, "25 3 3"] = np.einsum("amr,arn->amn", R_D, T2) + np.einsum("am,an->amn", t_D, T1)
    MT: Float64[ndarray, "25 3 3"] = np.einsum("ja,amn->jmn", A, M_a)
    TT: Float64[ndarray, "25 3"] = A @ T1
    Q_res: Float64[ndarray, "25 3 3"] = MT - np.einsum("jm,jn->jmn", c, TT) - (U[:, 0, :, :] - np.einsum("jm,jn->jmn", c, Vm[0, :, :]))
    Jte_alg: Float64[ndarray, "25 3"] = np.stack(
        [Q_res[:, 1, 2] - Q_res[:, 2, 1], Q_res[:, 2, 0] - Q_res[:, 0, 2], Q_res[:, 0, 1] - Q_res[:, 1, 0]],
        axis=-1,
    )

    assert np.allclose(JtJ_alg, JtJ_ref, atol=1e-10, rtol=1e-10)
    assert np.allclose(Jte_alg, Jte_ref, atol=1e-10, rtol=1e-10)


def test_static_table_chunk_and_group_helpers() -> None:
    """Verify CSR chunking, contiguous skin grouping, and symbolic sparse Cholesky helpers."""
    from somafit._skin_tables import _build_skin_groups
    from somafit._solver_tables import _build_sparse_chol_pattern
    from somafit._table_layout import chunk_segments, csr_offsets

    off = csr_offsets(np.array([0, 5, 130, 1], dtype=np.int32))
    assert off.tolist() == [0, 0, 5, 135, 136]
    seg, start, length = chunk_segments(off, size=128)
    assert seg.tolist() == [1, 2, 2, 3]
    assert start.tolist() == [0, 5, 133, 135]
    assert length.tolist() == [5, 128, 2, 1]

    cnts = np.array([1, 1, 2, 2, 1], dtype=np.int32)
    idx_sm = np.array([[0, 0, 1, 1, 2], [0, 0, 3, 3, 0]], dtype=np.int32)
    g_start, g_len, g_k, g_bones = _build_skin_groups(cnts, idx_sm, 2)
    assert g_start.tolist() == [0, 2, 4]
    assert g_len.tolist() == [2, 2, 1]
    assert g_k.tolist() == [1, 2, 1]
    assert g_bones[1].tolist() == [1, 3]

    # Diagonal-only 25-joint graph yields exactly 25 sparse Cholesky blocks
    blk_j = np.arange(25, dtype=np.int32)
    blk_k = np.arange(25, dtype=np.int32)
    blk_off = np.arange(26, dtype=np.int32)
    chol = _build_sparse_chol_pattern(blk_j, blk_k, blk_off)
    assert chol.nblocks == 25


def _make_kabsch_test_matrices() -> Float32[ndarray, "n 3 3"]:
    rng: np.random.Generator = np.random.default_rng(11)
    mats: list[ndarray] = [rng.normal(size=(500, 3, 3)).astype(np.float32)]
    reflected = rng.normal(size=(200, 3, 3)).astype(np.float32)
    reflected[:, :, 2] *= -1.0
    mats.append(reflected)
    u = rng.normal(size=(50, 3, 2)).astype(np.float32)
    v = rng.normal(size=(50, 2, 3)).astype(np.float32)
    mats.append(u @ v)
    mats.append(rng.normal(size=(50, 3, 1)).astype(np.float32) @ rng.normal(size=(50, 1, 3)).astype(np.float32))
    mats.append(np.zeros((10, 3, 3), dtype=np.float32))
    return np.ascontiguousarray(np.concatenate(mats, axis=0), dtype=np.float32)


def _check_kabsch_results(H_np: Float32[ndarray, "n 3 3"], R_out: Float32[ndarray, "n 3 3"]) -> None:
    eye3: Float32[ndarray, "3 3"] = np.eye(3, dtype=np.float32)
    ortho_err: float = float(np.abs(np.matmul(R_out.transpose(0, 2, 1), R_out) - eye3).max())
    dets: Float32[ndarray, "n"] = np.linalg.det(R_out)
    assert ortho_err < 1e-5
    assert np.allclose(dets, 1.0, atol=1e-5)

    U, _, Vh = np.linalg.svd(H_np.astype(np.float64))
    R_ref = U @ Vh
    neg = np.linalg.det(R_ref) < 0
    U[neg, :, 2] *= -1.0
    R_ref = (U @ Vh).astype(np.float32)
    tr_out = np.einsum("nij,nij->n", R_out, H_np)
    tr_ref = np.einsum("nij,nij->n", R_ref, H_np)
    assert np.allclose(tr_out, tr_ref, atol=1e-4, rtol=1e-4)


def _make_rotvec_test_matrices() -> Float32[ndarray, "n 3 3"]:
    rng: np.random.Generator = np.random.default_rng(19)
    rots: list[ndarray] = [Rotation.random(2000, random_state=rng).as_matrix()]
    axes: Float64[ndarray, "300 3"] = rng.normal(size=(300, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    small_angles = np.concatenate([np.zeros(20), np.logspace(-7, -2, 140), np.pi - np.logspace(-6, -2, 140)])
    rots.append(Rotation.from_rotvec(axes * small_angles[:, None]).as_matrix())
    return np.ascontiguousarray(np.concatenate(rots, axis=0), dtype=np.float32)


def _check_rotvec_results(R_np: Float32[ndarray, "n 3 3"], rv_out: Float32[ndarray, "n 3"]) -> None:
    rv_ref: Float32[ndarray, "n 3"] = Rotation.from_matrix(R_np.astype(np.float64), assume_valid=True).as_rotvec().astype(np.float32)
    R_from_out = Rotation.from_rotvec(rv_out.astype(np.float64)).as_matrix()
    R_from_ref = Rotation.from_rotvec(rv_ref.astype(np.float64)).as_matrix()
    assert np.abs(R_from_out - R_from_ref).max() < 1e-5
    non_pi = np.linalg.norm(rv_ref, axis=-1) < (np.pi - 1e-3)
    assert np.abs(rv_out[non_pi] - rv_ref[non_pi]).max() < 2e-5


def test_every_host_slot_names_a_fitter_buffer_or_a_field_of_one_table_group() -> None:
    """The runtimes take one host buffer per ``host_slots()`` name (``slots.mojo``; the arena's slots first); the fitter
    finds each by name, among its own buffers or as the field of exactly one table group (``StaticHandTables.table``), so a
    name it cannot resolve fails here rather than as a wrong binding."""
    from somafit import _somafit_mojo
    from somafit._skin_tables import SkinTables
    from somafit._solver_tables import SolverTables
    from somafit._transfer_tables import TransferTables

    names: list[str] = _somafit_mojo.host_slots()
    assert len(names) == len(set(names)) and names[: len(_somafit_mojo.arena_slots())] == _somafit_mojo.arena_slots()
    own: set[str] = {"betas", "shaped", "mano_J", "tips", "rest0", "rest0x", "rest", "rest4", "bind", "binv", "bind_lt", "restx",
                     "bindx", "bindx_inv", "bindx_lt", "moments", "mu", "rbf_val", "rbf_A"}  # fmt: skip
    groups: list[set[str]] = [set(group.__dataclass_fields__) for group in (TransferTables, SkinTables, SolverTables)]
    for name in names:
        if name not in own:
            assert sum(name.split(".")[0] in fields for fields in groups) == 1, name


def test_mojo_kabsch_svd3_cpu_matches_svd() -> None:
    """Pure CPU unit test of Mojo Jacobi Kabsch SVD3 (no GPU required)."""
    from somafit import _somafit_mojo

    H_np = _make_kabsch_test_matrices()
    R_cpu: Float32[ndarray, "n 3 3"] = np.empty_like(H_np)
    _somafit_mojo.test_kabsch_svd3_cpu(int(H_np.ctypes.data), int(R_cpu.ctypes.data), len(H_np))
    _check_kabsch_results(H_np, R_cpu)


def test_mojo_kabsch_svd3_cpu_float32_error_scales_with_the_second_singular_value() -> None:
    """The float32 one-sided Jacobi keeps R within a few eps / s2 of the float64 SVD of the same H (s1 = 1): a two-sided
    Jacobi on H^T H in float32 would lose eps / s2^2, 0.1 rad at s2 = 1e-3."""
    from somafit import _somafit_mojo

    rng: np.random.Generator = np.random.default_rng(5)
    n: int = 2000
    U: Float64[ndarray, "n 3 3"] = Rotation.random(n, random_state=rng).as_matrix()
    V: Float64[ndarray, "n 3 3"] = Rotation.random(n, random_state=rng).as_matrix()
    for s2, s3 in ((0.5, 0.2), (1e-2, 1e-3), (1e-3, 0.0), (0.5, -0.4)):
        H: Float32[ndarray, "n 3 3"] = np.ascontiguousarray(((U * np.array([1.0, s2, s3])) @ V.transpose(0, 2, 1)).astype(np.float32))
        R: Float32[ndarray, "n 3 3"] = np.empty_like(H)
        _somafit_mojo.test_kabsch_svd3_cpu(int(H.ctypes.data), int(R.ctypes.data), n)
        u, _, vh = np.linalg.svd(H.astype(np.float64))
        u[:, :, 2] *= np.sign(np.linalg.det(u @ vh))[:, None]
        angle: Float64[ndarray, "n"] = np.linalg.norm(Rotation.from_matrix(R.astype(np.float64) @ (u @ vh).transpose(0, 2, 1)).as_rotvec(), axis=1)
        assert angle.max() < 4.0 * float(np.finfo(np.float32).eps) / s2 + 1e-6, (s2, s3, angle.max())


def test_mojo_mat3_to_rotvec_cpu_matches_scipy() -> None:
    """Pure CPU unit test of Mojo float32 Shepperd matrix -> rotvec (no GPU required)."""
    from somafit import _somafit_mojo

    R_np = _make_rotvec_test_matrices()
    rv_cpu: Float32[ndarray, "n 3"] = np.empty((len(R_np), 3), dtype=np.float32)
    _somafit_mojo.test_mat3_to_rotvec_cpu(int(R_np.ctypes.data), int(rv_cpu.ctypes.data), len(R_np))
    _check_rotvec_results(R_np, rv_cpu)


@pytest.mark.integration
def test_mojo_kabsch_svd3_gpu_matches_svd() -> None:
    """Verify Mojo GPU Jacobi Kabsch SVD3 across random, reflected, rank-deficient, and zero matrices."""
    needs("gpu")
    from somafit import _somafit_mojo

    H_np = _make_kabsch_test_matrices()
    R_np: Float32[ndarray, "n 3 3"] = np.empty_like(H_np)
    _somafit_mojo.test_kabsch_svd3(H_np.ctypes.data, R_np.ctypes.data, len(H_np))
    _check_kabsch_results(H_np, R_np)


@pytest.mark.integration
def test_mojo_mat3_to_rotvec_gpu_matches_scipy() -> None:
    """Verify Mojo GPU float32 Shepperd matrix -> rotvec matches SciPy across tiny, general, and near-pi angles."""
    needs("gpu")
    from somafit import _somafit_mojo

    R_np = _make_rotvec_test_matrices()
    rv_np: Float32[ndarray, "n 3"] = np.empty((len(R_np), 3), dtype=np.float32)
    _somafit_mojo.test_mat3_to_rotvec(R_np.ctypes.data, rv_np.ctypes.data, len(R_np))
    _check_rotvec_results(R_np, rv_np)
