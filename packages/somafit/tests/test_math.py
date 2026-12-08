"""The Mojo 3x3 rotation fit and matrix-to-axis-angle on their edge cases (one source for the CPU and the GPU; run here on
the CPU)."""

from __future__ import annotations

import numpy as np
from jaxtyping import Float32, Float64
from numpy import ndarray
from scipy.spatial.transform import Rotation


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
