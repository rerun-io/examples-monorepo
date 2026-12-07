"""somafit's accuracy band rules on synthetic fits (no GPU): what passes, what fails, the trust flip, and the joint error."""

import dataclasses

import numpy as np
from jaxtyping import Float32, Float64, Int64
from numpy import ndarray
from scipy.spatial.transform import Rotation

from somafit import Fitted
from somafit.band import BandReport, compare
from somafit.mano import joint_errors


def fit(frames: int, seed: int) -> tuple[Fitted, Float32[ndarray, "n"]]:
    """A random fit and a joint error per frame."""
    rng = np.random.default_rng(seed)
    fitted = Fitted(
        rotations=np.zeros((frames, 25, 3), dtype=np.float32),
        root_translation=rng.normal(size=(frames, 3)).astype(np.float32),
        vertices=rng.normal(scale=0.05, size=(frames, 134, 3)).astype(np.float32),
        joints=rng.normal(scale=0.05, size=(frames, 25, 3)).astype(np.float32),
        joint_rotations=np.broadcast_to(np.eye(3, dtype=np.float32), (frames, 25, 3, 3)).copy(),
        fit_error_mm=rng.uniform(0.5, 2.9, size=frames).astype(np.float32),
    )
    return fitted, rng.uniform(0.5, 2.0, size=frames).astype(np.float32)


def against(new: Fitted, ref: Fitted, joint_error: Float32[ndarray, "n"], new_joint_error: Float32[ndarray, "n"] | None = None) -> BandReport:
    return compare(new, ref, new_joint_error_mm=joint_error if new_joint_error is None else new_joint_error, ref_joint_error_mm=joint_error)


def test_a_fit_is_in_band_with_itself_and_with_a_more_accurate_one() -> None:
    ref, joint_error = fit(50, 0)
    assert against(ref, ref, joint_error).ok
    better = dataclasses.replace(ref, fit_error_mm=(ref.fit_error_mm * 0.5).astype(np.float32))
    assert against(better, ref, joint_error, (joint_error * 0.5).astype(np.float32)).ok


def test_a_worse_fit_or_joint_error_or_moved_vertices_leave_the_band() -> None:
    ref, joint_error = fit(50, 1)
    worse = dataclasses.replace(ref, fit_error_mm=(ref.fit_error_mm * 1.01 + 0.02).astype(np.float32))
    assert not against(worse, ref, joint_error).ok
    assert not against(ref, ref, joint_error, (joint_error * 1.01 + 0.02).astype(np.float32)).ok
    moved = dataclasses.replace(ref, vertices=(ref.vertices + np.float32(0.0002)).astype(np.float32))
    report = against(moved, ref, joint_error)
    assert not report.ok and report.vertex_p99_mm > 0.1


def test_a_trusted_frame_must_stay_trusted_unless_it_moved_by_noise_alone() -> None:
    ref, joint_error = fit(4, 2)
    ref = dataclasses.replace(ref, fit_error_mm=np.array([2.995, 2.9995, 1.0, 1.0], dtype=np.float32))
    # frame 0 moves 5 um across the bar: a flip; frame 1 moves 1 um, within upstream's own noise: not a flip
    flipped = dataclasses.replace(ref, fit_error_mm=np.array([3.0001, 3.0005, 1.0, 1.0], dtype=np.float32))
    report = against(flipped, ref, joint_error)
    assert report.trust_flips.tolist() == [True, False, False, False] and not report.ok


def test_wrong_rotations_or_root_translation_leave_the_band() -> None:
    ref, joint_error = fit(20, 3)
    turned = dataclasses.replace(ref, rotations=np.full_like(ref.rotations, 0.05))  # about 5 deg on every joint
    report = against(turned, ref, joint_error)
    assert not report.ok and report.rotation_p99_deg > 1.0
    shifted = dataclasses.replace(ref, root_translation=(ref.root_translation + np.float32(0.001)).astype(np.float32))
    report = against(shifted, ref, joint_error)
    assert not report.ok and report.root_p99_mm > 0.1
    world = np.broadcast_to(np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32), ref.joint_rotations.shape).copy()
    report = against(dataclasses.replace(ref, joint_rotations=world), ref, joint_error)
    assert report.joint_rotation_p99_deg > 89.0 and not report.ok


def test_joint_errors_remove_a_constant_offset_in_each_bone_frame_and_keep_what_moves() -> None:
    rng: np.random.Generator = np.random.default_rng(0)
    frames, joints = 40, 4
    parents: Int64[ndarray, "j"] = np.array([0, 0, 1, 2])
    rotations: Float32[ndarray, "n j 3 3"] = (
        Rotation.random(frames * joints, random_state=1).as_matrix().reshape(frames, joints, 3, 3).astype(np.float32)
    )
    positions: Float32[ndarray, "n j 3"] = rng.normal(size=(frames, joints, 3)).astype(np.float32)
    carried: list[int] = [0, 1, 2, 3]
    offsets: Float64[ndarray, "4 3"] = np.array([[0.02, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.005], [0.003, 0.003, 0.0]])
    frames_of: Float32[ndarray, "n 4 3 3"] = rotations[:, parents[carried]]
    keypoints: Float32[ndarray, "n 4 3"] = (positions[:, carried] + np.einsum("nkij,kj->nki", frames_of, offsets)).astype(np.float32)

    removed, found = joint_errors(positions, rotations, parents, carried, keypoints)

    assert np.allclose(np.linalg.norm(keypoints - positions[:, carried], axis=-1), np.linalg.norm(offsets, axis=1), atol=1e-6), (
        "raw = the rigs' offset"
    )
    assert np.allclose(removed, 0.0, atol=1e-3) and np.allclose(found, offsets, atol=1e-6)
    keypoints[7, 2, 0] += np.float32(0.004)  # a frame where the fit misses one joint by 4 mm
    moved, _ = joint_errors(positions, rotations, parents, carried, keypoints)
    assert abs(moved[7, 2] - 4.0) < 0.01 and moved[np.arange(frames) != 7].max() < 1e-3


def test_a_missing_keypoint_leaves_only_its_frame_unscored() -> None:
    """One NaN keypoint used to make that joint's median offset NaN and with it every frame's 21-joint mean: three matching
    frames scored [nan, nan, nan]. The offsets come from the finite frames; the incomplete frame alone is unscored."""
    rng: np.random.Generator = np.random.default_rng(4)
    frames, joints = 3, 25
    parents: Int64[ndarray, "j"] = np.array([0, 0, 1, 2, 3, 0, 5, 6, 7, 8, 0, 10, 11, 12, 13, 0, 15, 16, 17, 18, 0, 20, 21, 22, 23])
    carried: list[int] = [0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24]
    rotations: Float32[ndarray, "n j 3 3"] = (
        Rotation.random(frames * joints, random_state=5).as_matrix().reshape(frames, joints, 3, 3).astype(np.float32)
    )
    positions: Float32[ndarray, "n j 3"] = rng.normal(scale=0.05, size=(frames, joints, 3)).astype(np.float32)
    offsets: Float32[ndarray, "21 3"] = rng.normal(scale=0.01, size=(21, 3)).astype(np.float32)
    keypoints: Float32[ndarray, "n 21 3"] = (positions[:, carried] + np.einsum("nkij,kj->nki", rotations[:, parents[carried]], offsets)).astype(
        np.float32
    )
    keypoints[1, 0, 0] = np.nan

    removed, found = joint_errors(positions, rotations, parents, carried, keypoints)
    per_frame: Float32[ndarray, "n"] = removed.mean(axis=1)

    assert np.isnan(per_frame[1]) and np.allclose(per_frame[[0, 2]], 0.0, atol=1e-3), per_frame
    assert np.isnan(removed[1, 0]) and np.isfinite(removed[1, 1:]).all(), "only the missing joint of that frame is unscored"
    assert np.allclose(found, offsets, atol=1e-6)

    keypoints[:, 5] = np.nan  # a joint without a single observation stays unscored, and so does every 21-joint mean
    removed, found = joint_errors(positions, rotations, parents, carried, keypoints)
    assert np.isnan(found[5]).all() and np.isnan(removed[:, 5]).all() and np.isnan(removed.mean(axis=1)).all()
    assert np.isfinite(removed[[0, 2]][:, [k for k in range(21) if k != 5]]).all()
