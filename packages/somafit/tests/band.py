"""The accuracy band somafit keeps against upstream (``upstream.UpstreamFitter``), per frame, on the same input in the same process.

The decided band: ``fit_error_mm`` and the joint error (``HandFitter.joint_error_mm``, offset removed, mean over MANO's
21 joints) at most 1 % + 0.01 mm above upstream's (lower is allowed); XLO vertices and joints within 0.1 mm of
upstream's at the p99 of one fit call; and a frame upstream trusts (``fit_error <= 3 mm``) stays trusted. Two additions
(README, Accuracy band): guards on the root translation and on the rotations, which the decided rules never read, and
``TRUST_NOISE_MM``.
"""

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float32, Float64
from numpy import ndarray
from scipy.spatial.transform import Rotation

from somafit.fitter import Fitted, HandFitter

RELATIVE: float = 0.01
"""Allowed relative excess of fit_error_mm and the joint error over upstream's."""
ABSOLUTE_MM: float = 0.01
"""Allowed absolute excess, mm."""
P99_MM: float = 0.1
"""Largest p99 distance of XLO vertices and of joints to upstream's, mm."""
ROTATION_P99_DEG: float = 1.0
"""Largest p99 angle between somafit's joint rotations and upstream's (local axis-angle and world frames, all 25 joints), deg.

Not part of the decided band: a guard against wrong rotations or root translations (world instead of local, an axis-angle
sign error) that the vertex, joint and error rules never read. Real hands differ by < 0.03 deg."""
TRUST_MM: float = 3.0
"""The trust bar (``dataforge.soma_x.MAX_MEDIAN_ERROR_MM``): a frame upstream trusts must stay trusted."""
TRUST_NOISE_MM: float = 0.002
"""A flip counts only when somafit moved the frame's error by more than this. Upstream's own fit_error moves by up to
0.0007 mm between instances (atomic sums), and a fast fit's by up to 0.0014 mm (60 real noisy 1025-frame cases): a frame
upstream puts within that of 3 mm lands on either side of the bar by rounding alone, upstream against itself too."""


def angle_deg(a: Float64[ndarray, "*b 3 3"], b: Float64[ndarray, "*b 3 3"]) -> Float64[ndarray, "*b"]:
    """Angle between two rotations, degrees, from ``|a - b|_F = 2 sqrt(2) sin(angle / 2)``: well conditioned at small angles,
    where ``arccos`` of the trace turns float32 rounding in the matrices into tenths of a degree."""
    chord = np.linalg.norm(a - b, axis=(-2, -1)) / (2.0 * np.sqrt(2.0))
    return np.degrees(2.0 * np.arcsin(np.clip(chord, 0.0, 1.0)))


@dataclass(frozen=True, slots=True)
class BandReport:
    """How somafit's fit of n frames compares with upstream's."""

    fit_error_excess_mm: Float64[ndarray, "n"]
    """``new - (ref * 1.01 + 0.01)``: positive is out of band."""
    joint_error_excess_mm: Float64[ndarray, "n"]
    """The same for the joint error."""
    vertex_p99_mm: float
    """p99 over frames x XLO vertices of the distance to upstream's vertex."""
    joint_p99_mm: float
    """p99 over frames x joints of the distance to upstream's joint."""
    root_p99_mm: float
    """p99 over frames of the distance to upstream's root translation."""
    rotation_p99_deg: float
    """p99 over frames x joints of the angle between the local rotations (``Fitted.rotations``, axis-angle) and upstream's."""
    joint_rotation_p99_deg: float
    """p99 over frames x joints of the angle between the world joint frames (``Fitted.joint_rotations``) and upstream's."""
    trust_flips: Bool[ndarray, "n"]
    """Frames upstream trusts (fit error <= 3 mm) that somafit puts above 3 mm, by more than ``TRUST_NOISE_MM`` over upstream."""

    @property
    def ok(self) -> bool:
        """Every frame and both percentiles in band."""
        return bool(
            (self.fit_error_excess_mm <= 0.0).all()
            and (self.joint_error_excess_mm <= 0.0).all()
            and self.vertex_p99_mm <= P99_MM
            and self.joint_p99_mm <= P99_MM
            and self.root_p99_mm <= P99_MM
            and self.rotation_p99_deg <= ROTATION_P99_DEG
            and self.joint_rotation_p99_deg <= ROTATION_P99_DEG
            and not self.trust_flips.any()
        )

    def summary(self) -> str:
        """One line: the worst excess of each rule and the flip count."""
        return (
            f"fit_error worst excess {self.fit_error_excess_mm.max():+.4f} mm, joint_error worst excess {self.joint_error_excess_mm.max():+.4f} mm, "
            f"vertex p99 {self.vertex_p99_mm:.4f} mm, joint p99 {self.joint_p99_mm:.4f} mm, root p99 {self.root_p99_mm:.4f} mm, "
            f"rotation p99 {self.rotation_p99_deg:.4f} deg, joint rotation p99 {self.joint_rotation_p99_deg:.4f} deg, "
            f"trust flips {int(self.trust_flips.sum())}"
        )


def compare(new: Fitted, ref: Fitted, *, new_joint_error_mm: Float32[ndarray, "n"], ref_joint_error_mm: Float32[ndarray, "n"]) -> BandReport:
    """The band for one hand's fit: ``new`` (somafit) against ``ref`` (upstream), same input.

    Args:
        new: somafit's fit.
        ref: Upstream's fit of the same frames.
        new_joint_error_mm: Float32[ndarray, "n"] the joint error of ``new`` per frame (``HandFitter.joint_error_mm``,
            offset removed, mean over MANO's 21 joints).
        ref_joint_error_mm: Float32[ndarray, "n"] the same of ``ref``.
    """
    new_fit: Float64[ndarray, "n"] = new.fit_error_mm.astype(np.float64)
    ref_fit: Float64[ndarray, "n"] = ref.fit_error_mm.astype(np.float64)
    new_joint: Float64[ndarray, "n"] = new_joint_error_mm.astype(np.float64)
    ref_joint: Float64[ndarray, "n"] = ref_joint_error_mm.astype(np.float64)
    vertex_mm: Float32[ndarray, "n v"] = np.linalg.norm(new.vertices - ref.vertices, axis=-1) * 1000.0
    joint_mm: Float32[ndarray, "n j"] = np.linalg.norm(new.joints - ref.joints, axis=-1) * 1000.0
    root_mm: Float32[ndarray, "n"] = np.linalg.norm(new.root_translation - ref.root_translation, axis=-1) * 1000.0
    local_new: Float64[ndarray, "n j 3 3"] = (
        Rotation.from_rotvec(new.rotations.reshape(-1, 3).astype(np.float64)).as_matrix().reshape(*new.rotations.shape, 3)
    )
    local_ref: Float64[ndarray, "n j 3 3"] = (
        Rotation.from_rotvec(ref.rotations.reshape(-1, 3).astype(np.float64)).as_matrix().reshape(*ref.rotations.shape, 3)
    )
    return BandReport(
        fit_error_excess_mm=new_fit - (ref_fit * (1.0 + RELATIVE) + ABSOLUTE_MM),
        joint_error_excess_mm=new_joint - (ref_joint * (1.0 + RELATIVE) + ABSOLUTE_MM),
        vertex_p99_mm=float(np.percentile(vertex_mm, 99)),
        joint_p99_mm=float(np.percentile(joint_mm, 99)),
        root_p99_mm=float(np.percentile(root_mm, 99)),
        rotation_p99_deg=float(np.percentile(angle_deg(local_new, local_ref), 99)),
        joint_rotation_p99_deg=float(np.percentile(angle_deg(new.joint_rotations.astype(np.float64), ref.joint_rotations.astype(np.float64)), 99)),
        trust_flips=(ref_fit <= TRUST_MM) & ~(new_fit <= TRUST_MM) & (new_fit - ref_fit > TRUST_NOISE_MM),
    )


def check(fitter: HandFitter, new: Fitted, ref: Fitted, keypoints: Float32[ndarray, "n 21 3"]) -> BandReport:
    """``compare`` of one hand's fit against upstream's on the same frames, with the joint errors of ``fitter`` (the fitter of
    that side) against the source's 21 joints ``keypoints``."""
    return compare(new, ref, new_joint_error_mm=fitter.joint_error_mm(new, keypoints), ref_joint_error_mm=fitter.joint_error_mm(ref, keypoints))
