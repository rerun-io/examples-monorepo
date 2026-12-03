"""Batched helpers for projecting points through Kannala–Brandt fisheye models."""

import math
from collections.abc import Sequence
from dataclasses import astuple, dataclass

import numpy as np
from einops import rearrange
from jaxtyping import Bool, Complex128, Float, Float64
from numpy import ndarray

from simplecv.camera_parameters import Fisheye62Parameters, Intrinsics, KannalaBrandtDistortion, apply_radial_tangential_distortion
from simplecv.sensors.camera.base_camera import pixels_in_image, world_to_cam_batched


def arctan_cam_to_image_batched(
    xyz_cam: Float[ndarray, "n_frames n_views n_points 3"],
    K: Float[ndarray, "n_views 3 3"],
) -> Float[ndarray, "n_frames n_views n_points 2"]:
    """Map camera-frame points onto the image plane using the Kannala–Brandt arctan model.

    Args:
        xyz_cam: Camera-space coordinates ``[n_frames, n_views, n_points, 3]``.
        K: Intrinsic matrices per view ``[n_views, 3, 3]``.

    Returns:
        Undistorted pixel coordinates ``[n_frames, n_views, n_points, 2]`` produced by the arctan
        parameterisation (prior to applying the polynomial distortion terms).
    """

    x_cam: Float[ndarray, "n_frames n_views n_points"] = xyz_cam[..., 0]
    y_cam: Float[ndarray, "n_frames n_views n_points"] = xyz_cam[..., 1]
    z_cam: Float[ndarray, "n_frames n_views n_points"] = xyz_cam[..., 2]

    r_xy: Float[ndarray, "n_frames n_views n_points"] = np.sqrt(x_cam * x_cam + y_cam * y_cam)
    eps: float = float(2.0**-128)
    denom: Float[ndarray, "n_frames n_views n_points"] = np.maximum(r_xy, eps)
    theta: Float[ndarray, "n_frames n_views n_points"] = np.arctan2(r_xy, z_cam)
    scale: Float[ndarray, "n_frames n_views n_points"] = theta / denom

    xy_cam: Float[ndarray, "n_frames n_views n_points 2"] = np.zeros_like(xyz_cam[..., :2])
    xy_cam[..., 0] = x_cam * scale
    xy_cam[..., 1] = y_cam * scale

    ones: Float[ndarray, "n_frames n_views n_points 1"] = np.ones_like(scale)[..., None]
    xy_cam_hom: Float[ndarray, "n_frames n_views n_points 3"] = np.concatenate([xy_cam, ones], axis=-1)

    xy_cam_hom_batched: Float[ndarray, "n_frames n_views 3 n_points"] = rearrange(
        xy_cam_hom, "n_frames n_views n_points xyz -> n_frames n_views xyz n_points"
    )
    K_batched: Float[ndarray, "1 n_views 3 3"] = rearrange(K, "n_views n m -> 1 n_views n m")
    uv_hom: Float[ndarray, "n_frames n_views 3 n_points"] = K_batched @ xy_cam_hom_batched
    uv_hom = rearrange(uv_hom, "n_frames n_views xyz n_points -> n_frames n_views n_points xyz")

    denom_uv: Float[ndarray, "n_frames n_views n_points 1"] = uv_hom[..., 2:3]
    denom_safe: Float[ndarray, "n_frames n_views n_points 1"] = np.where(
        np.abs(denom_uv) < eps, np.sign(denom_uv) * eps, denom_uv
    )
    uv: Float[ndarray, "n_frames n_views n_points 2"] = uv_hom[..., :2] / denom_safe

    return uv


def apply_kannala_brandt_distortion_batch(
    uv_stack: Float[ndarray, "n_frames n_views n_kpts 2"],
    intrinsics_stack: Float[ndarray, "n_views 3 3"],
    distortions: Sequence[KannalaBrandtDistortion | None],
) -> Float[ndarray, "n_frames n_views n_kpts 2"]:
    """Apply per-view Kannala–Brandt distortion polynomials to image coordinates."""

    if all(distortion is None for distortion in distortions):
        return uv_stack

    uv_distorted: Float[ndarray, "n_frames n_views n_kpts 2"] = uv_stack.copy()
    K_views: Float[ndarray, "n_views 3 3"] = np.asarray(intrinsics_stack)

    fx: Float[ndarray, "n_views"] = K_views[:, 0, 0]
    fy: Float[ndarray, "n_views"] = K_views[:, 1, 1]
    cx: Float[ndarray, "n_views"] = K_views[:, 0, 2]
    cy: Float[ndarray, "n_views"] = K_views[:, 1, 2]

    uv_normalized: Float[ndarray, "n_frames n_views n_kpts 2"] = uv_distorted.copy()
    uv_normalized[..., 0] = (uv_normalized[..., 0] - cx[None, :, None]) / fx[None, :, None]
    uv_normalized[..., 1] = (uv_normalized[..., 1] - cy[None, :, None]) / fy[None, :, None]

    n_frames: int = uv_stack.shape[0]
    n_kpts: int = uv_stack.shape[2]

    for view_idx, distortion in enumerate(distortions):
        if distortion is None:
            continue
        view_norm: Float[ndarray, "n_frames n_kpts 2"] = uv_normalized[:, view_idx, :, :]
        view_norm_flat: Float[ndarray, "_ 2"] = view_norm.reshape(n_frames * n_kpts, 2)
        distorted_flat: Float[ndarray, "_ 2"] = apply_radial_tangential_distortion(distortion, view_norm_flat)
        uv_normalized[:, view_idx, :, :] = distorted_flat.reshape(n_frames, n_kpts, 2)

    uv_distorted[..., 0] = uv_normalized[..., 0] * fx[None, :, None] + cx[None, :, None]
    uv_distorted[..., 1] = uv_normalized[..., 1] * fy[None, :, None] + cy[None, :, None]

    return uv_distorted


def project_kannala_brandt_grid(
    xyz_stack_world: Float[ndarray, "n_frames n_points 3"],
    pinholes_per_view: list[Fisheye62Parameters],
    filter_invalid: bool = True,
) -> Float[ndarray, "n_frames n_views n_points 2"]:
    """
    Project world-frame keypoints through a small set of fixed fisheye pinholes (frames × views grid).

    Args:
        xyz_stack_world: World-frame coordinates ``[n_frames, n_points, 3]`` to reproject.
        pinholes_per_view: Ordered camera models defining extrinsics/intrinsics (one per view, ``len = n_views``).
        filter_invalid: When ``True`` (default) mask rays outside the lens's field (``lens_field``) and pixels
            outside the image. Disable to obtain the raw projection for debugging/comparison.

    Returns:
        Distorted pixel coordinates ``[n_frames, n_views, n_points, 2]``. When ``filter_invalid`` is
        ``True`` (default) rays outside the field and pixels outside the image are NaN.

    Notes:
        * Assumes all cameras share identical image dimensions.
        * Applies each view's ``lens_field`` and the image bounds when ``filter_invalid`` is enabled.
        * Intended for the multi-view case where ``n_views`` is small and fixed while ``n_frames`` is large.
          Do **not** pass one pinhole per frame here; that creates an ``n_frames × n_frames`` outer product.
          If you have a per-frame pose list, use ``project_kannala_brandt_diagonal`` instead.
    """
    # 0. Prepare intrinsics and extrinsics stacks
    cam_T_world: Float[ndarray, "n_views 4 4"] = np.stack(
        [pinhole.extrinsics.cam_T_world for pinhole in pinholes_per_view]
    )
    K_stack: Float[ndarray, "n_views 3 3"] = np.stack([pinhole.intrinsics.k_matrix for pinhole in pinholes_per_view])
    # TODO currently assumes same distortion coeffs for all cameras, should be extended to support per-camera coeffs
    # 1. Transform world coordinates to camera coordinates
    xyz_stack_cam: Float[ndarray, "n_frames n_views n_points 3"] = world_to_cam_batched(xyz_stack_world, cam_T_world)
    # 2. Project camera coordinates to image coordinates
    uv_stack: Float[ndarray, "n_frames n_views n_points 2"] = arctan_cam_to_image_batched(
        xyz_cam=xyz_stack_cam, K=K_stack
    )
    # TODO currently assumes same distortion coeffs for all cameras, should be extended to support per-camera coeffs
    # 3. Apply Kannala–Brandt distortion if coefficients are provided
    if pinholes_per_view[0].distortion is not None:
        distortions: list[KannalaBrandtDistortion | None] = [pinhole.distortion for pinhole in pinholes_per_view]
        uv_stack = apply_kannala_brandt_distortion_batch(
            uv_stack=uv_stack, intrinsics_stack=K_stack, distortions=distortions
        )
    if not filter_invalid:
        return uv_stack
    # 4. Filter out-of-bounds points (if needed)
    # check that all cameras have same image size for now, could be extended later
    h: int = pinholes_per_view[0].intrinsics.height
    w: int = pinholes_per_view[0].intrinsics.width
    assert all((pinhole.intrinsics.height == h and pinhole.intrinsics.width == w) for pinhole in pinholes_per_view), (
        "All pinhole cameras must have the same image size for batched Brown–Conrady projection."
    )
    for view_idx, pinhole in enumerate(pinholes_per_view):
        view_uv: Float[ndarray, "n_frames n_points 2"] = uv_stack[:, view_idx]
        kept: Bool[ndarray, "n_frames n_points"] = lens_field(pinhole).contains(xyz_stack_cam[:, view_idx]) & pixels_in_image(
            view_uv.reshape(-1, 2), w, h
        ).reshape(view_uv.shape[:2])
        view_uv[~kept] = np.nan
    return uv_stack


def project_kannala_brandt_diagonal(
    xyz_stack_world: Float[ndarray, "n_frames n_points 3"],
    pinholes_per_frame: list[Fisheye62Parameters],
    filter_invalid: bool = True,
) -> Float[ndarray, "n_frames n_points 2"]:
    """
    Project per-frame points through matching per-frame fisheye pinholes (frame-aligned diagonal, O(F)).

    Use this when you have one fisheye pose per frame (``len(pinholes_per_frame) == n_frames``), e.g.,
    ego cameras over time. Avoids the frames×views outer product in ``project_kannala_brandt_grid``.
    """

    n_frames: int = min(len(pinholes_per_frame), xyz_stack_world.shape[0])
    if n_frames == 0:
        return np.zeros((0, xyz_stack_world.shape[1], 2), dtype=xyz_stack_world.dtype)

    xyz_stack_world = xyz_stack_world[:n_frames]
    cam_T_world: Float[ndarray, "n_frames 4 4"] = np.stack(
        [pinholes_per_frame[idx].extrinsics.cam_T_world for idx in range(n_frames)]
    )
    K_stack: Float[ndarray, "n_frames 3 3"] = np.stack(
        [pinholes_per_frame[idx].intrinsics.k_matrix for idx in range(n_frames)], dtype=float
    )

    # World → cam (per frame)
    xyz_world_h: Float[ndarray, "n_frames n_points 4"] = np.concatenate(
        [xyz_stack_world, np.ones((*xyz_stack_world.shape[:2], 1), dtype=xyz_stack_world.dtype)], axis=-1
    )
    xyz_cam_h: Float[ndarray, "n_frames n_points 4"] = np.einsum("fij,fkj->fki", cam_T_world, xyz_world_h)
    xyz_cam: Float[ndarray, "n_frames n_points 3"] = xyz_cam_h[..., :3] / xyz_cam_h[..., 3:]

    # Cam → image using Kannala–Brandt arctan model (per frame)
    x_cam = xyz_cam[..., 0]
    y_cam = xyz_cam[..., 1]
    z_cam = xyz_cam[..., 2]

    r_xy: Float[ndarray, "n_frames n_points"] = np.sqrt(x_cam * x_cam + y_cam * y_cam)
    eps: float = float(2.0**-128)
    denom: Float[ndarray, "n_frames n_points"] = np.maximum(r_xy, eps)
    theta: Float[ndarray, "n_frames n_points"] = np.arctan2(r_xy, z_cam)
    scale: Float[ndarray, "n_frames n_points"] = theta / denom

    xy_cam: Float[ndarray, "n_frames n_points 2"] = np.zeros_like(xyz_cam[..., :2])
    xy_cam[..., 0] = x_cam * scale
    xy_cam[..., 1] = y_cam * scale

    ones: Float[ndarray, "n_frames n_points 1"] = np.ones_like(scale)[..., None]
    xy_cam_hom: Float[ndarray, "n_frames n_points 3"] = np.concatenate([xy_cam, ones], axis=-1)
    uv_h: Float[ndarray, "n_frames n_points 3"] = np.einsum("fij,fkj->fki", K_stack, xy_cam_hom)

    denom_uv: Float[ndarray, "n_frames n_points 1"] = uv_h[..., 2:3]
    denom_safe: Float[ndarray, "n_frames n_points 1"] = np.where(
        np.abs(denom_uv) < eps, np.sign(denom_uv) * eps, denom_uv
    )
    uv: Float[ndarray, "n_frames n_points 2"] = uv_h[..., :2] / denom_safe

    distortions: list[KannalaBrandtDistortion | None] = [pinholes_per_frame[idx].distortion for idx in range(n_frames)]
    if any(distortion is not None for distortion in distortions):
        fx: Float[ndarray, "n_frames"] = K_stack[:, 0, 0]
        fy: Float[ndarray, "n_frames"] = K_stack[:, 1, 1]
        cx: Float[ndarray, "n_frames"] = K_stack[:, 0, 2]
        cy: Float[ndarray, "n_frames"] = K_stack[:, 1, 2]

        uv_norm: Float[ndarray, "n_frames n_points 2"] = uv.copy()
        uv_norm[..., 0] = (uv_norm[..., 0] - cx[:, None]) / fx[:, None]
        uv_norm[..., 1] = (uv_norm[..., 1] - cy[:, None]) / fy[:, None]

        for frame_idx, distortion in enumerate(distortions):
            if distortion is None:
                continue
            frame_flat: Float[ndarray, "_ 2"] = uv_norm[frame_idx].reshape(-1, 2)
            distorted_flat = apply_radial_tangential_distortion(distortion, frame_flat)
            uv_norm[frame_idx] = distorted_flat.reshape(-1, 2)

        uv[..., 0] = uv_norm[..., 0] * fx[:, None] + cx[:, None]
        uv[..., 1] = uv_norm[..., 1] * fy[:, None] + cy[:, None]

    if not filter_invalid:
        return uv

    h: int = pinholes_per_frame[0].intrinsics.height
    w: int = pinholes_per_frame[0].intrinsics.width
    # One field per distinct lens: lens_field solves for the polynomial's fold, and the frames usually share one lens.
    fields: dict[tuple[float, ...], LensField] = {}
    in_field: Bool[ndarray, "n_frames n_points"] = np.zeros(xyz_cam.shape[:2], dtype=np.bool_)
    for frame_idx in range(n_frames):
        pinhole: Fisheye62Parameters = pinholes_per_frame[frame_idx]
        lens: KannalaBrandtDistortion | None = pinhole.distortion
        key: tuple[float, ...] = (*(() if lens is None else astuple(lens)), -1.0 if pinhole.max_half_field_rad is None else pinhole.max_half_field_rad)
        if key not in fields:
            fields[key] = lens_field(pinhole)
        in_field[frame_idx] = fields[key].contains(xyz_cam[frame_idx])
    kept: Bool[ndarray, "n_frames n_points"] = in_field & pixels_in_image(uv.reshape(-1, 2), w, h).reshape(in_field.shape)
    uv[~kept] = np.nan
    return uv


def kb_fold_angle(radial: Sequence[float], cap_rad: float) -> float:
    """The widest angle off the optical axis, at most ``cap_rad``, up to which a Kannala-Brandt lens stays monotonic.

    ``theta_d = theta (1 + k1 theta^2 + k2 theta^4 + ...)`` folds at the first root of its derivative,
    ``1 + 3 k1 x + 5 k2 x^2 + ...`` with ``x = theta^2``: past it two rays share a pixel.

    Args:
        radial: The radial coefficients ``k1, k2, ...``, any number of them.
        cap_rad: The angle to return when the polynomial does not fold before it, in radians.

    Returns:
        The smaller of the first fold and ``cap_rad``, in radians.
    """
    roots: Complex128[ndarray, "r"] = np.polynomial.polynomial.polyroots([1.0, *((2 * i + 1) * k for i, k in enumerate(radial, 1))]).astype(np.complex128)
    folds: list[float] = [float(np.sqrt(root.real)) for root in roots if abs(root.imag) < 1e-10 and 0 < root.real < cap_rad**2]
    return min(folds, default=cap_rad)


@dataclass(frozen=True, slots=True)
class LensField:
    """The rays a Kannala-Brandt camera images: ``theta < fold_rad`` and ``theta <= cap_rad``, theta off the optical axis."""

    fold_rad: float
    """The model's own domain, exclusive: its polynomial's first fold, at most pi (KB4) or pi/2 (Fisheye62)."""
    cap_rad: float
    """The camera's stated field limit (``max_half_field_rad``), inclusive; pi when none is stated."""

    def contains(self, xyz_cam: Float[ndarray, "*batch 3"]) -> Bool[ndarray, "*batch"]:
        """Finite camera-frame points other than the origin whose ray lies in the field."""
        radius: Float[ndarray, "*batch"] = np.hypot(xyz_cam[..., 0], xyz_cam[..., 1])
        theta: Float[ndarray, "*batch"] = np.arctan2(radius, xyz_cam[..., 2])
        finite: Bool[ndarray, "*batch"] = np.isfinite(xyz_cam).all(axis=-1)
        return finite & ((radius > 0) | (xyz_cam[..., 2] > 0)) & (theta < self.fold_rad) & (theta <= self.cap_rad)


def lens_field(camera: Fisheye62Parameters) -> LensField:
    """The field of ``camera``, chosen from its coefficients as the lens viewer chooses it (``lens-viewer`` ``contract.rs``).

    Only k1..k4 nonzero (k5 = k6 = p1 = p2 = 0) is KB4: its domain runs to the polynomial's first fold, at most pi, so a
    lens wider than 180 degrees keeps its rim. Any other term makes it Fisheye62, whose domain is the front hemisphere
    (below pi/2), up to the fold. A camera without a distortion is the zero-term KB4. The stated limit only narrows.
    """
    lens: KannalaBrandtDistortion = camera.distortion or KannalaBrandtDistortion(k1=0.0, k2=0.0, k3=0.0, k4=0.0, k5=0.0, k6=0.0, p1=0.0, p2=0.0)
    is_kb4: bool = lens.k5 == lens.k6 == lens.p1 == lens.p2 == 0.0
    ceiling_rad: float = math.pi if is_kb4 else math.pi / 2
    fold_rad: float = kb_fold_angle((lens.k1, lens.k2, lens.k3, lens.k4, lens.k5, lens.k6), ceiling_rad)
    cap_rad: float = math.pi if camera.max_half_field_rad is None else camera.max_half_field_rad
    return LensField(fold_rad=fold_rad, cap_rad=cap_rad)


def project_fisheye62(xyz_cam: Float64[ndarray, "n 3"], camera: Fisheye62Parameters) -> Float64[ndarray, "n 2"]:
    """Project Float64[n,3] camera metres to Float64[n,2] pixels, bounded by the lens's field (``lens_field``).

    Past the polynomial's first fold a ray can land back inside the image, so the field stops there; a camera's
    ``max_half_field_rad`` narrows it further. Call once per camera with all frames flattened, so its field is computed
    only once. Invalid inputs, the origin, rays outside the field and pixels outside ``[0, W) x [0, H)`` become NaN.

    Raises:
        ValueError: ``camera`` carries no KannalaBrandt distortion.
    """
    lens: KannalaBrandtDistortion | None = camera.distortion
    if lens is None:
        raise ValueError(f"{camera.name}: project_fisheye62 needs a KannalaBrandt distortion")
    valid: Bool[ndarray, "n"] = lens_field(camera).contains(xyz_cam)
    radius: Float64[ndarray, "n"] = np.hypot(xyz_cam[:, 0], xyz_cam[:, 1])
    theta: Float64[ndarray, "n"] = np.arctan2(radius, xyz_cam[:, 2])
    scale: Float64[ndarray, "n"] = np.divide(theta, radius, out=np.zeros_like(theta), where=valid & (radius > 0))
    normalized: Float64[ndarray, "n 2"] = np.where(valid[:, None], xyz_cam[:, :2], 0.0) * scale[:, None]  # no inf * 0 off the field
    distorted: Float64[ndarray, "n 2"] = apply_radial_tangential_distortion(lens, normalized)
    intrinsics: Intrinsics = camera.intrinsics
    pixels: Float64[ndarray, "n 2"] = distorted * [intrinsics.fl_x, intrinsics.fl_y] + [intrinsics.cx, intrinsics.cy]
    valid &= pixels_in_image(pixels, intrinsics.width, intrinsics.height)
    pixels[~valid] = np.nan
    return pixels
