"""The studio's jobs for several photos, "Open photos…" and "Make all views agree", with any of monopriors' multi-view models.

A model gives every photo's camera and depth, and the points are that depth: the same pixels as in monopriors' multi-view
app at 100 %. MoGe-2's points are sharper, but it guesses from one photo how far an object stands from the wall, so the same
object stood in several places; no scale or curve per photo repairs that.

MoGe-2 still gives the metres and the sky. A model that is metric itself keeps its size. For any other model one scale
turns the scene into metres: per photo the median over the pixels of MoGe-2 depth / model depth, then the median over the
photos. MoGe-2 can be off by 10 to 40 % on a single photo; the median keeps one such photo from changing the scene.

Views with known cameras go to the model with their cameras when it takes them, and its depths are used as they are.
Otherwise the model's cameras are fitted to the given ones (one rotation, one scale, one shift) and the depths get that
scale. Cameras that hardly move fix no scale; the studio's units are then MoGe-2's metres of the first photo, so that
view gives it.
"""

import io
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Final, Protocol, TypeAlias, runtime_checkable

import numpy as np
from jaxtyping import Bool, Float32, Float64, UInt8, UInt32
from monopriors.models.multiview.multiview_model import MultiviewPred
from monopriors.models.multiview.multiview_pointcloud import unproject_selected_pixels
from monopriors.models.multiview.multiview_predictor import KnownCameras, refinement_note
from numpy import ndarray
from PIL import Image

from viewnext_rerun.lift_blob import Lift, PosedDepth, pack_depths, pack_lifts, unpack_lift

MIN_SCALE_PIXELS: Final[int] = 100
"""A photo with fewer pixels that both models cover gets no vote on the scene scale (the Space's rule)."""

POSED_SIDE: Final[int] = 518
"""Longest side of a posed depth map: the studio sends pictures of this size and smooths over pixels of it."""
MAX_POSITION_RESIDUAL: Final[float] = 0.1
"""The fitted cameras fix the scale when they miss the given positions by at most this part of the cameras' spread."""
MAX_ROTATION_RESIDUAL_DEG: Final[float] = 15.0
"""A view turned further than this from its given camera was not recognised; good fits are within about 1 degree."""
MAX_MISPLACED: Final[float] = 0.1
"""When the positions do not fix the scale: a view further than this part of the scene's depth from its given camera was not recognised."""


Photo: TypeAlias = UInt8[ndarray, "h w 3"]
Predict: TypeAlias = Callable[[list[Photo], KnownCameras | None], list[MultiviewPred]]
"""A multi-view model's run: photos, and their cameras when they are known, to one prediction per photo."""


@runtime_checkable
class MogeLifter(Protocol):
    """The Space's `viewnext.lift.Lifter`."""

    def lift(self, image_bytes: bytes, fov_x: float | None = None, max_side: int = 1024) -> bytes: ...


def read_photo(blob: bytes, max_side: int) -> Photo:
    """Decode a photo at the size the Space's lifter resizes it to, so both models share one pixel grid."""
    try:
        image: Image.Image = Image.open(io.BytesIO(blob)).convert("RGB")
    except OSError as error:
        raise ValueError("not a readable image") from error
    shrink: float = min(1.0, min(max(max_side, 256), 2048) / max(image.size))
    if shrink < 1:
        image = image.resize((round(image.width * shrink), round(image.height * shrink)), Image.Resampling.BICUBIC)
    return np.asarray(image)


def as_ppm(photo: Photo) -> bytes:
    """The decoded photo as an image file without compression, so that the lifter need not decode and shrink the original again."""
    buffer: io.BytesIO = io.BytesIO()
    Image.fromarray(photo).save(buffer, format="PPM")
    return buffer.getvalue()


def valid_depth(prediction: MultiviewPred) -> Float32[ndarray, "h w"]:
    """The model's depth, 0 where it has none."""
    depth: Float32[ndarray, "h w"] = prediction.depth_map
    usable: Bool[ndarray, "h w"] = np.isfinite(depth) & (depth > 0)
    return np.where(usable if prediction.valid_mask is None else usable & prediction.valid_mask, depth, 0.0).astype(np.float32)


def moge_over_model(lift: Lift, prediction: MultiviewPred) -> float | None:
    """The median ratio of MoGe-2 depth to the model's depth over the pixels both cover, or None when they are too few.

    Raises:
        RuntimeError: When the lift has another pixel grid than the depth, so its pixel indices would point elsewhere.
    """
    if (grid := (lift.header["height"], lift.header["width"])) != prediction.depth_map.shape:
        raise RuntimeError(f"MoGe-2 lifted the photo on a pixel grid of {grid}, but the model's depth has {prediction.depth_map.shape}: the Space's resize rule and `read_photo` differ")
    depth: Float32[ndarray, "n"] = valid_depth(prediction).reshape(-1)[lift.index]
    z: Float32[ndarray, "n"] = lift.points[:, 2]
    shared: Bool[ndarray, "n"] = (depth > 0) & (z > 0)
    return float(np.median(z[shared] / depth[shared])) if shared.sum() > MIN_SCALE_PIXELS else None


def own_points(lift: Lift, prediction: MultiviewPred, scale: float) -> Lift:
    """The lift with the model's own depth times `scale`, for the pixels where the model has one and MoGe-2 sees a surface and no sky.

    The header's `K` becomes the model's too. MoGe-2's is centred and has square pixels; the model's need not be, and then a
    render would see the photo and its points in two places.
    """
    depth: Float32[ndarray, "h w"] = valid_depth(prediction) * np.float32(scale)
    kept: Bool[ndarray, "n"] = depth.reshape(-1)[lift.index] > 0
    index: UInt32[ndarray, "k"] = lift.index[kept]
    y, x = np.divmod(index.astype(np.int64), depth.shape[1])
    K: list[list[float]] = np.asarray(prediction.pinhole_param.intrinsics.k_matrix, dtype=np.float64).tolist()
    K_33: Float32[ndarray, "3 3"] = np.array(K, dtype=np.float32)
    K_33[:2, 2] -= 0.5  # `unproject_selected_pixels` puts a pixel's centre at its index, the model at the index + 0.5
    points: Float32[ndarray, "k 3"] = unproject_selected_pixels(depth, K_33, np.eye(4, dtype=np.float32), y, x).astype(np.float32)
    return Lift(header={**lift.header, "K": K, "count": len(index)}, index=index, points=points, colors=lift.colors[kept])


def field_of_view_deg(prediction: MultiviewPred) -> float:
    """The horizontal field of view of the whole photo."""
    return float(np.degrees(2 * np.arctan(prediction.depth_map.shape[1] / 2 / prediction.pinhole_param.intrinsics.fl_x)))


def world_T_cam(prediction: MultiviewPred) -> Float64[ndarray, "4 4"]:
    return np.asarray(prediction.pinhole_param.extrinsics.world_T_cam, np.float64)


@dataclass(frozen=True, slots=True)
class CameraFit:
    """A model's cameras fitted to the given ones."""

    scale: float | None
    """Given units per unit of the model, or None when the positions do not fit: the cameras hardly move, or the model misplaced one."""
    rotation_residual_deg: Float64[ndarray, "n"]
    """Per view, the angle between the fitted and the given camera."""
    turned: Float64[ndarray, "n 3"]
    """The model's camera positions about their mean, turned into the given world, in the model's units."""
    given: Float64[ndarray, "n 3"]
    """The given positions about their mean."""


def fit_cameras(estimated: Float64[ndarray, "n 4 4"], given: Float64[ndarray, "n 4 4"]) -> CameraFit:
    """Fit one rotation and one scale from the estimated to the given camera-to-world poses.

    The rotation comes from the cameras' orientations, not from their positions, so it also holds for one camera and for
    cameras in a line.
    """
    u, _, vt = np.linalg.svd(np.einsum("nij,nkj->ik", given[:, :3, :3], estimated[:, :3, :3]))
    rotation: Float64[ndarray, "3 3"] = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    relative: Float64[ndarray, "n 3 3"] = np.einsum("nji,njk->nik", given[:, :3, :3], rotation @ estimated[:, :3, :3])
    cosines: Float64[ndarray, "n"] = (np.trace(relative, axis1=1, axis2=2) - 1) / 2
    source: Float64[ndarray, "n 3"] = estimated[:, :3, 3] @ rotation.T
    source = source - source.mean(axis=0)
    target: Float64[ndarray, "n 3"] = given[:, :3, 3] - given[:, :3, 3].mean(axis=0)
    spread: float = float(np.linalg.norm(target))
    scale: float = float((source * target).sum() / max(float((source**2).sum()), 1e-12))
    fits: bool = scale > 0 and float(np.linalg.norm(scale * source - target)) <= MAX_POSITION_RESIDUAL * spread
    angles_deg: Float64[ndarray, "n"] = np.degrees(np.arccos(np.clip(cosines, -1.0, 1.0)))
    return CameraFit(scale=scale if fits else None, rotation_residual_deg=angles_deg, turned=source, given=target)


def given_poses(cameras: list[dict[str, Any]], count: int) -> Float64[ndarray, "n 4 4"]:
    """The `c2w` of each camera, checked as the Space checks them (`viewnext.multiview.check_cameras`)."""
    if len(cameras) != count:
        raise ValueError(f"{count} images but {len(cameras)} cameras")
    wrong: str = "each camera needs a 4x4 c2w and a fov_x between 1 and 179 degrees"
    try:
        poses: list[Float64[ndarray, "..."]] = [np.asarray(camera.get("c2w"), np.float64) for camera in cameras]
    except (TypeError, ValueError) as error:
        raise ValueError(wrong) from error
    for pose, camera in zip(poses, cameras, strict=True):
        fov_x: object = camera.get("fov_x")
        if pose.shape != (4, 4) or not np.isfinite(pose).all() or not isinstance(fov_x, int | float) or not 1 < fov_x < 179:
            raise ValueError(wrong)
    return np.stack(poses)


def pinhole(fov_x_deg: float, width: int, height: int) -> Float64[ndarray, "3 3"]:
    """Pixel intrinsics of a centred camera with square pixels."""
    focal_px: float = width / 2 / float(np.tan(np.radians(fov_x_deg) / 2))
    return np.array([[focal_px, 0, width / 2], [0, focal_px, height / 2], [0, 0, 1]], np.float64)


class StudioMultiView:
    """`reconstruct` and `reconstruct_posed` with the signatures and the wire formats of the Space's `viewnext.multiview.MultiView`.

    The routes (`runtime/geometry.py`) hold the Space's limits on the number of photos.
    """

    def __init__(self, predict: Predict, lifter: MogeLifter, *, name: str, label: str, metric: bool, takes_known_cameras: bool) -> None:
        self.predict: Predict = predict
        self.lifter: MogeLifter = lifter
        self.name: str = name
        """The model's id. A view's header holds its provenance under this name, so the studio knows what made the scene."""
        self.label: str = label
        self.metric: bool = metric
        self.takes_known_cameras: bool = takes_known_cameras

    def provenance(self, predictions: list[MultiviewPred], **facts: object) -> dict[str, dict[str, object]]:
        """The header entry that names the model, with what it could not do for this set."""
        note: str = refinement_note(predictions)
        return {self.name: {**facts, **({"note": note} if note else {})}}

    def reconstruct(self, images: list[bytes], max_side: int = 1024) -> bytes:
        """Lift 2 to 8 photos of one place into one scene.

        Args:
            images: The encoded photos.
            max_side: Longest side the photos are lifted at.

        Returns:
            The `lift_multi` blob: per photo the model's points in metres (so the `scale` for them is 1) and `c2w`
            (metres, the first photo's camera is the world).

        Raises:
            ValueError: For an unreadable photo, one in which the model finds no depth, or photos without a metric scale.
        """
        photos: list[Photo] = [read_photo(blob, max_side) for blob in images]
        predictions: list[MultiviewPred] = self.predict(photos, None)
        fovs_x_deg: list[float] = [field_of_view_deg(prediction) for prediction in predictions]
        lifts: list[Lift] = [unpack_lift(self.lifter.lift(as_ppm(photo), fov_x, max_side)) for photo, fov_x in zip(photos, fovs_x_deg, strict=True)]
        ratios: list[float | None] = [moge_over_model(lift, prediction) for lift, prediction in zip(lifts, predictions, strict=True)]
        votes: list[float] = [ratio for ratio in ratios if ratio is not None]
        if not votes and not self.metric:
            raise ValueError(f"{self.label} and MoGe-2 share no surface in these photos, so the scene has no size in metres")
        scene_scale: float = 1.0 if self.metric else float(np.median(votes))
        first_T_world: Float64[ndarray, "4 4"] = np.linalg.inv(world_T_cam(predictions[0]))
        placed: list[Lift] = []
        for number, (lift, prediction, fov_x) in enumerate(zip(lifts, predictions, fovs_x_deg, strict=True), start=1):
            own: Lift = own_points(lift, prediction, scene_scale)
            if not len(own.index):
                raise ValueError(f"{self.label} finds no depth in photo {number}")
            c2w: Float64[ndarray, "4 4"] = first_T_world @ world_T_cam(prediction)
            c2w[:3, 3] *= scene_scale
            size: list[int] = [prediction.depth_map.shape[1], prediction.depth_map.shape[0]]
            record = self.provenance(predictions, fov_x=fov_x, size=size, scene_scale=scene_scale)
            placed.append(replace(own, header={**own.header, "model": self.name, "c2w": c2w.tolist(), "scale": 1.0, **record}))
        return pack_lifts(placed)

    def reconstruct_posed(self, images: list[bytes], cameras: list[dict[str, Any]]) -> bytes:
        """Depth maps, in agreement with each other, for 1 to 32 views whose cameras are known.

        Args:
            images: The encoded views.
            cameras: Per view `c2w` (OpenCV camera-to-world, in the scene's units) and `fov_x` (degrees).

        Returns:
            The `lift_posed` blob, with each depth in the units of the cameras.

        Raises:
            ValueError: For bad input, and when the model places a view elsewhere than its given camera.
        """
        poses: Float64[ndarray, "n 4 4"] = given_poses(cameras, len(images))
        photos: list[Photo] = [read_photo(blob, POSED_SIDE) for blob in images]
        if self.takes_known_cameras:
            intrinsics: list[Float64[ndarray, "3 3"]] = [pinhole(float(camera["fov_x"]), photo.shape[1], photo.shape[0]) for camera, photo in zip(cameras, photos, strict=True)]
            guided: list[MultiviewPred] = self.predict(photos, KnownCameras(world_T_cam=poses, intrinsics=np.stack(intrinsics)))
            return pack_depths([self.posed_depth(prediction, 1.0, self.provenance(guided, scale_from="model")) for prediction in guided])
        predictions: list[MultiviewPred] = self.predict(photos, None)
        fit: CameraFit = fit_cameras(np.stack([world_T_cam(prediction) for prediction in predictions]), poses)
        worst: int = int(np.argmax(fit.rotation_residual_deg))
        if (off_deg := float(fit.rotation_residual_deg[worst])) > MAX_ROTATION_RESIDUAL_DEG:
            raise ValueError(f"{self.label} does not find view {worst + 1} at its camera (it is turned by {off_deg:.0f} degrees), so the views cannot be solved together")
        scale: float | None = fit.scale
        if scale is None:
            scale = moge_over_model(unpack_lift(self.lifter.lift(images[0], float(cameras[0]["fov_x"]), POSED_SIDE)), predictions[0])
        if scale is None:
            raise ValueError("the cameras do not fix the scene's scale, and the first view has no depth to take it from")
        if fit.scale is None:
            depth: Float32[ndarray, "h w"] = valid_depth(predictions[0])
            misplaced: Float64[ndarray, "n"] = np.linalg.norm(scale * fit.turned - fit.given, axis=1) / (scale * float(np.median(depth[depth > 0])))
            worst = int(np.argmax(misplaced))
            if misplaced[worst] > MAX_MISPLACED:
                raise ValueError(f"{self.label} does not find view {worst + 1} at its camera (it is {misplaced[worst]:.0%} of the scene's depth away), so the views cannot be solved together")
        source: str = "moge" if fit.scale is None else "cameras"
        return pack_depths([
            self.posed_depth(prediction, scale, self.provenance(predictions, scale_from=source, scale=scale, camera_turn_deg=round(float(turn_deg), 3)))
            for prediction, turn_deg in zip(predictions, fit.rotation_residual_deg, strict=True)
        ])

    def posed_depth(self, prediction: MultiviewPred, scale: float, record: dict[str, dict[str, object]]) -> PosedDepth:
        """One view's depth in the units of the given cameras; it covers the whole view."""
        height, width = prediction.depth_map.shape
        header: dict[str, Any] = {"width": width, "height": height, "crop": [0.0, 0.0, 1.0, 1.0], **record}
        return PosedDepth(header=header, depth=valid_depth(prediction) * np.float32(scale))
