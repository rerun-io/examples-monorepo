"""Build source-aware Goliath40 conditioning for multi-view generation."""

from __future__ import annotations

import logging
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from threading import BoundedSemaphore, Event
from typing import TYPE_CHECKING

import numpy as np
from simplecv.gpu_handoff import DeviceHandoff, side_stream
from simplecv.ops.gpu_image import opencv_area_downscale_uint8
from simplecv.video_encoder import encode_h264

from open4dgs.birefnet_snapshot import BIREFNET_REPO_ID, BIREFNET_REVISION

from fdanyone.assets import DOWNLOAD_COMMAND
from fdanyone.config import CAMERA, CROP, FOREGROUND, INFERENCE, SKELETON, CameraConfig
from fdanyone.errors import AssetError, FourDAnyoneError, VideoContractError, raise_if_stopped
from fdanyone.foreground import LoadedForegroundModel, open_foreground_model, predict_foreground_masks
from fdanyone.geometry.cameras import (
    CAMERA_FRAME,
    WORLD_FRAME,
    Camera,
    camera_grid,
    camera_ring,
    project_points,
    reference_intrinsics,
)
from fdanyone.geometry.crop import Crop, center_crop, crop_from_bounds, mask_bounds, transform_intrinsics
from fdanyone.geometry.framing import analyze_input_framing, solve_clip_framing
from fdanyone.io import write_json
from fdanyone.motion.gvhmr import validate_gvhmr
from fdanyone.motion.result import MotionResult
from fdanyone.skeleton.keypoints import KEYPOINT_NAMES
from fdanyone.skeleton.renderer import estimate_body_height, goliath40_primitives, projected_body_scales
from fdanyone.vendor.pytorch3d_compat import install_if_needed as install_pytorch3d_compat
from fdanyone.video import CanonicalClip, decode_canonical_clip
from fdanyone.views import ViewPlan

if TYPE_CHECKING:
    from torch import Tensor

    from fdanyone.model.conditioning import PoseFeatureCache

LOGGER = logging.getLogger("fdanyone")


@dataclass(frozen=True)
class SkeletonVideo:
    """One view's skeleton: its published MP4 (an NVENC copy, for the output and the viewer) and what draws its frames
    on the GPU again for the pose encoder (drawing is cheaper than keeping ~0.75 GB of frames per view)."""

    path: Path
    crop: Crop
    primitives: tuple[np.ndarray, ...]
    """Each frame's ``goliath40_primitives``."""
    height: int
    width: int

    def render(self, device: str) -> Tensor:
        """The skeleton frames, RGB uint8 ``[frames, height, width, 3]`` on ``device``."""

        import torch

        from fdanyone.skeleton.gpu_render import render_skeleton_video

        return render_skeleton_video(list(self.primitives), self.height, self.width, torch.device(device))


@dataclass
class Conditioning:
    """What the skeleton stage hands to generation: the camera rig and skeleton videos under ``root`` and the source
    crop, already on the GPU."""

    root: Path
    source_crop: Crop
    target_skeletons: tuple[SkeletonVideo, ...]
    rcp_skeletons: tuple[SkeletonVideo, ...]
    view_plan: ViewPlan
    fps_num: int
    fps_den: int
    num_frames: int
    source_video: Tensor | None
    """The model's source view: bf16 ``[1, 3, frames, height, width]`` in [-1, 1] (channels-last 3D, the layout the
    released VAE encode ran on), on the clip's device; None once :meth:`take_source_video` has handed it over."""
    reference_videos: list[Tensor | None]
    """The synchronized input videos beside the source, in input order: each as ``source_video``, but on the CPU (up to
    four of ~0.7 GB wait for the VAE while the pose encoder runs); None once :meth:`take_reference_video` took it."""
    pose_cache: PoseFeatureCache | None = None
    """Precomputed pose features when encoded inline during skeleton rendering; None once taken or when not built inline."""

    def take_pose_cache(self) -> PoseFeatureCache | None:
        """Return and release the inline pose feature cache, if present."""

        cache, self.pose_cache = self.pose_cache, None
        return cache

    def take_source_video(self) -> Tensor:
        """The source view, released from the conditioning (it is ~0.7 GB of GPU memory that only the VAE encode reads)."""

        if self.source_video is None:
            raise FourDAnyoneError("The source view was already handed to the VAE.")
        video, self.source_video = self.source_video, None
        return video

    def take_reference_video(self, index: int) -> Tensor:
        """Reference ``index``, released from the conditioning."""

        video = self.reference_videos[index]
        if video is None:
            raise FourDAnyoneError(f"Reference {index + 1} was already handed to the VAE.")
        self.reference_videos[index] = None
        return video

    def prepare_skeleton(self, skeleton: SkeletonVideo, device: str, out: Tensor) -> None:
        """Draw the skeleton on ``device`` and write it into ``out`` (``[3, frames, height, width]``, the pose batch's
        BF16 slice) in [-1, 1]: cropped and resized ``MEDIA_PREP_CHUNK_FRAMES`` at a time, as the source view."""

        prepare_skeleton_frames(skeleton.render(device), skeleton.crop, out)


def prepare_skeleton_frames(frames: Tensor, crop: Crop, out: Tensor) -> None:
    """Apply 4:2:0 chroma loss, crop and normalize already-rendered GPU skeleton ``frames`` into ``out``."""

    from fdanyone.skeleton.gpu_render import chroma_420

    # The pose encoder was trained on codec-compressed skeleton videos: their 4:2:0 chroma loss, applied explicitly.
    chw = chroma_420(frames).permute(0, 3, 1, 2)
    for start in range(0, chw.shape[0], MEDIA_PREP_CHUNK_FRAMES):
        chunk = _crop_and_normalize(chw[start : start + MEDIA_PREP_CHUNK_FRAMES], crop)
        out[:, start : start + chunk.shape[0]] = chunk.permute(1, 0, 2, 3)


class _NvencPool:
    """Bounded thread pool for concurrent GPU NVENC encodes (up to 3 engines on RTX 5090)."""

    def __init__(self, max_workers: int = 3, max_in_flight: int = 3) -> None:
        self._pool: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="skel-nvenc",
            initializer=side_stream,
        )
        self._slots: BoundedSemaphore = BoundedSemaphore(max_in_flight)
        self._futures: list[Future[Path]] = []

    def submit(self, frames_nchw: Tensor, fps: float, path: Path, *, quality: int | None = None) -> None:
        """Encode ``frames_nchw`` on a side stream, keeping it alive until encoding completes."""

        self._slots.acquire()
        try:
            handoff = DeviceHandoff.of(frames_nchw)

            def run() -> Path:
                try:
                    handoff.take()
                    if quality is None:
                        return encode_h264(frames_nchw, fps, path)
                    return encode_h264(frames_nchw, fps, path, quality=quality)
                finally:
                    self._slots.release()

            self._futures.append(self._pool.submit(run))
        except BaseException:
            self._slots.release()
            raise

    def wait(self) -> None:
        """Wait for every submitted encode to finish and re-raise the first error."""

        pending, self._futures = self._futures, []
        first_error: BaseException | None = None
        for future in pending:
            try:
                future.result()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def close(self, *, raise_on_error: bool = False) -> None:
        try:
            pending, self._futures = self._futures, []
            first_error: BaseException | None = None
            for future in pending:
                try:
                    future.result()
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
            if raise_on_error and first_error is not None:
                raise first_error
        finally:
            self._pool.shutdown(wait=True, cancel_futures=True)


@dataclass(frozen=True)
class _BodyGeometry:
    vertices_world: np.ndarray
    joints_world: np.ndarray
    keypoints_world: np.ndarray
    keypoints_incam: np.ndarray
    motion_world_to_canonical_world: np.ndarray
    regressor_metadata: dict[str, int | str]
    mesh_world: np.ndarray | None = None
    mesh_faces: np.ndarray | None = None


MEDIA_PREP_CHUNK_FRAMES: int = 32
"""Frames cropped, converted and resized per GPU batch (bounds the float32 peak)."""


def _crop_and_normalize(tensor, crop: Crop | None):
    """Crop (still uint8), convert, bicubic-resize to the output size and map to [-1, 1].

    ``tensor`` is a uint8 ``[frames, 3, height, width]`` batch on any device.
    """

    import torch
    import torchvision.transforms.functional as transform
    from torchvision.transforms import InterpolationMode

    if crop is not None:
        height, width = tensor.shape[-2:]
        scaled = _scale_crop(
            crop,
            scale_y=height / crop.original_height,
            scale_x=width / crop.original_width,
        )
        tensor = transform.crop(tensor, scaled.top, scaled.left, scaled.height, scaled.width)
    tensor = tensor.to(torch.float32).div_(255.0)
    if crop is not None:
        if tensor.shape[-2:] != (crop.output_height, crop.output_width):
            tensor = transform.resize(
                tensor,
                (crop.output_height, crop.output_width),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            )
        tensor = tensor.clamp_(0.0, 1.0)
    return tensor.mul_(2.0).sub_(1.0)


def _source_video(pixels: Tensor, crop: Crop) -> Tensor:
    """The source crop of the GPU clip as the VAE's input: bf16 ``[1, 3, frames, height, width]`` in [-1, 1],
    channels-last 3D; cropped and resized ``MEDIA_PREP_CHUNK_FRAMES`` at a time, on the clip's device."""

    import torch

    frames = pixels.shape[0]
    video = torch.empty(
        (1, 3, frames, crop.output_height, crop.output_width), dtype=torch.bfloat16, device=pixels.device, memory_format=torch.channels_last_3d
    )
    for start in range(0, frames, MEDIA_PREP_CHUNK_FRAMES):
        chunk = _crop_and_normalize(pixels[start : start + MEDIA_PREP_CHUNK_FRAMES], crop)
        video[0, :, start : start + chunk.shape[0]] = chunk.permute(1, 0, 2, 3)
    return video


def _foreground_crop(masks: Tensor) -> Crop:
    """One fixed crop that holds the person over the whole clip."""

    height, width = masks.shape[-2:]
    return crop_from_bounds(
        bounds=mask_bounds(masks, CROP.mask_threshold),
        image_height=height,
        image_width=width,
        output_height=INFERENCE.height,
        output_width=INFERENCE.width,
        margins=CROP.margins,
        allow_upscale=CROP.allow_upscale,
    )


def _prepare_references(
    paths: tuple[Path, ...],
    clip: CanonicalClip,
    foreground_model_path: str | Path,
    root: Path,
    cancel: Event | None,
    *,
    foreground_model: LoadedForegroundModel | None = None,
    nvenc: _NvencPool | None = None,
) -> tuple[list[Tensor | None], list[dict]]:
    """Sample each input video on the source's clock (same start time and rate) and fit one crop to its person; one
    video's frames are on the GPU at a time (~3 GB at 4K). Each crop's half-size copy is for the run's Rerun view."""

    import torch

    videos: list[Tensor | None] = []
    records: list[dict] = []
    for index, path in enumerate(paths):
        raise_if_stopped(cancel)
        LOGGER.info("Preparing reference %d/%d: %s", index + 1, len(paths), path.name)
        try:
            reference = decode_canonical_clip(
                path, num_frames=len(clip.frames), start_time=float(clip.start_time), fps=clip.fps, device=str(clip.pixels.device)
            )
        except VideoContractError as exc:
            raise VideoContractError(f"Reference {index + 1} ({path.name}): {exc}") from exc
        crop = _foreground_crop(predict_foreground_masks(reference.pixels, foreground_model_path, model=foreground_model))
        records.append(
            {
                "filename": path.name,
                "preview": f"reference-{index:02d}.preview.mp4",
                "crop": asdict(crop),
                "input_fps": f"{reference.input_rate.numerator}/{reference.input_rate.denominator}",
                "width": reference.width,
                "height": reference.height,
            }
        )
        video = _source_video(reference.pixels, crop)
        del reference  # the full-size frames go before the preview is made
        videos.append(video.cpu())
        half = torch.cat(
            [
                opencv_area_downscale_uint8(
                    chunk.permute(1, 2, 3, 0).float().add_(1.0).mul_(127.5).clamp_(0.0, 255.0).to(torch.uint8).contiguous(),
                    (INFERENCE.height // 4 * 2, INFERENCE.width // 4 * 2),
                )
                for chunk in video[0].split(MEDIA_PREP_CHUNK_FRAMES, dim=1)
            ]
        )
        preview_nchw = half.permute(0, 3, 1, 2)
        if nvenc is not None:
            nvenc.submit(preview_nchw, float(clip.fps), root / records[-1]["preview"])
        else:
            encode_h264(preview_nchw, float(clip.fps), root / records[-1]["preview"])
        del video, half, preview_nchw
    return videos, records


def _safe_regressor_metadata(support_shape: tuple[int, ...]) -> dict[str, int | str]:
    return {
        "format": "sparse_vertex_regressor",
        "num_keypoints": int(support_shape[0]),
        "support_vertices_per_keypoint": int(support_shape[1]),
    }


def _load_regressor(path: Path, device):
    import torch

    data = torch.load(path, map_location="cpu", weights_only=True)
    support = data["support_vertex_ids"].detach().long().to(device)
    weights = data["weights"].detach().float().to(device)
    names = tuple(str(value) for value in data["keypoint_names"])
    if support.shape != weights.shape or support.shape[0] != 70:
        raise AssetError(f"Unexpected MHR70 regressor shapes: support={support.shape}, weights={weights.shape}.")
    if names != KEYPOINT_NAMES:
        raise AssetError("MHR70 regressor keypoint order does not match the frozen Goliath70 schema.")
    return support, weights, _safe_regressor_metadata(tuple(support.shape))


@contextmanager
def _gvhmr_geometry_context(gvhmr_root: Path):
    install_pytorch3d_compat()
    # Body geometry needs GVHMR's modules, not its working directory: make_smplx("supermotion") reads the body model
    # from hmr4d.PROJ_ROOT. So no chdir, which would move the cwd of every thread (the app rebuilds bodies on a worker
    # thread); the root joins sys.path once, as an installed package would.
    if str(gvhmr_root) not in sys.path:
        sys.path.append(str(gvhmr_root))
    yield


def rest_pelvis(betas: np.ndarray, gvhmr_root: Path) -> np.ndarray:
    """The unposed SMPL-X pelvis of each frame's shape (``[frames, 10]`` betas), float64 ``[frames, 3]``: the point the
    model turns the body about."""

    import torch

    with _gvhmr_geometry_context(gvhmr_root):
        from hmr4d.utils.smplx_utils import make_smplx

        body = make_smplx("supermotion").bm
    row = body.J_regressor[0].double()
    basis = torch.einsum("v,vck->ck", row, body.shapedirs[:, :, :10].double())
    return (row @ body.v_template.double() + torch.from_numpy(np.asarray(betas, dtype=np.float64)) @ basis.T).numpy()


def _body_geometry(
    motion: MotionResult,
    regressor_path: Path,
    gvhmr_root: Path,
    device: str,
    *,
    include_mesh: bool = False,
) -> _BodyGeometry:
    import torch

    body_model = gvhmr_root / "inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz"
    if not body_model.is_file():
        raise AssetError(
            f"The licensed SMPL-X body model is missing. Run `{DOWNLOAD_COMMAND}`; "
            f"expected the GVHMR compatibility link at {body_model}."
        )
    utility_root = gvhmr_root / "hmr4d/utils/body_model"
    smplx_to_smpl_path = utility_root / "smplx2smpl_sparse.pt"
    joint_regressor_path = utility_root / "smpl_neutral_J_regressor.pt"
    for path in (smplx_to_smpl_path, joint_regressor_path):
        if not path.is_file():
            raise AssetError(f"GVHMR body-model utility is missing: {path}")

    torch_device = torch.device(device)
    support, weights, regressor_metadata = _load_regressor(regressor_path, torch_device)
    with _gvhmr_geometry_context(gvhmr_root):
        from hmr4d.utils.geo_transform import apply_T_on_points, compute_T_ayfz2ay
        from hmr4d.utils.smplx_utils import make_smplx

        smplx = make_smplx("supermotion").to(torch_device).eval()
        global_parameters = {name: value.to(torch_device) for name, value in motion.smpl_params_global.items()}
        incam_parameters = {name: value.to(torch_device) for name, value in motion.smpl_params_incam.items()}
        with torch.inference_mode():
            vertices_global = smplx(**global_parameters).vertices.detach()
            vertices_incam = smplx(**incam_parameters).vertices.detach()
        if tuple(vertices_global.shape[1:]) != (10475, 3) or vertices_incam.shape != vertices_global.shape:
            raise FourDAnyoneError(
                "Expected matching global/incam SMPL-X vertices [frames,10475,3], got "
                f"{tuple(vertices_global.shape)} and {tuple(vertices_incam.shape)}."
            )
        keypoints_global = (vertices_global[:, support] * weights[None, :, :, None]).sum(dim=2)
        keypoints_incam = (vertices_incam[:, support] * weights[None, :, :, None]).sum(dim=2)
        smplx_to_smpl = torch.load(smplx_to_smpl_path, map_location=torch_device, weights_only=True)
        joint_regressor = torch.load(joint_regressor_path, map_location=torch_device, weights_only=True)
        vertices_smpl = torch.stack([torch.matmul(smplx_to_smpl, frame) for frame in vertices_global])
        offset = torch.einsum("jv,vi->ji", joint_regressor, vertices_smpl[0])[0]
        offset = offset.clone()
        offset[1] = vertices_smpl[..., 1].min()
        vertices_offset = vertices_smpl - offset
        first_joints = torch.einsum("jv,lvi->lji", joint_regressor, vertices_offset[[0]])
        transform = compute_T_ayfz2ay(first_joints, inverse=True)
        vertices_world = apply_T_on_points(vertices_offset, transform)
        keypoints_world = apply_T_on_points(keypoints_global - offset, transform)
        joints_world = torch.einsum("jv,lvi->lji", joint_regressor, vertices_world)
        mesh_world = (
            apply_T_on_points(vertices_global - offset, transform).detach().cpu().numpy().astype(np.float32)
            if include_mesh
            else None
        )
        mesh_faces = np.asarray(smplx.faces, dtype=np.uint32) if include_mesh else None

    world_transform = transform[0].detach().clone()
    world_transform[:3, 3] -= world_transform[:3, :3] @ offset
    result = _BodyGeometry(
        vertices_world.detach().cpu().numpy().astype(np.float32),
        joints_world.detach().cpu().numpy().astype(np.float32),
        keypoints_world.detach().cpu().numpy().astype(np.float32),
        keypoints_incam.detach().cpu().numpy().astype(np.float32),
        world_transform.detach().cpu().numpy().astype(np.float64),
        regressor_metadata,
        mesh_world,
        mesh_faces,
    )
    del smplx, vertices_global, vertices_incam, vertices_smpl, vertices_world, keypoints_global, keypoints_world
    torch.cuda.empty_cache()
    return result


def _front_direction(joints: np.ndarray) -> np.ndarray:
    first = joints[0]
    left = first[1, [0, 2]] - first[2, [0, 2]] + first[16, [0, 2]] - first[17, [0, 2]]
    norm = float(np.linalg.norm(left))
    if norm <= 1e-8:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)
    left /= norm
    return np.array([left[1], 0.0, -left[0]], dtype=np.float64)


def _projection_shape(height: int, width: int, max_render_height: int = 1280) -> tuple[int, int]:
    divisor = 2
    while height / divisor > max_render_height:
        divisor += 1
    return height // divisor, width // divisor


def _output_skeleton_shape(height: int, width: int) -> tuple[int, int]:
    while max(height, width) > INFERENCE.skeleton_max_dimension:
        height //= 2
        width //= 2
    return max(2, height - height % 2), max(2, width - width % 2)


def _scale_crop(crop: Crop, *, scale_y: float, scale_x: float) -> Crop:
    original_height = max(1, int(round(crop.original_height * scale_y)))
    original_width = max(1, int(round(crop.original_width * scale_x)))
    top = min(max(0, int(round(crop.top * scale_y))), original_height - 1)
    left = min(max(0, int(round(crop.left * scale_x))), original_width - 1)
    height = min(max(1, int(round(crop.height * scale_y))), original_height - top)
    width = min(max(1, int(round(crop.width * scale_x))), original_width - left)
    return Crop(
        top,
        left,
        height,
        width,
        original_height,
        original_width,
        crop.output_height,
        crop.output_width,
    )


def _cropped_camera(camera: Camera, crop: Crop) -> Camera:
    intrinsic = transform_intrinsics(np.asarray(camera.K), crop)
    return replace(
        camera,
        K=tuple(tuple(float(value) for value in row) for row in intrinsic),
        image_width=crop.output_width,
        image_height=crop.output_height,
    )


def _resized_camera(camera: Camera, image_height: int, image_width: int) -> Camera:
    intrinsic = np.asarray(camera.K, dtype=np.float64).copy()
    intrinsic[0] *= image_width / camera.image_width
    intrinsic[1] *= image_height / camera.image_height
    intrinsic[2, 2] = 1.0
    return replace(
        camera,
        K=tuple(tuple(float(value) for value in row) for row in intrinsic),
        image_width=image_width,
        image_height=image_height,
    )


def _preview_path(path: Path) -> Path:
    """The skeleton video's half-size copy the run's Rerun view logs as it is."""

    return path.with_suffix(".preview.mp4")


SOURCE_MASK_VIDEO: str = "source_mask.mp4"
"""BiRefNet's source masks at a quarter of the clip's size, for viewing only."""


def viewer_masks(masks: Tensor) -> Tensor:
    """The masks at a quarter of their size, trimmed to even sides (4:2:0 H.264 needs them)."""
    quarter = masks[:, ::4, ::4]
    return quarter[:, : quarter.shape[1] // 2 * 2, : quarter.shape[2] // 2 * 2]


def build_skeleton_conditioning(
    *,
    motion: MotionResult,
    clip: CanonicalClip,
    regressor_path: str | Path,
    foreground_model_path: str | Path,
    gvhmr_root: str | Path,
    output_dir: str | Path,
    device: str,
    view_plan: ViewPlan,
    reference_video_paths: tuple[Path, ...] = (),
    cancel: Event | None = None,
    checkpoint_path: str | Path | None = None,
) -> Conditioning:
    """Build source, RCP, and target conditioning on one camera grid; a set ``cancel`` stops between its steps."""

    import torch

    from fdanyone.model.conditioning import InlinePoseEncoder, PoseFeatureBank, PoseFeatureCache

    gvhmr_root, _ = validate_gvhmr(gvhmr_root)
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    inline_pose = InlinePoseEncoder(checkpoint_path, device) if checkpoint_path is not None else None
    nvenc = _NvencPool(max_workers=3, max_in_flight=3)
    try:
        with open_foreground_model(foreground_model_path, clip.pixels.device) as fg_model:
            reference_videos, reference_records = _prepare_references(
                reference_video_paths, clip, foreground_model_path, root, cancel, foreground_model=fg_model, nvenc=nvenc
            )
            LOGGER.info("Estimating source foreground masks with BiRefNet")
            masks = predict_foreground_masks(clip.pixels, foreground_model_path, model=fg_model)
        raise_if_stopped(cancel)
        geometry = _body_geometry(motion, Path(regressor_path), gvhmr_root, device)
        raise_if_stopped(cancel)
        input_framing = analyze_input_framing(
            geometry.keypoints_incam,
            KEYPOINT_NAMES,
            motion.K_fullimg.detach().cpu().numpy(),
            motion.observed_keypoints_2d.detach().cpu().numpy(),
            masks,
        )

        targets = geometry.vertices_world.mean(axis=1)
        targets[:, 1] = 0.0
        center = targets.mean(axis=0)
        front_direction = _front_direction(geometry.joints_world)
        reference_K = reference_intrinsics(clip.height, clip.width)
        framing_pitches = tuple(dict.fromkeys((*view_plan.layer_pitches, int(CAMERA.pitch_degrees))))

        def camera_factory(radius: float, target_height: float) -> tuple[Camera, ...]:
            # A full safety ring at every requested pitch keeps framing independent
            # of view density while covering all target and canonical RCP cameras.
            candidate_center = center.copy()
            candidate_center[1] = target_height
            return tuple(
                camera
                for layer_index, pitch in enumerate(framing_pitches)
                for camera in camera_ring(
                    center=candidate_center,
                    front_direction=front_direction,
                    K=reference_K,
                    image_height=clip.height,
                    image_width=clip.width,
                    radius=radius,
                    target_height=target_height,
                    spec=CameraConfig(count=CAMERA.count, pitch_degrees=float(pitch)),
                    layer_index=layer_index,
                    camera_id_offset=layer_index * CAMERA.count,
                )
            )

        projection_height, projection_width = _projection_shape(clip.height, clip.width)
        framing = solve_clip_framing(
            geometry.keypoints_world,
            KEYPOINT_NAMES,
            input_framing,
            camera_factory,
            projection_width / projection_height,
        )
        LOGGER.info(
            "Adaptive framing: input=%s confidence=%.3f radius=%.3f target_height=%.3f f/H=%.3f",
            input_framing.label,
            input_framing.confidence,
            framing.radius,
            framing.target_height,
            framing.focal_normalized,
        )
        center[1] = framing.target_height
        raw_intrinsic = reference_intrinsics(
            clip.height,
            clip.width,
            focal_normalized=framing.focal_normalized,
        )
        raw_target_cameras = camera_grid(
            center=center,
            front_direction=front_direction,
            K=raw_intrinsic,
            image_height=clip.height,
            image_width=clip.width,
            radius=framing.radius,
            target_height=framing.target_height,
            views_per_layer=view_plan.views_per_layer,
            layer_pitches=view_plan.layer_pitches,
            start_yaw=view_plan.start_yaw,
            yaw_span=view_plan.yaw_span,
        )

        source_crop = _foreground_crop(masks)
        target_crop = center_crop(clip.height, clip.width, INFERENCE.height, INFERENCE.width)
        skeleton_root = root / "goliath40"
        skeleton_root.mkdir()
        skeleton_height, skeleton_width = _output_skeleton_shape(clip.height, clip.width)
        body_height = estimate_body_height(geometry.keypoints_world, KEYPOINT_NAMES)
        np.save(root / "keypoints_3d.npy", geometry.keypoints_world)

        scores = np.ones(len(KEYPOINT_NAMES), dtype=np.float32)

        def skeleton_video(camera: Camera, path: Path) -> tuple[SkeletonVideo, Tensor | None]:
            """Draw one view's skeleton on the GPU, queue its MP4 + preview NVENC, and encode pose features inline."""
            projected, depths = [], []
            for frame_points in geometry.keypoints_world:
                xy, depth, _ = project_points(frame_points, camera)
                projected.append(xy)
                depths.append(depth)
            keypoint_depths = np.stack(depths)
            body_scales = projected_body_scales(
                keypoint_depths,
                KEYPOINT_NAMES,
                body_height,
                float(np.sqrt(raw_intrinsic[0, 0] * raw_intrinsic[1, 1])),
            )
            primitives = tuple(
                goliath40_primitives(
                    xy, depth, scores, canvas_height=clip.height, canvas_width=clip.width, output_height=skeleton_height,
                    output_width=skeleton_width, body_scale_px=float(scale),
                )
                for xy, depth, scale in zip(projected, keypoint_depths, body_scales, strict=True)
            )  # fmt: skip
            skeleton = SkeletonVideo(path, target_crop, primitives, skeleton_height, skeleton_width)
            frames = skeleton.render(device)
            preview = opencv_area_downscale_uint8(frames, (skeleton_height // 4 * 2, skeleton_width // 4 * 2))  # chunked
            nvenc.submit(frames.permute(0, 3, 1, 2), float(clip.fps), path, quality=INFERENCE.skeleton_nvenc_cq)
            nvenc.submit(preview.permute(0, 3, 1, 2), float(clip.fps), _preview_path(path))
            pose_feat = inline_pose.encode_frames(frames, target_crop) if inline_pose is not None else None
            del frames, preview
            return skeleton, pose_feat

        target_pairs = [skeleton_video(camera, skeleton_root / f"{camera.camera_id:02d}.mp4") for camera in raw_target_cameras]
        target_skeletons = tuple(pair[0] for pair in target_pairs)
        target_pose_list = [pair[1] for pair in target_pairs if pair[1] is not None]
        target_paths = tuple(skeleton.path for skeleton in target_skeletons)
        source_video = _source_video(clip.pixels, source_crop)
        # The masks at quarter size for the run's Rerun view; generation does not read it.
        nvenc.submit(viewer_masks(masks)[:, None].expand(-1, 3, -1, -1), float(clip.fps), root / SOURCE_MASK_VIDEO, quality=23)
        cropped_target_cameras = tuple(_cropped_camera(camera, target_crop) for camera in raw_target_cameras)

        rcp_pose_list: list[Tensor] = []
        if not view_plan.enable_rcp:
            raw_rcp_cameras: tuple[Camera, ...] = ()
            rcp_skeletons: tuple[SkeletonVideo, ...] = ()
            cropped_rcp_cameras: tuple[Camera, ...] = ()
        elif view_plan.is_canonical_target_ring:
            raw_rcp_cameras = tuple(raw_target_cameras[camera_id] for camera_id in view_plan.rcp_camera_ids)
            rcp_skeletons = tuple(target_skeletons[camera_id] for camera_id in view_plan.rcp_camera_ids)
            if inline_pose is not None:
                rcp_pose_list = [target_pose_list[camera_id] for camera_id in view_plan.rcp_camera_ids]
            cropped_rcp_cameras = tuple(cropped_target_cameras[camera_id] for camera_id in view_plan.rcp_camera_ids)
        else:
            canonical_cameras = camera_ring(
                center=center,
                front_direction=front_direction,
                K=raw_intrinsic,
                image_height=clip.height,
                image_width=clip.width,
                radius=framing.radius,
                target_height=framing.target_height,
                layer_index=-1,
            )
            raw_rcp_cameras = tuple(canonical_cameras[camera_id] for camera_id in view_plan.rcp_camera_ids)
            rcp_root = root / "rcp_goliath40"
            rcp_root.mkdir()
            rcp_pairs = [skeleton_video(camera, rcp_root / f"{camera.camera_id:02d}.mp4") for camera in raw_rcp_cameras]
            rcp_skeletons = tuple(pair[0] for pair in rcp_pairs)
            rcp_pose_list = [pair[1] for pair in rcp_pairs if pair[1] is not None]
            cropped_rcp_cameras = tuple(_cropped_camera(camera, target_crop) for camera in raw_rcp_cameras)

        pose_cache: PoseFeatureCache | None = None
        if inline_pose is not None:
            target_null = inline_pose.encode_null(motion.num_frames, target_crop.output_height, target_crop.output_width, view_plan.target_packed_views)
            target_bank = PoseFeatureBank(features=torch.stack(target_pose_list).contiguous(), null_features=target_null)
            rcp_bank: PoseFeatureBank | None = None
            if view_plan.enable_rcp:
                rcp_null = inline_pose.encode_null(motion.num_frames, target_crop.output_height, target_crop.output_width, 1)
                rcp_bank = PoseFeatureBank(features=torch.stack(rcp_pose_list).contiguous(), null_features=rcp_null)
            pose_cache = PoseFeatureCache(rcp=rcp_bank, target=target_bank)
        nvenc.wait()
    finally:
        try:
            nvenc.close(raise_on_error=False)
        finally:
            if inline_pose is not None:
                inline_pose.close()

    def camera_records(
        raw_cameras: tuple[Camera, ...],
        cropped_cameras: tuple[Camera, ...],
        paths: tuple[Path, ...],
    ) -> list[dict]:
        return [
            {
                **camera.to_dict(),
                "crop": asdict(target_crop),
                "raw_camera": raw.to_dict(),
                "skeleton_camera": _resized_camera(raw, skeleton_height, skeleton_width).to_dict(),
                "skeleton_video": path.relative_to(root).as_posix(),
            }
            for raw, camera, path in zip(raw_cameras, cropped_cameras, paths, strict=True)
        ]

    framing_payload = framing.to_dict()
    camera_payload = {
        "camera_model": "OPENCV",
        "world_frame": WORLD_FRAME,
        "camera_frame": CAMERA_FRAME,
        "front_camera_ids": list(view_plan.front_camera_ids),
        "motion_world": motion.motion_world,
        "motion_world_to_canonical_world": geometry.motion_world_to_canonical_world.tolist(),
        "ring_center": center.tolist(),
        "framing": framing_payload,
        "cameras": camera_records(raw_target_cameras, cropped_target_cameras, target_paths),
        "rcp_cameras": camera_records(raw_rcp_cameras, cropped_rcp_cameras, tuple(skeleton.path for skeleton in rcp_skeletons)),
    }
    write_json(root / "cameras.json", camera_payload)
    write_json(
        root / "metadata.json",
        {
            "view_plan": view_plan.to_dict(),
            "num_frames": motion.num_frames,
            "fps_num": clip.fps_num,
            "fps_den": clip.fps_den,
            "source_crop": asdict(source_crop),
            "references": reference_records,
            "source_crop_policy": {
                "subject": "fmask",
                "threshold": CROP.mask_threshold,
                "margins": CROP.margins,
                "allow_upscale": CROP.allow_upscale,
            },
            "foreground_model": {
                "repo_id": BIREFNET_REPO_ID,
                "revision": BIREFNET_REVISION,
                "image_size": FOREGROUND.image_size,
                "batch_size": FOREGROUND.batch_size,
            },
            "framing": framing_payload,
            "regressor_metadata": geometry.regressor_metadata,
            "keypoint_names": KEYPOINT_NAMES,
            "visible_keypoint_set": "goliath40",
            "skeleton_codec_boundary": "none: drawn on the GPU into the pose encoder's input",
            "skeleton_canvas": {"height": skeleton_height, "width": skeleton_width},
            "skeleton_draw_scale": {
                "mode": "kp3d",
                "body_height_3d": body_height,
                "body_reference_px": SKELETON.draw_body_reference_px,
            },
        },
    )
    return Conditioning(
        root=root,
        source_video=source_video,
        reference_videos=reference_videos,
        pose_cache=pose_cache,
        source_crop=source_crop,
        target_skeletons=target_skeletons,
        rcp_skeletons=rcp_skeletons,
        view_plan=view_plan,
        fps_num=clip.fps_num,
        fps_den=clip.fps_den,
        num_frames=motion.num_frames,
    )
