"""DMap behind LoopMap: dense matches from LoopMap's own features, then dense bundle adjustment of the cameras.

One LoopMap run gives the starting cameras, the depth and the features DMap matches on, so LoopMap is loaded once. The
result keeps LoopMap's depth, which has more pixels than DMap's and is as accurate per photo, and takes from DMap the
cameras and each photo's depth scale. DMap leaves out photos it cannot link to the others; those keep LoopMap's camera,
moved into the refined world.

Imported only by the ``dmap`` backend: ``recipes/dmap-src`` is installed in the monoprior environments alone.
"""

import gc
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import torch
from dmap.config import Camera, Config
from dmap.matcher.backends.loopmap import LoopMap
from dmap.matcher.weights import REGISTRY, Weights
from dmap.pipeline.frontend import InitGeometry, TrunkTokens
from dmap.pipeline.presets import PipelinePreset
from dmap.pipeline.reconstruct import aligned_start, camera_rows, matched_inputs, photo_headers, register
from dmap.pipeline.resolution import resolve_scene
from dmap.pipeline.scene import FrontEnd, fit_photos, load_front_end
from dmap.pipeline.solve import pose_rows
from dsolve.compiler.kernel.backend import cuda_arch, prepare_lowering
from dsolve.geometry import matrix_from_se3_rows, se3_rows_from_matrix
from huggingface_hub import hf_hub_download
from jaxtyping import Bool, Float32, Float64, Int64, UInt8
from numpy import ndarray
from PIL import Image
from torch import Tensor

from monopriors.models.multiview.multiview_predictor import LOOPMAP_CHECKPOINT_REVISION, LOOPMAP_REPO_ID, DMapFocal, UnsupportedPhotosError


def dmap_config(focal: DMapFocal) -> Config:
    """DMap's defaults, except that our cameras are pinholes and a free principal point drifts when there are few photos."""
    return Config(camera=Camera(model="PINHOLE", principal_point="held", turn="off", sharing="per-image" if focal == "per-photo" else "auto"))


@dataclass(frozen=True, slots=True)
class SceneGeometry:
    """Cameras and depth of every photo in one world of arbitrary scale."""

    world_T_cam: Float64[ndarray, "n 4 4"]
    """OpenCV camera-to-world poses."""
    intrinsics: Float64[ndarray, "n 3 3"]
    """Pinhole intrinsics in pixels of the depth grid; the first pixel's centre is (0.5, 0.5)."""
    depth: Float32[ndarray, "n h w"]
    """LoopMap's depth along the camera axis; the grid covers the whole photo."""
    refined: Bool[ndarray, "n"]
    """Whether DMap solved this camera; False where LoopMap's is kept."""
    loopmap_only: str | None = None
    """Why this is LoopMap's own result, when DMap refined no camera."""


@dataclass(frozen=True, slots=True)
class RefinedCameras:
    """What the bundle adjustment solved, for the photos it kept."""

    views: Int64[ndarray, "k"]
    """Index of each refined photo in the input."""
    world_T_cam: Float64[ndarray, "k 4 4"]
    """OpenCV camera-to-world poses in the refined world."""
    intrinsics: Float64[ndarray, "k 3 3"]
    """Pinhole intrinsics in pixels of LoopMap's depth grid."""
    depth: Float32[ndarray, "k grid_h grid_w"]
    """Solved depth on the match grid; 0 where there is none."""


def _from_rows(rows: Float64[ndarray, "n 12"]) -> Float64[ndarray, "n 4 4"]:
    world_T_cam: Float64[ndarray, "n 4 4"] = np.tile(np.eye(4), (len(rows), 1, 1))
    world_T_cam[:, :3] = matrix_from_se3_rows(rows)
    return world_T_cam


MIN_PARALLAX: float = 0.01
"""Least distance between the outermost cameras, in median depths. Photos from one spot give LoopMap cameras at most 0.001 apart;
the closest of 47 evaluation sets were 0.23 apart. Without parallax nothing ties DMap's depth scale of one photo to the next."""


def combine(start: SceneGeometry, cameras: RefinedCameras) -> SceneGeometry:
    """Put the refined cameras and LoopMap's depth, at the refined scale, into one scene with every photo.

    Photos taken from one spot keep LoopMap's own result.
    """
    centres: Float64[ndarray, "k 3"] = start.world_T_cam[cameras.views, :3, 3]
    spread: float = float(np.linalg.norm(centres[:, None] - centres[None], axis=-1).max())
    if spread < MIN_PARALLAX * float(np.median(start.depth[cameras.views])):
        return replace(start, loopmap_only="the photos are all taken from one spot, so DMap has no parallax")
    kept: Bool[ndarray, "n"] = np.zeros(len(start.world_T_cam), dtype=bool)
    kept[cameras.views] = True
    start_rows: Float64[ndarray, "n 12"] = se3_rows_from_matrix(start.world_T_cam)
    refined_rows: Float64[ndarray, "n 12"] = start_rows.copy()
    refined_rows[cameras.views] = se3_rows_from_matrix(cameras.world_T_cam)
    aligned: tuple[Float64[ndarray, "n 12"], float] = aligned_start(start_rows, refined_rows, kept)

    world_T_cam: Float64[ndarray, "n 4 4"] = _from_rows(aligned[0])
    world_T_cam[cameras.views] = cameras.world_T_cam
    intrinsics: Float64[ndarray, "n 3 3"] = start.intrinsics.copy()
    intrinsics[cameras.views] = cameras.intrinsics
    depth: Float32[ndarray, "n h w"] = start.depth * np.float32(aligned[1])
    for view, solved in zip(cameras.views, cameras.depth, strict=True):
        coarse: Float32[ndarray, "grid_h grid_w"] = cv2.resize(start.depth[view], solved.shape[::-1], interpolation=cv2.INTER_NEAREST)
        both: Bool[ndarray, "grid_h grid_w"] = (solved > 0) & (coarse > 0)
        if both.any():
            depth[view] = start.depth[view] * np.median(solved[both] / coarse[both])
    return SceneGeometry(world_T_cam=world_T_cam, intrinsics=intrinsics, depth=depth, refined=kept)


class LoopMapWithStart(LoopMap):
    """DMap's LoopMap trunk that also keeps its cameras and depth: DMap itself drops those of the photos it leaves out."""

    start: SceneGeometry | None = None
    """LoopMap's result for the photos of the current call."""

    def run(self, images: Tensor, *, geometry_device: str | None = None) -> tuple[TrunkTokens, InitGeometry]:
        """Run DMap's trunk and keep a copy of its geometry off the GPU, where the solver needs the memory."""
        output: tuple[TrunkTokens, InitGeometry] = super().run(images, geometry_device=geometry_device)
        geometry: InitGeometry = output[1]
        self.start = SceneGeometry(
            world_T_cam=geometry.world_from_cam.double().numpy(force=True),
            intrinsics=geometry.K.double().numpy(force=True),
            depth=geometry.depth.float().numpy(force=True),
            refined=np.zeros(len(geometry.depth), dtype=bool),
        )
        return output


def _roma_refiner(local_files_only: bool) -> Path:
    """The convolutional refiner's checkpoint, in torch hub's cache like the other checkpoints without a Hugging Face repo."""
    weights: Weights = REGISTRY["romaomega"]
    assert weights.url is not None
    path: Path = Path(torch.hub.get_dir()) / "checkpoints" / weights.filename
    if not path.is_file():
        if local_files_only:
            raise FileNotFoundError(f"{path} is missing: download it from {weights.url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(weights.url, str(path), hash_prefix=weights.sha256)
    return path


@dataclass(frozen=True, slots=True)
class CheckpointFiles:
    """The three checkpoints of the backend."""

    trunk: Path
    """LoopMap."""
    matcher: Path
    """DMap's matcher for LoopMap's features."""
    refiner: Path
    """RoMa's convolutional refiner."""


def checkpoint_files(*, local_files_only: bool) -> CheckpointFiles:
    """Find the checkpoints, downloaded into the shared caches when they are missing.

    DMap's registry names its own two. LoopMap's is the revision that the ``loopmap`` backend loads, so it is cached once.
    """
    matcher: Weights = REGISTRY["dmap_loopmap"]
    assert matcher.hf is not None
    trunk: str = hf_hub_download(LOOPMAP_REPO_ID, "model.safetensors", revision=LOOPMAP_CHECKPOINT_REVISION, local_files_only=local_files_only)
    return CheckpointFiles(
        trunk=Path(trunk),
        matcher=Path(hf_hub_download(matcher.hf[0], matcher.filename, revision=matcher.hf[1], local_files_only=local_files_only)),
        refiner=_roma_refiner(local_files_only),
    )


class DMapRefiner:
    """LoopMap, DMap's matcher and its solver, resident on the GPU after the first call."""

    def __init__(self, *, local_files_only: bool) -> None:
        files: CheckpointFiles = checkpoint_files(local_files_only=local_files_only)
        # DMap knows a checkpoint by its file name, and `model.safetensors` is another model's there.
        self._links = tempfile.TemporaryDirectory(prefix="dmap-weights-")
        trunk: Path = Path(self._links.name) / REGISTRY["loopmap"].filename
        trunk.symlink_to(files.trunk.resolve())
        self._files: CheckpointFiles = replace(files, trunk=trunk)
        # Loaded in the first call, not here: DMap picks the memory settings from the photos and the free GPU memory.
        self._models: dict[object, torch.nn.Module] = {}
        # DMap asks for this before any Triton kernel of the process is built, so that its kernel cache is found again.
        prepare_lowering(cuda_arch(torch.device("cuda")))

    def __call__(self, rgb_list: list[UInt8[ndarray, "_ _ 3"]], *, focal: DMapFocal) -> SceneGeometry:
        """Reconstruct the photos; when DMap links no two of them, this is LoopMap's own result and no camera is refined."""
        with tempfile.TemporaryDirectory(prefix="dmap-photos-") as folder:
            photos_dir: Path = Path(folder) / "photos"
            photos_dir.mkdir()
            names: list[str] = [f"{index:06d}.bmp" for index in range(len(rgb_list))]
            for name, rgb in zip(names, rgb_list, strict=True):
                Image.fromarray(rgb).save(photos_dir / name)
            scene = resolve_scene(dmap_config(focal), photo_headers(photos_dir))
            canvas_wh: tuple[int, int] = scene.photos.frame.details()["canvas_wh"]
            # DMap plans the memory as if it had yet to load the models, so those already on the GPU count as free.
            held_bytes: int = sum(tensor.nbytes for model in self._models.values() for tensor in (*model.parameters(), *model.buffers()))
            try:
                pipeline: PipelinePreset = fit_photos(
                    scene.pipeline, LoopMapWithStart, [(len(names), canvas_wh)], None, "cuda", held_bytes=held_bytes
                )
            except ValueError as error:
                raise UnsupportedPhotosError(str(error)) from error
            front_end: FrontEnd = load_front_end(
                pipeline,
                trunk_weights=self._files.trunk,
                matcher_weights=self._files.matcher,
                refiner_weights=self._files.refiner,
                refiner_compile="fused",
                trunk=f"{__name__}:{LoopMapWithStart.__name__}",
                held=self._models,
            )
            trunk = front_end.trunk
            assert isinstance(trunk, LoopMapWithStart)
            try:
                inputs, _, _ = matched_inputs(front_end, pipeline, photos_dir, scene.photos, Path(folder), scene.known)
                result, _, kept, _ = register(inputs, pipeline.ba, scene.photos.sizes, print)
            except ValueError as error:
                if not str(error).startswith("No overlap"):
                    raise
                assert trunk.start is not None
                return replace(trunk.start, loopmap_only="no two photos overlap enough to match them")
            else:
                assert trunk.start is not None
                start: SceneGeometry = trunk.start
            finally:
                trunk.start = None

        grid_h, grid_w = start.depth.shape[1:]
        params: Float64[ndarray, "m 4"] = camera_rows(inputs, result).params[inputs.camera_of_view]
        intrinsics: Float64[ndarray, "m 3 3"] = np.tile(np.eye(3), (len(params), 1, 1))
        intrinsics[:, (0, 1, 0, 1), (0, 1, 2, 2)] = params * np.tile((grid_w, grid_h) / inputs.image_size(), 2)
        solved: Float32[Tensor, "pixels"] = 1 / result.solution["depth"].flatten().float()
        depth: Float32[ndarray, "m match_h match_w"] = np.zeros((inputs.n_views, *inputs.grid_hw), dtype=np.float32)
        depth[inputs.host_of_pixel, *inputs.pixel_rc.T] = torch.where(torch.isfinite(solved) & (solved > 0), solved, 0.0).numpy(force=True)
        cameras: RefinedCameras = RefinedCameras(
            views=np.array([names.index(name) for name in inputs.names], dtype=np.int64)[kept],
            world_T_cam=_from_rows(pose_rows(inputs, result)[1][kept]),
            intrinsics=intrinsics[kept],
            depth=depth[kept],
        )
        return combine(start, cameras)

    def to(self, device: str) -> None:
        """Move the loaded models; before the first call there are none."""
        for model in self._models.values():
            model.to(device)

    def unload(self) -> None:
        """Free the GPU memory; the next call loads the models again."""
        self._models.clear()
        gc.collect()  # DMap's models hold references to themselves

    def close(self) -> None:
        """Drop the models and the folder with the checkpoint link."""
        self.unload()
        self._links.cleanup()
