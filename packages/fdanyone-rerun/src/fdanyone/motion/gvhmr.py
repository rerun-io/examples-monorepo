"""Classic GVHMR inference used by 4DAnyone.

The official demo imports training, evaluation, visualization, and
moving-camera modules eagerly. This file keeps the released static-camera path
in one place without exposing Hydra or backend abstractions to 4DAnyone users.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import types
import warnings
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

from fdanyone.assets import DOWNLOAD_COMMAND
from fdanyone.errors import AssetError, raise_if_stopped
from fdanyone.motion.result import SMPL_PARAMETER_NAMES, MotionResult
from fdanyone.vendor.pytorch3d_compat import install_if_needed as install_pytorch3d_compat
from fdanyone.video import CanonicalClip

if TYPE_CHECKING:
    from torch import Tensor

GVHMR_ASSETS = (
    "inputs/checkpoints/gvhmr/gvhmr_siga24_release.ckpt",
    "inputs/checkpoints/hmr2/epoch=10-step=25000.ckpt",
    "inputs/checkpoints/vitpose/vitpose-h-multi-coco.pth",
    "inputs/checkpoints/yolo/yolov8x.pt",
    "inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz",
)


def validate_gvhmr(root: str | Path) -> tuple[Path, str]:
    """Locate the GVHMR checkout and files consumed by inference."""

    path = Path(root).expanduser().resolve()
    required = ("hmr4d/__init__.py", "tools/demo/demo.py", *GVHMR_ASSETS)
    missing = [relative for relative in required if not (path / relative).is_file()]
    if missing:
        formatted = "\n  - ".join(missing)
        raise AssetError(
            f"GVHMR is incomplete under {path}. Run `{DOWNLOAD_COMMAND}`; missing:\n"
            f"  - {formatted}"
        )
    # A packaged GVHMR tree (recipes/gvhmr-src) is not a git checkout: it records its commit in REVISION.
    revision_file = path / "REVISION"
    if revision_file.is_file():
        revision = revision_file.read_text(encoding="utf-8").strip()
    else:
        try:
            revision = subprocess.check_output(
                ["git", "-C", str(path), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            raise AssetError(f"GVHMR must be a git checkout or carry a REVISION file: {path}") from exc
    if len(revision) != 40:
        raise AssetError(f"Cannot identify the GVHMR revision at {path}.")
    return path, revision


def hydra_override(name: str, value: str | Path) -> str:
    """Quote a path for the internal GVHMR Hydra config."""

    if not name.isidentifier():
        raise ValueError(f"Invalid Hydra field name: {name!r}.")
    return f"{name}={json.dumps(str(value), ensure_ascii=False)}"


def _full_frame_bbox_xyxy(width: int, height: int) -> tuple[float, float, float, float]:
    if width <= 0 or height <= 0:
        raise ValueError(f"Video dimensions must be positive, got {width}x{height}.")
    return 0.0, 0.0, float(width), float(height)


@contextmanager
def gvhmr_imports(root: Path) -> Iterator[None]:
    """Temporarily import GVHMR as if its checkout were the working tree."""

    old_cwd = Path.cwd()
    root_text = str(root)
    already_present = root_text in sys.path
    if not already_present:
        sys.path.insert(0, root_text)
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(old_cwd)
        if not already_present:
            with contextlib.suppress(ValueError):
                sys.path.remove(root_text)


@contextmanager
def _legacy_checkpoint_loading():
    """Restore pre-2.6 ``torch.load`` behavior for trusted GVHMR assets."""

    name = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    previous = os.environ.get(name)
    os.environ[name] = "1"
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Environment variable TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD detected.*",
                category=UserWarning,
            )
            yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def _install_optional_import_stubs() -> None:
    """Avoid visualization and moving-camera dependencies we never call."""

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("Wis3D visualization is not part of 4DAnyone inference.")

    if importlib.util.find_spec("wis3d") is None:
        module = types.ModuleType("hmr4d.utils.wis3d_utils")
        module.make_wis3d = unavailable
        module.add_motion_as_lines = unavailable
        sys.modules[module.__name__] = module

    def moving_camera_unavailable(*_args, **_kwargs):
        raise RuntimeError("SimpleVO is unavailable in the static-camera 4DAnyone runtime.")

    module = types.ModuleType("hmr4d.utils.preproc.relpose.simple_vo")
    module.SimpleVO = moving_camera_unavailable
    sys.modules[module.__name__] = module


def _register_inference_store() -> None:
    """Register only the Hydra groups referenced by GVHMR's demo config."""

    _install_optional_import_stubs()
    for module in (
        "hmr4d.model.gvhmr.gvhmr_pl_demo",
        "hmr4d.model.gvhmr.utils.endecoder",
        "hmr4d.network.gvhmr.relative_transformer",
    ):
        importlib.import_module(module)

    # GVHMR installs a colored handler on the root logger. Remove only that
    # duplicate because the public pipeline already owns a handler.
    logger_module = sys.modules.get("hmr4d.utils.pylogger")
    logger = getattr(logger_module, "Log", None)
    handler = getattr(logger_module, "ch", None)
    if (
        logger is not None
        and handler in logger.handlers
        and any(candidate is not handler for candidate in logger.handlers)
    ):
        logger.removeHandler(handler)


YOLO_IMAGE_SIZE: int = 640
"""GVHMR's tracker runs ultralytics' predictor defaults: 640 px letterbox, stride 32, rectangular (``rect=True``)."""
YOLO_CONF: float = 0.5
"""GVHMR's ``Tracker`` threshold (ultralytics' default is 0.25)."""
YOLO_IOU: float = 0.7
YOLO_MAX_DET: int = 300
YOLO_PAD_VALUE: float = 114.0
YOLO_BATCH: int = 16
CROP_BATCH: int = 16
"""Frames per GPU batch of the tracker and of the ViTPose/HMR2 crops (bounds the float scratch at 4K)."""
CROP_DOWNSCALE: float = 0.5
"""GVHMR's ``get_batch(img_ds=0.5)``: the crops are cut from the clip at half size."""
CROP_SIZE: int = 256


def _letterbox(frames: Tensor, size: int = YOLO_IMAGE_SIZE, stride: int = 32) -> Tensor:
    """ultralytics' ``LetterBox(auto=True)`` on the GPU: resize (bilinear, as cv2.INTER_LINEAR) into a stride-padded
    rectangle, centred on 114 grey; RGB float [0, 1] ``[b, 3, H, W]``."""

    import torch
    import torch.nn.functional as F

    height, width = frames.shape[-2:]
    ratio = min(size / height, size / width)
    new_width, new_height = round(width * ratio), round(height * ratio)
    pad_w, pad_h = (size - new_width) % stride / 2, (size - new_height) % stride / 2
    top, bottom = round(pad_h - 0.1), round(pad_h + 0.1)
    left, right = round(pad_w - 0.1), round(pad_w + 0.1)
    resized = frames.float()
    if (new_height, new_width) != (height, width):
        resized = F.interpolate(resized, size=(new_height, new_width), mode="bilinear", align_corners=False)
    resized = resized.round_().clamp_(0, 255)  # cv2.resize returns uint8
    out = torch.full((frames.shape[0], 3, new_height + top + bottom, new_width + left + right), YOLO_PAD_VALUE, device=frames.device)
    out[:, :, top : top + new_height, left : left + new_width] = resized
    return out.div_(255.0)


def _track_person(frames: Tensor, device: str) -> Tensor | None:
    """GVHMR's ``Tracker.get_one_track`` on GPU frames: YOLOv8x person boxes, BoT-SORT ids, the track with the largest
    summed area, gaps interpolated, smoothed twice. ``[frames, 4]`` xyxy on the CPU, or None when no track exists.

    The detector reads the decoded clip (no second decode of the file); the boxes cross to the host for the tracker,
    which is CPU code. Global motion compensation is off: the method assumes a static camera (``static_cam=true``),
    and BoT-SORT's optical flow needs host frames.
    """

    from collections import defaultdict

    import numpy as np
    import torch
    from hmr4d import PROJ_ROOT
    from hmr4d.utils.net_utils import moving_average_smooth
    from hmr4d.utils.seq_utils import frame_id_to_mask, get_frame_id_list_from_mask, linear_interpolate_frame_ids, rearrange_by_mask
    from ultralytics import YOLO
    from ultralytics.engine.results import Boxes
    from ultralytics.nn.autobackend import AutoBackend
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.utils import YAML, IterableSimpleNamespace, nms, ops
    from ultralytics.utils.checks import check_yaml

    yolo = YOLO(PROJ_ROOT / "inputs/checkpoints/yolo/yolov8x.pt")
    model = AutoBackend(model=yolo.model, device=torch.device(device), fp16=False, fuse=True, verbose=False).eval()
    settings = YAML.load(check_yaml("botsort.yaml"))
    tracker = BOTSORT(args=IterableSimpleNamespace(**{**settings, "gmc_method": "none"}))
    height, width = frames.shape[-2:]
    history: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
    with torch.inference_mode():
        for start in range(0, frames.shape[0], YOLO_BATCH):
            batch = _letterbox(frames[start : start + YOLO_BATCH])
            detections = nms.non_max_suppression(model(batch), YOLO_CONF, YOLO_IOU, [0], False, max_det=YOLO_MAX_DET, nc=0)
            for offset, detection in enumerate(detections):
                detection[:, :4] = ops.scale_boxes(batch.shape[2:], detection[:, :4], (height, width))
                tracks = tracker.update(Boxes(detection[:, :6], (height, width)).cpu().numpy(), None)
                for track in tracks:
                    # ultralytics' predictor clips each tracked box to the image (Results.update) before GVHMR reads it.
                    box = np.clip(track[:4], 0.0, (width, height, width, height)).astype(np.float32)
                    history[int(track[4])].append((start + offset, box))
    del model, yolo
    if not history:
        return None
    area = {key: sum(float((box[2] - box[0]) * (box[3] - box[1])) for _, box in rows) / (width * height) for key, rows in history.items()}
    rows = history[max(area, key=lambda key: area[key])]  # dict order breaks ties as GVHMR's sorted() does
    frame_ids = torch.tensor([frame for frame, _ in rows])
    boxes = torch.from_numpy(np.stack([box for _, box in rows]))
    mask = frame_id_to_mask(frame_ids, frames.shape[0])
    track = linear_interpolate_frame_ids(rearrange_by_mask(boxes, mask), get_frame_id_list_from_mask(~mask))
    track = moving_average_smooth(track, window_size=5, dim=0)
    return moving_average_smooth(track, window_size=5, dim=0).float()


def _person_crops(frames: Tensor, bbx_xys: Tensor) -> Tensor:
    """GVHMR's ``get_batch(img_ds=0.5)`` on the GPU: the clip at half size, blurred against aliasing where the crop
    shrinks it, affinely cut to 256 px around each box and normalised; ``[frames, 3, 256, 256]`` float on the device."""

    import kornia
    import torch
    import torch.nn.functional as F
    from hmr4d.network.hmr2.utils.preproc import IMAGE_MEAN, IMAGE_STD

    device = frames.device
    centers = bbx_xys[:, :2].to(device=device, dtype=torch.float32) * CROP_DOWNSCALE
    sizes = bbx_xys[:, 2].to(device=device, dtype=torch.float32) * CROP_DOWNSCALE
    sigmas = (sizes / CROP_SIZE / 2.0 - 1.0) / 2.0
    half = sizes / 2.0
    # cv2.getAffineTransform(src, dst) for src = (center - h, center + (h, -h), center), dst = (0, 0), (S - 1, 0), (S/2 - 0.5)*2.
    scale = (CROP_SIZE - 1) / (2.0 * half)
    affine = torch.zeros((frames.shape[0], 2, 3), device=device)
    affine[:, 0, 0] = scale
    affine[:, 1, 1] = scale
    affine[:, 0, 2] = -scale * (centers[:, 0] - half)
    affine[:, 1, 2] = -scale * (centers[:, 1] - half)
    mean = IMAGE_MEAN.to(device).view(1, 3, 1, 1)
    std = IMAGE_STD.to(device).view(1, 3, 1, 1)
    height, width = frames.shape[-2:]
    out = torch.empty((frames.shape[0], 3, CROP_SIZE, CROP_SIZE), device=device)
    for start in range(0, frames.shape[0], CROP_BATCH):
        stop = min(start + CROP_BATCH, frames.shape[0])
        # ffmpeg's scale filter (bicubic) in GVHMR's reader; antialiased like swscale's downscale.
        small = F.interpolate(
            frames[start:stop].float(), size=(int(height * CROP_DOWNSCALE), int(width * CROP_DOWNSCALE)), mode="bicubic", antialias=True, align_corners=False
        ).round_().clamp_(0, 255)
        blur = sigmas[start:stop] > (1.1 - 1.0) / 2.0  # GVHMR blurs when the downscale factor d > 1.1, sigma (d - 1) / 2
        if bool(blur.any()):
            sigma = sigmas[start:stop][blur].clamp_min(1e-3)
            small[blur] = kornia.filters.gaussian_blur2d(small[blur], (5, 5), torch.stack([sigma, sigma], dim=1), border_type="reflect").round_()
        crops = kornia.geometry.transform.warp_affine(small, affine[start:stop], (CROP_SIZE, CROP_SIZE), mode="bilinear", padding_mode="zeros", align_corners=True)
        out[start:stop] = (crops.round_().clamp_(0, 255) / 255.0 - mean) / std
    return out


@dataclass(frozen=True)
class _Preprocessed:
    """GVHMR's preprocessing outputs, in memory (its demo writes each to a file): CPU tensors, one row per frame."""

    bbx_xyxy: Tensor
    """Person box per frame ``[frames, 4]``."""
    bbx_xys: Tensor
    """ViTPose/HMR2 crop (centre x, centre y, size) per frame ``[frames, 3]``."""
    kp2d: Tensor
    """ViTPose COCO-17 keypoints with confidence ``[frames, 17, 3]``."""
    f_imgseq: Tensor
    """HMR2 image features ``[frames, 1024]``."""


def _run_preprocess(frames: Tensor, device: str, cancel: Event | None) -> _Preprocessed:
    """Tracker, ViTPose and image features from the GPU clip (``[frames, 3, h, w]`` uint8)."""

    import torch
    from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
    from hmr4d.utils.preproc.vitfeat_extractor import Extractor
    from hmr4d.utils.preproc.vitpose import VitPoseExtractor
    from hmr4d.utils.pylogger import Log

    started = Log.time()
    height, width = frames.shape[-2:]
    # ViTPose-H and HMR2 (~2.6 GB checkpoints each) build and load on threads while YOLO tracks: their constructors
    # read the checkpoints and copy them to the GPU, independent of the boxes. CUDA's current device is per thread:
    # the loads select this thread's device, or they would land on cuda:0.
    with ThreadPoolExecutor(
        max_workers=2,
        thread_name_prefix="gvhmr-load",
        initializer=torch.cuda.set_device,
        initargs=(torch.cuda.current_device(),),
    ) as loads:
        vitpose_model = loads.submit(VitPoseExtractor)
        feature_model = loads.submit(Extractor)
        bbx_xyxy = _track_person(frames, device)
        if bbx_xyxy is None:
            bbx_xyxy = torch.tensor(_full_frame_bbox_xyxy(width, height), dtype=torch.float32).repeat(frames.shape[0], 1)
            Log.warning(f"GVHMR tracker produced no usable person track; using a full-frame bbox for all {frames.shape[0]} frames.")
        bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()
        raise_if_stopped(cancel)
        crops = _person_crops(frames, bbx_xys)
        extractor = vitpose_model.result()
        keypoints = extractor.extract(crops, bbx_xys)
        del extractor, vitpose_model
        raise_if_stopped(cancel)
        extractor = feature_model.result()
        features = extractor.extract_video_features(crops, bbx_xys)
        del extractor, feature_model, crops
    Log.info("[Preprocess] End. Time elapsed: %.2fs", Log.time() - started)
    return _Preprocessed(bbx_xyxy=bbx_xyxy, bbx_xys=bbx_xys, kp2d=keypoints, f_imgseq=features)


def _load_data(preprocessed: _Preprocessed, length: int, width: int, height: int) -> dict:
    """Build the static-camera tensors consumed by GVHMR (its own dict, named as its demo names them)."""

    import torch
    from hmr4d.utils.geo.hmr_cam import estimate_K
    from hmr4d.utils.geo_transform import compute_cam_angvel

    rotation_world_to_camera = torch.eye(3).repeat(length, 1, 1)
    intrinsics = estimate_K(width, height).repeat(length, 1, 1)
    return {
        "length": torch.tensor(length),
        "bbx_xys": preprocessed.bbx_xys,
        "kp2d": preprocessed.kp2d,
        "K_fullimg": intrinsics,
        "cam_angvel": compute_cam_angvel(rotation_world_to_camera),
        "f_imgseq": preprocessed.f_imgseq,
    }


def preload_gvhmr(gvhmr_root: str | Path) -> None:
    """Import what ``run_gvhmr`` imports (torch, Hydra, Lightning, GVHMR, ultralytics) ahead of the request.

    It runs on a thread beside the clip decode: it puts the GVHMR tree on ``sys.path`` (as an installed package would
    be) but does not change the working directory, which every thread shares (``run_gvhmr`` does, on its own thread).
    """

    root, _ = validate_gvhmr(gvhmr_root)
    if str(root) not in sys.path:
        sys.path.append(str(root))
    with _legacy_checkpoint_loading():
        install_pytorch3d_compat()
        import hydra  # noqa: F401
        import torch  # noqa: F401
        from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL  # noqa: F401

        _register_inference_store()
        from hmr4d.utils.preproc import tracker, vitfeat_extractor, vitpose  # noqa: F401


def run_gvhmr(
    *,
    clip: CanonicalClip,
    output_dir: str | Path,
    gvhmr_root: str | Path,
    device: str,
    cancel: Event | None = None,
) -> MotionResult:
    """Recover static-camera human motion from the canonical source clip's decoded frames (``clip.pixels``); a set
    ``cancel`` stops between its steps (``RunCancelled``)."""

    root, revision = validate_gvhmr(gvhmr_root)
    output_root = Path(output_dir).expanduser().resolve()

    with gvhmr_imports(root), _legacy_checkpoint_loading():
        install_pytorch3d_compat()
        import hydra
        import torch
        from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
        from hmr4d.utils.net_utils import detach_to_cpu
        from hydra import compose, initialize_config_module

        _register_inference_store()
        with initialize_config_module(version_base="1.3", config_module="hmr4d.configs"):
            cfg = compose(
                config_name="demo",
                overrides=[
                    hydra_override("video_name", "canonical_clip"),
                    "static_cam=true",
                    "verbose=false",
                    "use_dpvo=false",
                    hydra_override("output_root", output_root),
                ],
            )
        preprocessed = _run_preprocess(clip.pixels, device, cancel)
        raise_if_stopped(cancel)
        data = _load_data(preprocessed, len(clip.frames), clip.width, clip.height)
        observed_keypoints_2d = data["kp2d"].detach().cpu()
        person_crops_xys = data["bbx_xys"].detach().cpu().float()
        person_boxes_xyxy = preprocessed.bbx_xyxy.float()  # kept for the run's Rerun view
        model: DemoPL = hydra.utils.instantiate(cfg.model, _recursive_=False)
        model.load_pretrained_model(cfg.ckpt_path)
        model = model.eval().to(device)
        with torch.inference_mode():
            prediction = detach_to_cpu(model.predict(data, static_cam=True))
        del model, data, preprocessed
        torch.cuda.empty_cache()

    result = MotionResult(
        gvhmr_revision=revision,
        fps=clip.fps,
        frame_timestamps_sec=tuple(float(frame.canonical_timestamp) for frame in clip.frames),
        source_frame_indices=tuple(frame.source_index for frame in clip.frames),
        source_pts=tuple(frame.source_pts for frame in clip.frames),
        source_size_bytes=clip.source_size_bytes,
        source_mtime_ns=clip.source_mtime_ns,
        image_height=clip.height,
        image_width=clip.width,
        smpl_params_global={name: prediction["smpl_params_global"][name] for name in SMPL_PARAMETER_NAMES},
        smpl_params_incam={name: prediction["smpl_params_incam"][name] for name in SMPL_PARAMETER_NAMES},
        K_fullimg=prediction["K_fullimg"],
        observed_keypoints_2d=observed_keypoints_2d,
        person_boxes_xyxy=person_boxes_xyxy,
        person_crops_xys=person_crops_xys,
    )
    result.validate(expected_frames=len(clip.frames))
    return result
