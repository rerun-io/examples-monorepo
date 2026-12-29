"""One photo of a person in, one turntable video out: the person stays frozen in the pose of the photo and turns once."""

import functools
import gc
from pathlib import Path
from typing import Literal, TypeAlias, get_args

import cv2
import numpy as np
import torch
from jaxtyping import Float32, UInt8
from minimax_h3.download import h3_files, lora_path, models_dir
from numpy import ndarray
from PIL import Image
from torch import Tensor

from photo_spin.apis.download import BIREFNET, REF2V_TURBO
from photo_spin.h3 import H3, OnStage
from photo_spin.matte import GREY, CutOut, load_birefnet
from photo_spin.steps import StepName

Orientation: TypeAlias = Literal["auto", "portrait", "landscape"]
CANVAS_WH: dict[str, tuple[int, int]] = {"portrait": (768, 1344), "landscape": (1344, 768)}
MARGIN: float = 0.08
"""Free border on each side, as a fraction of the canvas."""
GPU_NEED_GB: dict[StepName, float] = {"cut_out": 3.0, "video": 19.0, "masks": 3.0, "scene": 12.0}
"""Free GPU memory that each step needs: the measured peak, with some room."""
PROMPT: str = (Path(__file__).parent / "prompt.txt").read_text()


class GpuBusyError(RuntimeError):
    """Another program holds the GPU."""


def require_free_gpu(free_gb: float, todo: list[StepName]) -> None:
    """Stop with one clear line, before anything is loaded.

    Raises:
        GpuBusyError: If a step of ``todo`` does not fit into ``free_gb``.
    """
    need: float = max((GPU_NEED_GB[name] for name in todo), default=0.0)
    if free_gb < need:
        raise GpuBusyError(f"The GPU is too full: this run needs {need:.0f} GB and {free_gb:.1f} GB are free. Close other GPU programs and try again.")


def free_gpu() -> None:
    """Give what a finished run held back to other programs; the models are in RAM."""
    gc.collect()
    torch.cuda.empty_cache()


def free_gpu_gb() -> float:
    """GPU memory that this process can get: what is free and what its own allocator keeps."""
    return (torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 2**30


def place_figure(rgb: UInt8[ndarray, "h w 3"], alpha: Float32[ndarray, "h w"], orientation: Orientation) -> UInt8[ndarray, "ch cw 3"]:
    """Put a cut-out person on a plain canvas, with room to turn.

    The centre of the matte goes on the vertical middle line, which is where the turn axis will be, and both sides get
    the width of the side that reaches further: an arm that points right points left half a turn later.

    Args:
        rgb: Foreground colours, ``UInt8[ndarray, "h w 3"]``.
        alpha: Matte from 0 to 1, ``Float32[ndarray, "h w"]``.
        orientation: Canvas shape; ``auto`` takes the one that shows the person larger.

    Raises:
        ValueError: If the matte is empty.
    """
    ys, xs = np.nonzero(alpha > 0.1)
    if len(xs) == 0:
        raise ValueError("No person found in the photo.")
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    axis: float = float((alpha.sum(axis=0) * (np.arange(alpha.shape[1]) + 0.5)).sum() / alpha.sum())
    reach: float = max(axis - x0, x1 - axis)

    def scale_on(name: str) -> float:
        width, height = CANVAS_WH[name]
        return (1 - 2 * MARGIN) * min(width / (2 * reach), height / (y1 - y0))

    name: str = max(CANVAS_WH, key=scale_on) if orientation == "auto" else orientation
    scale: float = scale_on(name)
    width, height = CANVAS_WH[name]
    # output pixel -> source pixel, for PIL
    left: float = axis - width / 2 / scale
    top: float = (y0 + y1) / 2 - height / 2 / scale
    affine: tuple[float, ...] = (1 / scale, 0.0, left, 0.0, 1 / scale, top)
    premultiplied: UInt8[ndarray, "h w 4"] = np.dstack([rgb * alpha[..., None], alpha * 255.0]).round().astype(np.uint8)
    warped: Float32[ndarray, "ch cw 4"] = np.asarray(
        Image.fromarray(premultiplied, "RGBA").transform((width, height), Image.Transform.AFFINE, affine, Image.Resampling.BICUBIC), dtype=np.float32
    )
    canvas: ndarray = warped[..., :3] + np.array(GREY, dtype=np.float32) * (1 - warped[..., 3:] / 255.0)
    return canvas.round().clip(0, 255).astype(np.uint8)


def fit_photo(photo: UInt8[ndarray, "h w 3"], size: tuple[int, int]) -> UInt8[ndarray, "ch cw 3"]:
    """A photo with its background as H3's reference: at most as many pixels as the video, sides a multiple of 32."""
    height, width = photo.shape[:2]
    scale: float = min(1.0, (size[0] * size[1] / (width * height)) ** 0.5)
    fitted: tuple[int, int] = (max(32, round(width * scale / 32) * 32), max(32, round(height * scale / 32) * 32))
    return np.asarray(Image.fromarray(photo).resize(fitted, Image.Resampling.LANCZOS))


class Models:
    """The models, each loaded by the first step that needs it and then kept in RAM."""

    @functools.cached_property
    def birefnet(self) -> torch.nn.Module:
        """For the cut-out and the masks; 0.5 GB, stays on the GPU."""
        return load_birefnet(models_dir() / BIREFNET.folder)

    @functools.cached_property
    def h3(self) -> H3:
        """For the video."""
        return H3(h3_files("ref2va"), lora_path(REF2V_TURBO))

    @property
    def video_model_loaded(self) -> bool:
        """Whether the next video starts without loading."""
        return "h3" in self.__dict__


def canvas_wh(picture: UInt8[ndarray, "h w 3"], orientation: Orientation) -> tuple[int, int]:
    """Size of the video; ``auto`` takes the shape of the picture."""
    wide: bool = picture.shape[1] > picture.shape[0]
    return CANVAS_WH[("landscape" if wide else "portrait") if orientation == "auto" else orientation]


def reference_picture(photo: UInt8[ndarray, "h w 3"], cut: CutOut | None, orientation: Orientation) -> UInt8[ndarray, "ch cw 3"]:
    """What H3 sees: the person on grey, or without a cut-out the photo itself."""
    if cut is None:
        return fit_photo(photo, canvas_wh(photo, orientation))
    return place_figure(cut.rgb[0].permute(1, 2, 0).numpy(), cut.alpha[0].numpy().astype(np.float32) / 255.0, orientation)


def draw(h3: H3, reference: UInt8[ndarray, "ch cw 3"], seed: int, orientation: Orientation, on_stage: OnStage) -> UInt8[Tensor, "n 3 h w"]:
    """The turntable video of a :func:`reference_picture`, in RAM."""
    return h3(reference, PROMPT, seed, canvas_wh(reference, orientation), on_stage).cpu()


def png(cut: CutOut, index: int) -> bytes:
    """One picture of ``cut`` as a PNG with transparency.

    Raises:
        OSError: If OpenCV cannot encode it; OpenCV itself only returns False.
    """
    bgra: UInt8[ndarray, "h w 4"] = torch.cat([cut.rgb[index].flip(0), cut.alpha[index][None]]).permute(1, 2, 0).contiguous().numpy()
    encoded, data = cv2.imencode(".png", bgra, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not encoded:
        raise OSError(f"Could not encode picture {index} as PNG")
    return data.tobytes()


ORIENTATIONS: tuple[Orientation, ...] = get_args(Orientation)
