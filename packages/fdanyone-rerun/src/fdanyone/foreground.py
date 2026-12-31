"""Pinned BiRefNet inference over the canonical source clip, on the clip's own (GPU) frames."""

from __future__ import annotations

import gc
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from fdanyone.config import FOREGROUND

if TYPE_CHECKING:
    import torch
    from torch import Tensor

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
_TRT_IMAGE_SIZE: tuple[int, int] = (1024, 1024)
_TRT_BATCH_SIZE: int = 8


@dataclass(slots=True)
class LoadedForegroundModel:
    """One loaded BiRefNet instance (TensorRT engine on CUDA when available, else fp16 PyTorch)."""

    _model: Callable[[Tensor], Sequence[Tensor]] | None
    """Underlying callable taking fp16 ImageNet-normalised ``[b, 3, h, w]``; cleared on :meth:`close`."""
    default_batch_size: int
    """Batch size tuned for the loaded backend (8 for the static batch-8 TensorRT engine, ``FOREGROUND.batch_size`` otherwise)."""

    @property
    def model(self) -> Callable[[Tensor], Sequence[Tensor]]:
        if self._model is None:
            raise RuntimeError("LoadedForegroundModel has already been closed.")
        return self._model

    def close(self) -> None:
        """Release the underlying GPU model reference immediately."""

        self._model = None


def _load_foreground_model(model_path: str | Path, device: torch.device) -> LoadedForegroundModel:
    resolved = Path(model_path).expanduser().resolve()
    use_trt = (
        os.environ.get("FDANYONE_FOREGROUND_TRT", "1") != "0"
        and device.type == "cuda"
        and FOREGROUND.image_size == _TRT_IMAGE_SIZE
    )
    if use_trt:
        try:
            from open4dgs.birefnet_trt import BiRefNetTrt, load_matte_model

            loaded = load_matte_model(resolved, device, backend="auto")
            batch_size = _TRT_BATCH_SIZE if isinstance(loaded, BiRefNetTrt) else FOREGROUND.batch_size
            return LoadedForegroundModel(_model=loaded, default_batch_size=batch_size)
        except ImportError:
            pass
    from transformers import AutoModelForImageSegmentation

    model = AutoModelForImageSegmentation.from_pretrained(
        str(resolved),
        local_files_only=True,
        trust_remote_code=True,
    )
    return LoadedForegroundModel(_model=model.eval().half().to(device), default_batch_size=FOREGROUND.batch_size)


@contextmanager
def open_foreground_model(model_path: str | Path, device: torch.device) -> Iterator[LoadedForegroundModel]:
    """Load BiRefNet once on ``device`` (reused across source + reference clips) and free GPU memory on exit."""

    import torch

    loaded = _load_foreground_model(model_path, device)
    try:
        yield loaded
    finally:
        loaded.close()
        del loaded
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def predict_foreground_masks(
    frames: Tensor,
    model_path: str | Path,
    *,
    batch_size: int | None = None,
    model: LoadedForegroundModel | None = None,
) -> Tensor:
    """Full-raster 8-bit foreground masks ``[frames, height, width]`` of RGB uint8 ``[frames, 3, height, width]``
    ``frames``, computed and returned on the frames' device.

    Upstream's PIL steps on the GPU (``simplecv.ops.gpu_image.pil_resize``): an antialiased bilinear resize to the model size (torchvision's Resize on a PIL
    image), ImageNet normalisation, fp16 BiRefNet, the sigmoid truncated to 8 bits (``to_pil_image``), then a bicubic
    resize back to the clip's raster (Pillow's default).
    """

    import torch
    from simplecv.ops.gpu_image import pil_resize

    if frames.ndim != 4 or frames.shape[0] == 0 or frames.shape[1] != 3 or frames.dtype != torch.uint8:
        raise ValueError(f"Foreground frames must be RGB uint8 [frames, 3, height, width], got {tuple(frames.shape)} {frames.dtype}.")
    if batch_size is not None and batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    device = frames.device
    height, width = frames.shape[-2:]
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    masks = torch.empty((frames.shape[0], height, width), dtype=torch.uint8, device=device)

    def _run(loaded: LoadedForegroundModel) -> Tensor:
        step = loaded.default_batch_size if batch_size is None else batch_size
        with torch.inference_mode():
            for start in range(0, frames.shape[0], step):
                batch = frames[start : start + step].float()
                inputs = ((pil_resize(batch, FOREGROUND.image_size, "bilinear") / 255.0 - mean) / std).half()
                predictions = loaded.model(inputs)[-1].sigmoid()  # in the model's fp16, as upstream
                quantised = predictions.mul(255.0).to(torch.uint8).float()  # to_pil_image truncates
                # Pillow's resize defaults to bicubic; torch's antialiased bicubic is Pillow's kernel (a = -0.5).
                full = pil_resize(quantised, (height, width), "bicubic")
                masks[start : start + step] = full[:, 0].to(torch.uint8)
                del batch, inputs, predictions, quantised, full
        return masks

    if model is not None:
        return _run(model)
    with open_foreground_model(model_path, device) as loaded:
        return _run(loaded)
