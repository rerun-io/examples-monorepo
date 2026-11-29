"""Pinned BiRefNet inference over the canonical source clip, on the clip's own (GPU) frames."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import TYPE_CHECKING

from fdanyone.config import FOREGROUND

if TYPE_CHECKING:
    from torch import Tensor

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def predict_foreground_masks(
    frames: Tensor,
    model_path: str | Path,
    *,
    batch_size: int = FOREGROUND.batch_size,
) -> Tensor:
    """Full-raster 8-bit foreground masks ``[frames, height, width]`` of RGB uint8 ``[frames, 3, height, width]``
    ``frames``, computed and returned on the frames' device.

    Upstream's PIL steps on the GPU (``simplecv.ops.gpu_image.pil_resize``): an antialiased bilinear resize to the model size (torchvision's Resize on a PIL
    image), ImageNet normalisation, fp16 BiRefNet, the sigmoid truncated to 8 bits (``to_pil_image``), then a bicubic
    resize back to the clip's raster (Pillow's default).
    """

    import torch
    from simplecv.ops.gpu_image import pil_resize
    from transformers import AutoModelForImageSegmentation

    if frames.ndim != 4 or frames.shape[0] == 0 or frames.shape[1] != 3 or frames.dtype != torch.uint8:
        raise ValueError(f"Foreground frames must be RGB uint8 [frames, 3, height, width], got {tuple(frames.shape)} {frames.dtype}.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    device = frames.device
    height, width = frames.shape[-2:]
    model = AutoModelForImageSegmentation.from_pretrained(
        str(Path(model_path).expanduser().resolve()),
        local_files_only=True,
        trust_remote_code=True,
    )
    model = model.eval().half().to(device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    masks = torch.empty((frames.shape[0], height, width), dtype=torch.uint8, device=device)
    try:
        with torch.inference_mode():
            for start in range(0, frames.shape[0], batch_size):
                batch = frames[start : start + batch_size].float()
                inputs = ((pil_resize(batch, FOREGROUND.image_size, "bilinear") / 255.0 - mean) / std).half()
                predictions = model(inputs)[-1].sigmoid()  # in the model's fp16, as upstream
                quantised = predictions.mul(255.0).to(torch.uint8).float()  # to_pil_image truncates
                # Pillow's resize defaults to bicubic; torch's antialiased bicubic is Pillow's kernel (a = -0.5).
                full = pil_resize(quantised, (height, width), "bicubic")
                masks[start : start + batch_size] = full[:, 0].to(torch.uint8)
                del batch, inputs, predictions, quantised, full
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return masks
