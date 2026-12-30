"""Person cut-outs with BiRefNet: soft mattes, and foreground colours without the old background."""

from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from jaxtyping import Float, Float32, UInt8
from torch import Tensor
from trtkit.on_demand import OnDemandGpu

MODEL_SIZE: int = 1024
GREY: tuple[int, int, int] = (160, 160, 160)
"""Behind a cut-out person: away from both white clothes and dark hair."""
MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


class CutOut(NamedTuple):
    """People without their background."""

    rgb: UInt8[Tensor, "n 3 h w"]
    """Foreground colours."""
    alpha: UInt8[Tensor, "n h w"]
    """Soft mattes, 0 to 255."""


class BiRefNet:
    """BiRefNet from a local Hugging Face snapshot, in fp16 (0.5 GB). It waits in RAM and visits the GPU for each :func:`cut_out`.

    The twin of ``open4dgs.masks.load_birefnet``, whose package brings a 4D trainer with it.
    """

    def __init__(self, snapshot: Path) -> None:
        from transformers import AutoModelForImageSegmentation

        net: Any = AutoModelForImageSegmentation.from_pretrained(str(snapshot.resolve()), local_files_only=True, trust_remote_code=True)
        self.net: torch.nn.Module = net.eval().half()
        self.weights: OnDemandGpu = OnDemandGpu(self.net)


def _box_blur(image: Float[Tensor, "1 c h w"], size: int) -> Float[Tensor, "1 c h w"]:
    """The mean of a square around each pixel, the borders repeated; rows first, then columns, which is the same and far less work."""
    before, after = size // 2, (size - 1) // 2
    rows: Tensor = F.avg_pool2d(F.pad(image, (before, after, 0, 0), mode="replicate"), (1, size), stride=1)
    return F.avg_pool2d(F.pad(rows, (0, 0, before, after), mode="replicate"), (size, 1), stride=1)


def _foreground(image: Float[Tensor, "1 3 h w"], alpha: Float[Tensor, "1 1 h w"]) -> Float[Tensor, "1 3 h w"]:
    """Foreground colours at soft edges (blur-fusion estimate, two passes), so that hair keeps no rim of the old background."""
    foreground: Tensor = image
    background: Tensor = image
    for size in (90, 6):
        weight: Tensor = _box_blur(alpha, size)
        near_foreground: Tensor = _box_blur(foreground * alpha, size) / (weight + 1e-5)
        background = _box_blur(background * (1 - alpha), size) / (1 - weight + 1e-5)
        foreground = (near_foreground + alpha * (image - alpha * near_foreground - (1 - alpha) * background)).clamp(0, 1)
    return foreground


def cut_out(model: BiRefNet, images: UInt8[Tensor, "n 3 h w"]) -> CutOut:
    """Cut the person out of every image on the GPU, one image at a time; the result is in RAM."""
    with model.weights.on_gpu(), torch.inference_mode():
        mean, std = (torch.tensor(values, device="cuda").view(1, 3, 1, 1) for values in (MEAN, STD))
        colours: list[Tensor] = []
        alphas: list[Tensor] = []
        for single in images.split(1):
            image: Float[Tensor, "1 3 h w"] = single.cuda().float() / 255.0
            small: Tensor = F.interpolate(image, size=(MODEL_SIZE, MODEL_SIZE), mode="bilinear", antialias=True, align_corners=False)
            logits: Tensor = model.net(((small - mean) / std).half())[-1].float()
            alpha: Tensor = F.interpolate(logits.sigmoid(), size=image.shape[2:], mode="bilinear", align_corners=False)
            colours.append((_foreground(image, alpha) * 255.0).round().to(torch.uint8).cpu())
            alphas.append((alpha[:, 0] * 255.0).round().to(torch.uint8).cpu())
    return CutOut(torch.cat(colours), torch.cat(alphas))


def composite(cut: CutOut, background: tuple[int, int, int]) -> UInt8[Tensor, "n 3 h w"]:
    """The person over one plain colour; frame by frame, because the float copy of a whole video is large."""
    plain: Float32[Tensor, "3 1 1"] = torch.tensor(background, dtype=torch.float32, device=cut.rgb.device).view(3, 1, 1)
    frames = (rgb * (alpha / 255.0) + plain * (1 - alpha / 255.0) for rgb, alpha in zip(cut.rgb, cut.alpha, strict=True))
    return torch.stack([frame.round().to(torch.uint8) for frame in frames])
