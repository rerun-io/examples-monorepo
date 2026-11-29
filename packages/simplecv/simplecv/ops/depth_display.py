"""Depth maps as pictures, on the GPU: OpenCV's turbo colours and a display range from percentiles, without a host copy."""

import numpy as np
import torch
from jaxtyping import Float, Float32, UInt8

_TURBO: dict[torch.device, UInt8[torch.Tensor, "256 3"]] = {}


def turbo_lut(device: torch.device) -> UInt8[torch.Tensor, "256 3"]:
    """OpenCV's ``COLORMAP_TURBO`` table as RGB, on ``device`` (built once per device)."""
    if device not in _TURBO:
        import cv2

        table: UInt8[np.ndarray, "256 3"] = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0, ::-1]
        _TURBO[device] = torch.from_numpy(np.ascontiguousarray(table)).to(device)
    return _TURBO[device]


def turbo_depth(depth: Float[torch.Tensor, "*shape"], lo: float, hi: float) -> UInt8[torch.Tensor, "*shape 3"]:
    """Depth in ``[lo, hi]`` as turbo RGB (the value scaled to 0-255 and truncated, as ``cv2.applyColorMap`` of
    ``(scaled * 255).astype(uint8)``); no depth (<= 0) stays black. On the depth's device."""
    scaled: torch.Tensor = ((depth.float() - lo) / max(hi - lo, 1e-6)).clamp(0.0, 1.0)
    rgb: torch.Tensor = turbo_lut(depth.device)[(scaled * 255).to(torch.uint8).long()]
    return torch.where((depth > 0)[..., None], rgb, torch.zeros_like(rgb))


def percentiles(values: Float32[torch.Tensor, " n"], quantiles: tuple[float, ...]) -> tuple[float, ...]:
    """``np.percentile``'s linear interpolation of a non-empty 1D tensor, on its device: the two ranks around each
    position by selection (``kthvalue``), not a sort (``torch.quantile`` stops at 2^24 values); one host copy."""
    count: int = values.numel()
    if count == 0:
        raise ValueError("percentiles of an empty tensor")
    positions: list[float] = [q / 100.0 * (count - 1) for q in quantiles]
    ranks: torch.Tensor = torch.stack(
        [values.kthvalue(rank).values for position in positions for rank in (int(position) + 1, min(int(position) + 2, count))]
    )
    bounds: list[float] = ranks.cpu().tolist()
    return tuple(bounds[2 * i] + (bounds[2 * i + 1] - bounds[2 * i]) * (position - int(position)) for i, position in enumerate(positions))


__all__ = ("percentiles", "turbo_depth", "turbo_lut")
