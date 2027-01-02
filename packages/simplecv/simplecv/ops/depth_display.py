"""Depth maps as pictures, on the GPU: OpenCV's turbo colours and a display range from percentiles, without a host copy."""

import numpy as np
import torch
from jaxtyping import Float, Float16, UInt8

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


def _order_statistics_float16(values: Float16[torch.Tensor, " n"], ranks: list[int]) -> Float[torch.Tensor, " r"]:
    """The ``ranks``-th smallest values (1 = the smallest), as ``kthvalue`` orders them, from a histogram of the 65,536
    ``float16`` bit patterns: ~1 ms for 27M values on the GPU, where four ``kthvalue`` passes take ~660 ms.

    Inverting negative patterns and setting bit 15 of the others gives keys in the order of the values; NaNs sort last."""
    raw: torch.Tensor = values.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    keys: torch.Tensor = torch.where(raw >= 0x8000, (~raw) & 0xFFFF, raw | 0x8000)
    keys = torch.where((raw & 0x7FFF) > 0x7C00, 0xFFFF, keys)
    cdf: torch.Tensor = torch.bincount(keys, minlength=65536).cumsum(0)
    found: torch.Tensor = torch.searchsorted(cdf, torch.tensor(ranks, dtype=cdf.dtype, device=cdf.device))
    return torch.where(found >= 0x8000, found & 0x7FFF, (~found) & 0xFFFF).to(torch.int16).view(torch.float16).float()


def percentiles(values: Float[torch.Tensor, " n"], quantiles: tuple[float, ...]) -> tuple[float, ...]:
    """``np.percentile``'s linear interpolation of a non-empty 1D tensor, on its device: exact order statistics
    (``torch.quantile`` stops at 2^24 values) and one small host copy."""
    count: int = values.numel()
    if count == 0:
        raise ValueError("percentiles of an empty tensor")
    positions: list[float] = [q / 100.0 * (count - 1) for q in quantiles]
    ranks: list[int] = [rank for position in positions for rank in (int(position) + 1, min(int(position) + 2, count))]
    found: torch.Tensor = (
        _order_statistics_float16(values, ranks) if values.dtype == torch.float16 else torch.stack([values.kthvalue(rank).values for rank in ranks])
    )
    bounds: list[float] = found.cpu().tolist()
    return tuple(
        bounds[2 * i] if (position - int(position)) == 0.0 else bounds[2 * i] + (bounds[2 * i + 1] - bounds[2 * i]) * (position - int(position))
        for i, position in enumerate(positions)
    )


__all__ = ("percentiles", "turbo_depth", "turbo_lut")
