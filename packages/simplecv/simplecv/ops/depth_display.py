"""Depth maps as pictures, on the GPU: OpenCV's turbo colours and a display range from percentiles, without a host copy."""

import numpy as np
import torch
from jaxtyping import Float, UInt8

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


def _percentiles_float16(values: torch.Tensor, quantiles: tuple[float, ...]) -> tuple[float, ...]:
    """Exact linear-interpolated percentiles for finite ``float16`` tensors via an order-preserving 65536-bin histogram.

    IEEE-754 ``float16`` has only 65,536 bit patterns. Mapping negative bit patterns with bitwise NOT and setting bit 15
    on non-negative ones gives a strictly monotonic key in ``[0, 65535]``. ``torch.bincount`` + ``cumsum`` +
    ``searchsorted`` runs in ~1 ms on 27M GPU elements (vs ~660 ms for four ``kthvalue`` passes) with bit-exact results.
    """
    count: int = values.numel()
    raw: torch.Tensor = values.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    keys: torch.Tensor = torch.where(raw >= 0x8000, (~raw) & 0xFFFF, raw | 0x8000)
    # Match torch.kthvalue ordering: all NaNs (+NaN and -NaN) sort after +inf.
    keys = torch.where((raw & 0x7FFF) > 0x7C00, 0xFFFF, keys)
    cdf: torch.Tensor = torch.bincount(keys, minlength=65536).cumsum(0)
    positions: list[float] = [q / 100.0 * (count - 1) for q in quantiles]
    # 1-indexed order statistics (right=False finds the first key where cdf >= rank).
    target_ranks: torch.Tensor = torch.tensor(
        [rank for position in positions for rank in (int(position) + 1, min(int(position) + 2, count))],
        dtype=cdf.dtype,
        device=cdf.device,
    )
    found_keys: torch.Tensor = torch.searchsorted(cdf, target_ranks, right=False)
    decoded_u16: torch.Tensor = torch.where(found_keys >= 0x8000, found_keys & 0x7FFF, (~found_keys) & 0xFFFF)
    bounds: list[float] = decoded_u16.to(torch.int16).view(torch.float16).float().cpu().tolist()
    return tuple(
        bounds[2 * i] if (position - int(position)) == 0.0 else bounds[2 * i] + (bounds[2 * i + 1] - bounds[2 * i]) * (position - int(position))
        for i, position in enumerate(positions)
    )


def percentiles(values: Float[torch.Tensor, " n"], quantiles: tuple[float, ...]) -> tuple[float, ...]:
    """``np.percentile``'s linear interpolation of a non-empty 1D tensor, on its device.

    Uses an exact 65,536-bin bit-order histogram for finite ``float16`` tensors and selection (``kthvalue``) for other
    dtypes (``torch.quantile`` stops at 2^24 values); one small host copy.
    """
    count: int = values.numel()
    if count == 0:
        raise ValueError("percentiles of an empty tensor")
    if values.dtype == torch.float16:
        return _percentiles_float16(values, quantiles)
    positions: list[float] = [q / 100.0 * (count - 1) for q in quantiles]
    ranks: torch.Tensor = torch.stack(
        [values.kthvalue(rank).values for position in positions for rank in (int(position) + 1, min(int(position) + 2, count))]
    )
    bounds: list[float] = ranks.cpu().tolist()
    return tuple(
        bounds[2 * i] if (position - int(position)) == 0.0 else bounds[2 * i] + (bounds[2 * i + 1] - bounds[2 * i]) * (position - int(position))
        for i, position in enumerate(positions)
    )


__all__ = ("percentiles", "turbo_depth", "turbo_lut")
