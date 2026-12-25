"""Marigold V2 depth and see-through depth, and how their log depth becomes a scene (documented here only).

**What Marigold gives.** One value ``v`` per pixel in [-1, 1], with ``log(depth) = slope * v + offset``. ``slope`` and
``offset`` are different for each photo and each output, and unknown; training maps the 2nd and 98th percentile of the
log depth to -1 and 1, so the nearest and farthest 2 % of a photo are flattened. There is no camera either. An unknown
``offset`` only scales the scene, but a wrong ``slope`` or focal length bends it: flat walls become curved. So
``exp(v)`` or ``v`` itself must not be used as relative depth.

**What fills the gap.** MoGe-2 sees the same photo and supplies three numbers and one mask:

- ``slope`` and ``offset``: the line from ``v`` to MoGe-2's log depth that most pixels agree on (within 5 %);
- the focal length, principal point in the centre. A caller who passes ``K_33`` gets exactly that camera instead, and
  MoGe-2 solves its depth for that field of view, so that ``slope`` fits it;
- the sky, where depth is ``inf``, disparity 0 and confidence 0.

The shape within that range is from Marigold alone. The depth is in MoGe-2's metres: a guess of the size, which is why
this is a relative predictor. At a window MoGe-2 can follow either the glass or the scene behind it, so see-through depth
is always computed together with the plain depth: they are matched to each other where the scene is opaque, and the one
that agrees better with MoGe-2 sets the line for both. (Fitted alone, a harbour behind a window came out 4 times too near.)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, NamedTuple, TypeAlias

import numpy as np
import torch
from jaxtyping import Bool, Float32, Int64, UInt8
from torch import Tensor

from monopriors.depth_utils import depth_to_disparity
from monopriors.models.marigold_v2 import (
    DEFAULT_BACKEND,
    DEFAULT_PRECISION,
    SEED,
    MarigoldV2,
    MarigoldV2Backend,
    MarigoldV2Output,
    MarigoldV2Precision,
    shared_marigold_v2,
)
from monopriors.models.metric_depth.base_metric_depth import MetricDepthPrediction
from monopriors.models.relative_depth.base_relative_depth import BaseRelativePredictor, BaseRelativePredictorConfig, RelativeDepthPrediction
from monopriors.models.relative_depth.moge_v2 import moge_v2_geometry

MarigoldV2DepthOutput: TypeAlias = Literal["depth", "see_through_depth"]

AGREEMENT_BAND: float = 0.05
"""Distance from the line within which a pixel supports it, in the units of the target (log metres: 5 %)."""
FLATTENED: float = 0.98
"""Values beyond this magnitude may be flattened by the percentile normalization; they do not vote."""
MIN_VOTERS: int = 1000
"""Fewest pixels a line is fitted to."""


@dataclass
class MarigoldV2RelativeConfig(BaseRelativePredictorConfig):
    """Configuration for Marigold V2 depth; needs a monoprior environment (diffusers, peft, bitsandbytes)."""

    output: MarigoldV2DepthOutput = "depth"
    """``depth`` stops at glass, ``see_through_depth`` gives the scene behind it and takes twice the time."""
    backend: MarigoldV2Backend = DEFAULT_BACKEND
    """``tensorrt`` is the fastest; its first use on a machine builds an engine for about 10 minutes. ``torch`` starts at once."""
    precision: MarigoldV2Precision = DEFAULT_PRECISION
    """``fp8`` is the faster one, ``nf4`` the arithmetic of the authors and the smaller one (``torch`` only)."""

    def setup(self, device: Literal["cpu", "cuda"]) -> MarigoldV2RelativePredictor:
        """Build the predictor on the backbone shared by all Marigold V2 predictors."""
        return MarigoldV2RelativePredictor(device=device, output=self.output, backend=self.backend, precision=self.precision)


class MarigoldV2RelativePredictor(BaseRelativePredictor[MarigoldV2]):
    """One Marigold V2 depth output, with MoGe-2's log range and the caller's or MoGe-2's camera."""

    def __init__(
        self,
        device: Literal["cpu", "cuda"],
        output: MarigoldV2DepthOutput = "depth",
        backend: MarigoldV2Backend = DEFAULT_BACKEND,
        precision: MarigoldV2Precision = DEFAULT_PRECISION,
    ) -> None:
        """Take the shared backbone, loading it if no other predictor holds it.

        Args:
            device: Must be ``"cuda"``.
            output: Depth output to predict.
            backend: What runs the transformer blocks.
            precision: Their arithmetic.
        """
        super().__init__()
        self.model: MarigoldV2 = shared_marigold_v2(device, backend, precision)
        self.output: MarigoldV2DepthOutput = output

    def __call__(self, rgb: UInt8[np.ndarray, "h w 3"], K_33: Float32[np.ndarray, "3 3"] | None = None) -> RelativeDepthPrediction:
        """Predict depth; see the module docstring for its meaning.

        Args:
            rgb: uint8 RGB image shaped ``h w 3``.
            K_33: Camera in pixels, returned unchanged. None: MoGe-2 estimates the focal length.

        Raises:
            ValueError: If the photo has no surface that both models agree on, such as a photo of the sky.
        """
        # See-through depth needs the plain depth for its scale: alone, it can only be fitted to a MoGe-2 that may follow the glass.
        outputs: tuple[MarigoldV2Output, ...] = ("depth",) if self.output == "depth" else ("depth", "see_through_depth")
        pixels: dict[MarigoldV2Output, Float32[Tensor, "3 h w"]] = self.model.predict_pixels(rgb, outputs)
        return log_depths_to_relative(pixels, moge_v2_geometry(self.model.moge, rgb, K_33))[self.output]


def log_depths_to_relative(
    pixels: Mapping[MarigoldV2Output, Float32[Tensor, "3 h w"]],
    moge: MetricDepthPrediction,
) -> dict[MarigoldV2Output, RelativeDepthPrediction]:
    """Turn one or both raw depth outputs of a photo into depth with a camera; see the module docstring.

    Args:
        pixels: Raw decoded pixels; outputs other than the two depths are ignored.
        moge: ``moge_v2_geometry`` of the same photo; its camera becomes the camera of the result.

    Raises:
        ValueError: If there is no surface, or no line that Marigold and MoGe-2 agree on.
    """
    raw: dict[MarigoldV2Output, Float32[Tensor, "h w"]] = {
        output: values.mean(dim=0) for output, values in pixels.items() if output in ("depth", "see_through_depth")
    }
    log_moge: Float32[Tensor, "h w"] = torch.from_numpy(moge.depth_meters).to(next(iter(raw.values())).device).log()
    surface: Bool[Tensor, "h w"] = torch.isfinite(log_moge)
    if surface.float().mean() < 0.01:
        raise ValueError("Marigold V2: the photo has no surface with a known distance.")
    voters: dict[MarigoldV2Output, Bool[Tensor, "h w"]] = {output: values.abs() < FLATTENED for output, values in raw.items()}
    aligned: dict[MarigoldV2Output, Float32[Tensor, "h w"]] = dict(raw)
    if len(raw) == 2:
        opaque: Bool[Tensor, "h w"] = voters["depth"] & voters["see_through_depth"]
        between: _Line = _fit_line(raw["depth"][opaque], raw["see_through_depth"][opaque])
        aligned["depth"] = between.slope * raw["depth"] + between.offset

    lines: list[_Line] = [_fit_line(values[surface & voters[output]], log_moge[surface & voters[output]]) for output, values in aligned.items()]
    line: _Line = max(lines, key=lambda candidate: candidate.support)
    if line.support < 0.3:
        print(f"Marigold V2: only {line.support:.0%} of the pixels agree with MoGe-2 within 5 %; the depth range is a weak guess.")

    predictions: dict[MarigoldV2Output, RelativeDepthPrediction] = {}
    for output, values in aligned.items():
        depth: Float32[np.ndarray, "h w"] = torch.where(surface, (line.slope * values + line.offset).exp(), torch.inf).numpy(force=True)
        predictions[output] = RelativeDepthPrediction(
            disparity=depth_to_disparity(depth, focal_length=int(moge.K_33[0, 0])),
            depth=depth,
            K_33=moge.K_33,
            confidence=moge.confidence,
        )
    return predictions


class _Line(NamedTuple):
    """``y = slope * x + offset``."""

    slope: float
    offset: float
    support: float
    """Fraction of the sampled points within ``AGREEMENT_BAND`` of the line."""


def _fit_line(x: Float32[Tensor, "n"], y: Float32[Tensor, "n"], n_proposals: int = 3000, n_points: int = 40000) -> _Line:
    """Rising line with the most support, refined by least squares on its supporters (the authors' ``align_depth``).

    Raises:
        ValueError: If there are too few points or no rising line through them.
    """
    error: ValueError = ValueError("Marigold V2: found no common line between the depths of this photo.")
    if len(x) < MIN_VOTERS:
        raise error
    generator: torch.Generator = torch.Generator(x.device).manual_seed(SEED)
    pick: Int64[Tensor, "p"] = torch.randint(len(x), (n_points,), device=x.device, generator=generator)
    x, y = x[pick], y[pick]
    pairs: Int64[Tensor, "2 k"] = torch.randint(n_points, (2, n_proposals), device=x.device, generator=generator)
    run: Float32[Tensor, "k"] = x[pairs[1]] - x[pairs[0]]
    slopes: Float32[Tensor, "k"] = (y[pairs[1]] - y[pairs[0]]) / run
    offsets: Float32[Tensor, "k"] = y[pairs[0]] - slopes * x[pairs[0]]
    keep: Bool[Tensor, "k"] = (run.abs() > 0.1) & (slopes > 0.0) & (slopes < 10.0)
    if not keep.any():
        raise error
    slopes, offsets = slopes[keep], offsets[keep]
    support: Int64[Tensor, "k"] = torch.cat(
        [((a[:, None] * x + b[:, None] - y).abs() < AGREEMENT_BAND).sum(dim=1) for a, b in zip(slopes.split(500), offsets.split(500), strict=True)]
    )
    best: Tensor = support.argmax()
    slope, offset = slopes[best], offsets[best]
    supporters: Bool[Tensor, "p"] = (slope * x + offset - y).abs() < AGREEMENT_BAND
    for _ in range(3):
        x_mean, y_mean = x[supporters].mean(), y[supporters].mean()
        slope = ((x[supporters] - x_mean) * (y[supporters] - y_mean)).sum() / ((x[supporters] - x_mean) ** 2).sum()
        offset = y_mean - slope * x_mean
        supporters = (slope * x + offset - y).abs() < AGREEMENT_BAND
    line: _Line = _Line(float(slope), float(offset), float(supporters.float().mean()))
    if not (line.slope > 0.0 and line.support > 0.05):  # also catches NaN
        raise error
    return line
