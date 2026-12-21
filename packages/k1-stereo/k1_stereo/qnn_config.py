"""Typed settings for QNN HTP conversion and context generation."""

import re
from dataclasses import dataclass, field
from typing import Literal

from serde import serde


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class HtpTargetConfig:
    """HTP backend settings for the K1 QCS8550."""

    soc_id: int = 43
    """QNN system-on-chip identifier."""
    dsp_arch: str = "v73"
    """Hexagon DSP architecture."""
    vtcm_mb: int = 8
    """Vector tightly coupled memory budget in MB."""
    opt_level: int = 3
    """Graph optimization level."""
    hvx_threads: int = 4
    """Hexagon vector worker count."""
    fp16_relaxed_precision: int = 0
    """Set to one to permit relaxed FP16 precision."""
    perf_profile: str = "burst"
    """HTP core performance profile."""
    rpc_control_latency_us: int = 40
    """RPC control latency in microseconds."""

    def __post_init__(self) -> None:
        if min(self.vtcm_mb, self.hvx_threads) <= 0 or self.rpc_control_latency_us < 0 or self.fp16_relaxed_precision not in (0, 1):
            raise ValueError("Invalid HTP memory, thread count, latency or precision flag")

    def to_htp_backend_dict(self, graph_name: str) -> dict[str, object]:
        """Build the QnnHtpNetRunExtensions configuration for one named graph."""
        if not graph_name.strip():
            raise ValueError("QNN graph name must be nonempty")
        return {
            "graphs": [
                {
                    "graph_names": [graph_name],
                    "vtcm_mb": self.vtcm_mb,
                    "O": self.opt_level,
                    "hvx_threads": self.hvx_threads,
                    "fp16_relaxed_precision": self.fp16_relaxed_precision,
                }
            ],
            "devices": [
                {
                    "soc_id": self.soc_id,
                    "dsp_arch": self.dsp_arch,
                    "cores": [{"core_id": 0, "perf_profile": self.perf_profile, "rpc_control_latency": self.rpc_control_latency_us}],
                }
            ],
        }


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class QuantizationSpec:
    """QNN converter precision and calibration policy."""

    precision: Literal["w8a8", "w8a16", "fp16"]
    """Weight and activation precision."""
    calibration: Literal["tf", "percentile", "sqnr"] = "percentile"
    """Activation range estimator."""
    percentile_value: float = 99.95
    """Upper percentile for range estimation."""
    enable_cle: bool = True
    """Apply cross-layer equalization."""
    per_channel: bool = True
    """Quantize weights per channel."""
    override_16bit_patterns: list[str] = field(default_factory=list)
    """Regular expressions for node or tensor names to retain at 16 bits."""

    def __post_init__(self) -> None:
        if not 0.0 < self.percentile_value <= 100.0:
            raise ValueError("Percentile must be in (0, 100]")


def build_16bit_overrides_from_node_names(node_outputs: list[tuple[str, list[str]]], patterns: list[str]) -> dict[str, object]:
    """Select 16-bit activations for QNN, always retaining final disparity.

    Args:
        node_outputs: ONNX node names paired with their output tensor names.
        patterns: Regular expressions matching either the node or an output.
    """
    regexes: list[re.Pattern[str]] = [re.compile(pattern) for pattern in patterns]
    selected: set[str] = {"disparity"}
    for node, outputs in node_outputs:
        for output in outputs:
            if output and any(regex.search(node) or regex.search(output) for regex in regexes):
                selected.add(output)
    return {
        "activation_encodings": {name: [{"bitwidth": 16, "dtype": "int"}] for name in sorted(selected)},
        "param_encodings": {},
    }


def _u16_encoding(low: float, high: float) -> list[dict[str, object]]:
    """Build an explicit non-clipping unsigned 16-bit QNN encoding."""
    if high <= low:
        raise ValueError(f"Expected high > low, got [{low}, {high}]")
    scale: float = (high - low) / 65535.0
    # QNN dequantizes as (q + offset) * scale, so the offset is negative for a positive low.
    offset: int = round(low / scale)
    return [{"bitwidth": 16, "dtype": "int", "is_symmetric": "False", "min": low, "max": high, "scale": scale, "offset": offset}]


LAS2S_HEAD16_TENSORS: dict[str, str] = {
    "/Softmax_output_0": "prob",
    "/Softmax_1_output_0": "prob",
    "disp_values": "bins",
    "/Mul_output_0": "bins",
    "/ReduceSum_output_0": "disp4",
    "/Mul_1_output_0": "disp",
    "/up_gather/Conv_output_0": "disp",
    "/Resize_output_0": "disp",
    "/Mul_2_output_0": "disp",
    "disparity": "disp",
}
"""LAS2-S regression-head tensors pinned to 16 bits, mapped to their value range (see the builder below).

The names are the ones ``torch.onnx.export`` gives the LAS2-S 544x448 head graph; the model ships outside
this repo, so they cannot be read from it here. QNN ignores an override whose tensor is missing, so after
any change to the exported head graph, list its tensor names and update this table.
"""
LAS2S_HEAD16_LOGIT_TENSORS: tuple[str, ...] = (
    "/cost_agg/Relu_1_output_0",
    "/refine_3/block/block.0/ConvTranspose_output_0",
)
"""Pre-softmax cost and upsample-mask logits that ``include_logits`` keeps in 16-bit dynamic range."""


def build_head16_noclip_overrides(
    max_disp_px: float = 128.0,
    num_disp_bins: int = 48,
    include_logits: bool = False,
) -> dict[str, object]:
    """Build QNN overrides keeping only the lightweight stereo regression head at 16 bits.

    Pins softmax probabilities to ``[0, 1]`` and disparity tensors to ``[0, max_disp_px]``
    so 16-bit quantization avoids both the 0.75 px 8-bit quarter-res staircase and close-range
    saturation from narrow calibration clips.

    Args:
        max_disp_px: Upper disparity bound in full-resolution pixels (128 px = 11.3 cm on K1).
        num_disp_bins: Number of quarter-resolution disparity planes (48 for LiteAnyStereo).
        include_logits: Also keep pre-softmax cost and upsample-mask logits in 16-bit dynamic range.
    """
    if max_disp_px <= 0.0 or num_disp_bins <= 1:
        raise ValueError("max_disp_px must be positive and num_disp_bins must exceed 1")
    disp_u16: list[dict[str, object]] = _u16_encoding(0.0, max_disp_px)
    disp4_u16: list[dict[str, object]] = _u16_encoding(0.0, max_disp_px / 4.0)
    bins_u16: list[dict[str, object]] = _u16_encoding(0.0, float(num_disp_bins - 1))
    prob_u16: list[dict[str, object]] = _u16_encoding(0.0, 1.0)
    ranges: dict[str, list[dict[str, object]]] = {"prob": prob_u16, "bins": bins_u16, "disp4": disp4_u16, "disp": disp_u16}
    activations: dict[str, list[dict[str, object]]] = {name: ranges[kind] for name, kind in LAS2S_HEAD16_TENSORS.items()}
    if include_logits:
        for name in LAS2S_HEAD16_LOGIT_TENSORS:
            activations[name] = [{"bitwidth": 16, "dtype": "int"}]
    return {"activation_encodings": activations, "param_encodings": {}}
