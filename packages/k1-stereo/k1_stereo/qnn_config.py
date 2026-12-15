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
