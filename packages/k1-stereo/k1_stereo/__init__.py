"""K1 stereo geometry, evaluation and QNN configuration. Torch operators live in htp_ops."""

from k1_stereo.calib import ClipHeader, RawCameraCalib, RectifiedStereoCalib, X5CalibPayload, parse_x5_calib_payload, read_clip_header
from k1_stereo.metrics import (
    DepthComparisonMetrics,
    DumpEvalReport,
    VioMetricSummary,
    compute_depth_metrics,
    evaluate_against_vio,
    resize_depth_bilinear,
)
from k1_stereo.qnn_config import HtpTargetConfig, QuantizationSpec, build_16bit_overrides_from_node_names

__all__ = [
    "ClipHeader",
    "DepthComparisonMetrics",
    "DumpEvalReport",
    "HtpTargetConfig",
    "QuantizationSpec",
    "RawCameraCalib",
    "RectifiedStereoCalib",
    "VioMetricSummary",
    "X5CalibPayload",
    "build_16bit_overrides_from_node_names",
    "compute_depth_metrics",
    "evaluate_against_vio",
    "parse_x5_calib_payload",
    "read_clip_header",
    "resize_depth_bilinear",
]
