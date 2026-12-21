"""K1 stereo geometry, evaluation and QNN configuration. Torch operators live in htp_ops."""

from k1_stereo.calib import RawCameraCalib, RectifiedStereoCalib, X5CalibPayload, parse_x5_calib_payload, read_rrd_calib
from k1_stereo.metrics import (
    DepthComparisonMetrics,
    DumpEvalReport,
    VioMetricSummary,
    compute_depth_metrics,
    evaluate_against_vio,
    resize_depth_bilinear,
)
from k1_stereo.qnn_config import HtpTargetConfig, QuantizationSpec, build_16bit_overrides_from_node_names
from k1_stereo.rrd_stream import StereoLumaPair, iter_rrd_stereo_pairs, pack_x5_calib, write_stereo_luma_rrd, write_x5_stream

__all__ = [
    "DepthComparisonMetrics",
    "DumpEvalReport",
    "HtpTargetConfig",
    "QuantizationSpec",
    "RawCameraCalib",
    "RectifiedStereoCalib",
    "StereoLumaPair",
    "VioMetricSummary",
    "X5CalibPayload",
    "build_16bit_overrides_from_node_names",
    "compute_depth_metrics",
    "evaluate_against_vio",
    "iter_rrd_stereo_pairs",
    "pack_x5_calib",
    "parse_x5_calib_payload",
    "read_rrd_calib",
    "resize_depth_bilinear",
    "write_stereo_luma_rrd",
    "write_x5_stream",
]
