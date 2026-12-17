"""Generate QNN HTP v73 backend, extension, and head16 quantization configs."""

import os
from dataclasses import dataclass
from pathlib import Path

import orjson

from k1_stereo.qnn_config import HtpTargetConfig, build_head16_noclip_overrides


@dataclass(frozen=True, slots=True)
class MakeQnnConfigsConfig:
    """Configuration for generating QNN HTP v73 compilation config files."""

    out_dir: Path
    """Directory where JSON config files are written."""
    graph_name: str = "las2s_head16"
    """QNN graph name embedded in htp_backend.json."""
    max_disp_px: float = 128.0
    """Upper disparity bound in full-resolution pixels for 16-bit head overrides."""
    num_disp_bins: int = 48
    """Number of quarter-resolution disparity planes (48 for LiteAnyStereo)."""
    include_logits: bool = True
    """Keep pre-softmax cost and upsample-mask logits in 16-bit dynamic range."""
    vtcm_mb: int = 8
    """Hexagon HTP VTCM allocation in MB (8 MB for QCS8550 HTP v73)."""
    opt_level: int = 3
    """HTP graph compiler optimization level (1-3)."""
    hvx_threads: int = 4
    """HTP HVX thread count."""
    qnn_sdk_root: Path | None = None
    """Qualcomm QNN SDK root; defaults to the QNN_SDK_ROOT environment variable."""

    @property
    def htp_ext_lib(self) -> Path:
        """Path to libQnnHtpNetRunExtensions.so written into htp_ext.json."""
        root: str | Path | None = self.qnn_sdk_root or os.environ.get("QNN_SDK_ROOT")
        if not root:
            raise ValueError("Pass --qnn-sdk-root or set QNN_SDK_ROOT to the Qualcomm QNN SDK root")
        return Path(root) / "lib" / "x86_64-linux-clang" / "libQnnHtpNetRunExtensions.so"

    def __post_init__(self) -> None:
        if not self.graph_name.strip():
            raise ValueError("graph_name must be non-empty")


@dataclass(frozen=True, slots=True)
class QnnConfigBundle:
    """Paths to generated QNN HTP config files and recommended converter flags."""

    overrides_path: Path
    """Path to head16_overrides.json."""
    backend_path: Path
    """Path to htp_backend.json."""
    ext_path: Path
    """Path to htp_ext.json."""
    converter_flags: tuple[str, ...]
    """Recommended qnn-onnx-converter quantization flags for HTP v73."""


def write_qnn_configs(config: MakeQnnConfigsConfig) -> QnnConfigBundle:
    """Write head16 quantization overrides and HTP v73 backend/extension configs."""
    config.out_dir.mkdir(parents=True, exist_ok=True)
    overrides_path: Path = config.out_dir / "head16_overrides.json"
    backend_path: Path = config.out_dir / "htp_backend.json"
    ext_path: Path = config.out_dir / "htp_ext.json"

    overrides: dict[str, object] = build_head16_noclip_overrides(
        max_disp_px=config.max_disp_px,
        num_disp_bins=config.num_disp_bins,
        include_logits=config.include_logits,
    )
    target: HtpTargetConfig = HtpTargetConfig(
        vtcm_mb=config.vtcm_mb,
        opt_level=config.opt_level,
        hvx_threads=config.hvx_threads,
    )
    backend_dict: dict[str, object] = target.to_htp_backend_dict(config.graph_name)
    ext_dict: dict[str, object] = {
        "backend_extensions": {
            "shared_library_path": str(config.htp_ext_lib),
            "config_file_path": str(backend_path.resolve()),
        }
    }

    overrides_path.write_bytes(orjson.dumps(overrides, option=orjson.OPT_INDENT_2) + b"\n")
    backend_path.write_bytes(orjson.dumps(backend_dict, option=orjson.OPT_INDENT_2) + b"\n")
    ext_path.write_bytes(orjson.dumps(ext_dict, option=orjson.OPT_INDENT_2) + b"\n")

    converter_flags: tuple[str, ...] = (
        "--act_bitwidth",
        "8",
        "--weights_bitwidth",
        "8",
        "--act_quantizer_calibration",
        "percentile",
        "--percentile_calibration_value",
        "99.95",
        "--param_quantizer_calibration",
        "sqnr",
        "--use_per_channel_quantization",
        "--algorithms",
        "cle",
        "--quantization_overrides",
        str(overrides_path.resolve()),
    )
    return QnnConfigBundle(
        overrides_path=overrides_path,
        backend_path=backend_path,
        ext_path=ext_path,
        converter_flags=converter_flags,
    )


def main(config: MakeQnnConfigsConfig) -> QnnConfigBundle:
    """Write QNN HTP config files and print their paths and recommended converter flags."""
    bundle: QnnConfigBundle = write_qnn_configs(config)
    print(f"overrides: {bundle.overrides_path}")
    print(f"backend:   {bundle.backend_path}")
    print(f"ext:       {bundle.ext_path}")
    print(f"flags:     {' '.join(bundle.converter_flags)}")
    return bundle
