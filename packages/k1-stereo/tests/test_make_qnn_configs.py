"""Unit tests for QNN HTP config bundle generation."""

from pathlib import Path

import orjson
import pytest

from k1_stereo.apis.make_qnn_configs import MakeQnnConfigsConfig, QnnConfigBundle, write_qnn_configs


def test_write_qnn_configs_produces_valid_htp_bundle(tmp_path: Path) -> None:
    cfg: MakeQnnConfigsConfig = MakeQnnConfigsConfig(
        out_dir=tmp_path / "qnn",
        graph_name="las2s_test",
        max_disp_px=128.0,
        include_logits=True,
        qnn_sdk_root=tmp_path / "sdk",
    )
    bundle: QnnConfigBundle = write_qnn_configs(cfg)
    assert cfg.htp_ext_lib == tmp_path / "sdk/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so"

    assert bundle.overrides_path.exists()
    assert bundle.backend_path.exists()
    assert bundle.ext_path.exists()

    overrides: dict[str, object] = orjson.loads(bundle.overrides_path.read_bytes())
    activations: object = overrides["activation_encodings"]
    assert isinstance(activations, dict)
    assert len(activations) == 12
    assert "disparity" in activations
    assert "/cost_agg/Relu_1_output_0" in activations

    backend: dict[str, object] = orjson.loads(bundle.backend_path.read_bytes())
    graphs: object = backend["graphs"]
    assert isinstance(graphs, list) and len(graphs) == 1
    assert graphs[0]["graph_names"] == ["las2s_test"]
    assert graphs[0]["vtcm_mb"] == 8

    ext: dict[str, object] = orjson.loads(bundle.ext_path.read_bytes())
    ext_inner: object = ext["backend_extensions"]
    assert isinstance(ext_inner, dict)
    assert ext_inner["config_file_path"] == str(bundle.backend_path.resolve())

    assert "--use_per_channel_quantization" in bundle.converter_flags
    assert "--param_quantizer_calibration" in bundle.converter_flags
    assert "sqnr" in bundle.converter_flags


def test_make_qnn_configs_rejects_empty_graph_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="graph_name"):
        MakeQnnConfigsConfig(out_dir=tmp_path, graph_name="   ")
