import pytest
from serde import SerdeError
from serde.json import from_json, to_json

from k1_stereo.qnn_config import (
    HtpTargetConfig,
    QuantizationSpec,
    _u16_encoding,
    build_16bit_overrides_from_node_names,
    build_head16_noclip_overrides,
)


def test_backend() -> None:
    assert HtpTargetConfig().to_htp_backend_dict("las2") == {
        "graphs": [{"graph_names": ["las2"], "vtcm_mb": 8, "O": 3, "hvx_threads": 4, "fp16_relaxed_precision": 0}],
        "devices": [{"soc_id": 43, "dsp_arch": "v73", "cores": [{"core_id": 0, "perf_profile": "burst", "rpc_control_latency": 40}]}],
    }


def test_quantization_spec() -> None:
    spec: QuantizationSpec = QuantizationSpec("w8a8", override_16bit_patterns=["Mul"])
    assert from_json(QuantizationSpec, to_json(spec)) == spec
    with pytest.raises(SerdeError):
        from_json(QuantizationSpec, '{"precision":"w4a4"}')
    with pytest.raises(ValueError):
        QuantizationSpec("w8a16", percentile_value=101.0)


def test_overrides() -> None:
    nodes: list[tuple[str, list[str]]] = [("refine_2", ["a", "b"]), ("other", ["Mul_4", "skip"])]
    assert build_16bit_overrides_from_node_names(nodes, [r"^refine_\d$", "Mul"]) == {
        "activation_encodings": {key: [{"bitwidth": 16, "dtype": "int"}] for key in ("a", "b", "Mul_4", "disparity")},
        "param_encodings": {},
    }


def test_head16_noclip_overrides() -> None:
    ov: dict[str, object] = build_head16_noclip_overrides(max_disp_px=128.0, num_disp_bins=48, include_logits=True)
    acts = ov["activation_encodings"]
    assert isinstance(acts, dict)
    assert len(acts) == 12
    assert acts["disparity"][0]["max"] == 128.0
    assert acts["/Softmax_output_0"][0]["max"] == 1.0
    assert ov["param_encodings"] == {}
    with pytest.raises(ValueError):
        build_head16_noclip_overrides(max_disp_px=0.0)


def test_u16_encoding_offset_round_trips_low_and_high() -> None:
    """QNN dequantizes (q + offset) * scale, so q=0 must map to low and q=65535 to high."""
    (enc,) = _u16_encoding(-2.0, 6.0)
    scale = float(enc["scale"])  # type: ignore[arg-type]
    offset = int(enc["offset"])  # type: ignore[call-overload]
    assert (0 + offset) * scale == pytest.approx(-2.0, abs=scale)
    assert (65535 + offset) * scale == pytest.approx(6.0, abs=scale)
