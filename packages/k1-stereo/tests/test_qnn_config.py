import pytest
from serde import SerdeError
from serde.json import from_json, to_json

from k1_stereo.qnn_config import HtpTargetConfig, QuantizationSpec, build_16bit_overrides_from_node_names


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
