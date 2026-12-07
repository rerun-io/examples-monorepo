"""PromptDA FP8 recipe: calibration recording, calibration hooks, the checks before quantising, and the FP8 engine."""

import os
from pathlib import Path

import pytest
import torch
from trtkit import TensorRtBackendConfig

from monopriors.models.depth_completion.prompt_da import PromptDAConfig
from monopriors.models.depth_completion.prompt_da_quantize import (
    PromptDACalibration,
    calibrate_promptda,
    load_calibration,
    quantize_promptda_onnx,
    save_calibration,
)


def _record(checkpoint: str = "sha0123456789ab") -> PromptDACalibration:
    return PromptDACalibration(
        checkpoint=checkpoint,
        image_hw=(56, 70),
        frames=2,
        linear_input_amax={"pretrained.blocks.0.attn.qkv": 3.5, "pretrained.blocks.0.mlp.fc2": 12.25},
        attention_amax=[(1.5, 2.0, 0.75), (0.1 + 0.2, 7.0, 1e-3)],
    )


def test_calibration_record_round_trips_through_the_calibration_recording(tmp_path: Path) -> None:
    """What is saved loads back equal: checkpoint, size, frame count, and every maximum bit for bit."""
    path: Path = tmp_path / "calibration.rrd"
    save_calibration(_record(), path)
    assert load_calibration(path) == _record()


@pytest.mark.parametrize("bad", [0.0, float("nan"), float("inf"), -1.0])
def test_calibration_rejects_maxima_that_give_no_fp8_scale(bad: float) -> None:
    """A zero, negative, NaN or infinite maximum would make a degenerate Q/DQ scale."""
    with pytest.raises(ValueError, match="positive and finite"):
        PromptDACalibration(checkpoint="sha0", image_hw=(56, 70), frames=1, linear_input_amax={"a": 1.0}, attention_amax=[(1.0, bad, 1.0)])


def test_loading_another_models_calibration_names_the_file(tmp_path: Path) -> None:
    from trtkit.calibration_rrd import CalibrationRecording, range_tables, write_calibration_rrd

    path: Path = tmp_path / "other.rrd"
    write_calibration_rrd(path, CalibrationRecording(properties={"model": "dinov3"}, tables=range_tables({"a": 1.0}, {"b": 1.0})))
    with pytest.raises(ValueError, match="other.rrd"):
        load_calibration(path)


def test_calibration_covers_every_linear_and_block_with_scaled_queries() -> None:
    """Every nn.Linear gets a maximum; attention maxima come per block; q is measured after the softmax scale."""
    from monopriors.third_party.promptda.promptda import PromptDA

    torch.manual_seed(11)
    network = PromptDA(encoder="vits", ckpt_path="/nonexistent/promptda.ckpt").eval()
    captured: dict[str, torch.Tensor] = {}
    probe = network.pretrained.blocks[3].attn.qkv.register_forward_hook(lambda _m, _i, out: captured.update(qkv=out))
    frames = [(torch.rand(2, 3, 56, 70), torch.rand(2, 1, 192, 256) + 0.5)]

    calibration: PromptDACalibration = calibrate_promptda(network, frames, checkpoint="sha0123456789ab")
    probe.remove()

    linears: set[str] = {name for name, module in network.named_modules() if isinstance(module, torch.nn.Linear)}
    assert set(calibration.linear_input_amax) == linears
    assert len(calibration.attention_amax) == len(network.pretrained.blocks) == 12
    assert (calibration.checkpoint, calibration.frames, calibration.image_hw) == ("sha0123456789ab", 2, (56, 70))
    # Block 3's raw q/k/v come from the probe; the record must hold |q| x head_dim^-0.5 (384 / 6 heads = 64 -> 1/8).
    qkv = captured["qkv"].reshape(2, -1, 3, 6, 64)
    q_raw, k_raw, v_raw = (float(qkv[:, :, slot].abs().amax()) for slot in range(3))
    assert calibration.attention_amax[3] == pytest.approx((q_raw / 8.0, k_raw, v_raw), rel=1e-6)


def test_fp8_needs_the_tensorrt_backend() -> None:
    with pytest.raises(ValueError, match="TensorRT backend"):
        PromptDAConfig(model_type="small", precision="fp8", calibration_path=Path("calibration.rrd")).setup()


def test_fp8_without_calibration_is_refused_before_any_export() -> None:
    """With the TensorRT backend selected, the missing calibration alone stops the setup."""
    with pytest.raises(ValueError, match="calibration_path"):
        PromptDAConfig(model_type="small", precision="fp8", backend=TensorRtBackendConfig()).setup()


@pytest.mark.parametrize(("checkpoint", "image_hw"), [("sha_other_student", (56, 70)), ("sha0123456789ab", (56, 84))])
def test_a_calibration_of_other_weights_or_another_size_is_refused(tmp_path: Path, checkpoint: str, image_hw: tuple[int, int]) -> None:
    """Two students of one architecture share every module name, so only the recorded identity and size can tell; the
    check runs before the graph (absent here) is read or a cached quantised graph is looked up."""
    calibration_path: Path = tmp_path / "calibration.rrd"
    save_calibration(_record(), calibration_path)
    with pytest.raises(ValueError, match="calibrated for checkpoint sha0123456789ab at \\(56, 70\\)"):
        quantize_promptda_onnx(tmp_path / "absent.onnx", calibration_path, checkpoint, image_hw)


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_the_fp8_predictor_builds_the_quantised_graph_and_tracks_fp16(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The graph the FP8 predictor hands TensorRT has 48 FP8 block linears and 12 FP8 attentions, and its depth stays
    within 3 % of the fp16 engine's."""
    pytest.importorskip("tensorrt", reason="TensorRT bindings live in the CUDA envs")
    import onnx

    import monopriors.models.depth_completion.prompt_da as prompt_da
    from monopriors.models.depth_completion.prompt_da import PromptDATrtPredictor, load_promptda_network
    from monopriors.models.depth_completion.prompt_da_export import resolve_checkpoint

    checkpoint = Path(os.environ.get("PROMPTDA_STUDENT_CKPT", "/mnt/nas/ssd-8tb/scratch/promptda-10x/winner/student_024411.ckpt"))
    if not checkpoint.is_file():
        pytest.skip(f"asset missing: PROMPTDA_STUDENT_CKPT={checkpoint}")
    image_hw: tuple[int, int] = (196, 252)
    generator = torch.Generator(device="cuda").manual_seed(0)
    # Smooth images (a coarse grid upsampled) and a prompt with a far wall and a near box, like a room.
    images = torch.nn.functional.interpolate(torch.rand((8, 3, 6, 8), device="cuda", generator=generator), size=image_hw, mode="bilinear")
    prompts = torch.full((8, 1, 192, 256), 3.0, device="cuda")
    prompts[:, :, 60:140, 80:180] = 1.2
    cache: Path = tmp_path / "cache"
    identity: str = resolve_checkpoint("small", checkpoint, cache).identity
    calibration_path: Path = tmp_path / "calibration.rrd"
    save_calibration(calibrate_promptda(load_promptda_network("small", checkpoint).cuda(), [(images[:4], prompts[:4])], identity), calibration_path)

    built: list[Path] = []
    real_create = prompt_da.create_runtime_from_onnx
    monkeypatch.setattr(prompt_da, "create_runtime_from_onnx", lambda path, backend: built.append(path) or real_create(path, backend))

    def run(fp8: bool) -> torch.Tensor:
        predictor = PromptDATrtPredictor(
            "small", image_hw, batch_size=8, cache_dir=cache, checkpoint_path=checkpoint,
            precision="fp8" if fp8 else "fp16", calibration_path=calibration_path if fp8 else None,
        )
        return predictor.runtime({"image": images[4:].contiguous(), "prompt_depth": prompts[4:].contiguous()})["depth"]

    fp16, fp8 = run(False), run(True)
    graph = onnx.load(str(built[-1]), load_external_data=False).graph
    fp8_weights: int = sum(1 for tensor in graph.initializer if tensor.name.endswith(".w_fp8"))
    fp8_attention_operands: int = sum(1 for node in graph.node if node.op_type == "QuantizeLinear" and node.output[0].endswith("_fp8.a_q8"))
    assert fp8_weights == 48, [t.name for t in graph.initializer if t.name.endswith(".w_fp8")][:5]
    assert fp8_attention_operands == 12 * 4
    relative = float(((fp8 - fp16).abs() / fp16.clamp_min(0.1)).mean())
    assert relative < 0.03, relative
