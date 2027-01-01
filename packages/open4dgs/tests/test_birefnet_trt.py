"""BiRefNet's TensorRT path without a GPU: the DeformConv export, the snapshot identity and the engine-or-torch choice."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
torchvision = pytest.importorskip("torchvision")
pytest.importorskip("onnxscript")


class _Deform(torch.nn.Module):
    """BiRefNet's ``DeformableConv2d`` pattern: offsets and a 2*sigmoid modulation mask from plain convolutions."""

    def __init__(self) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(0)
        self.offset_conv = torch.nn.Conv2d(4, 18, 3, padding=1)
        self.modulator_conv = torch.nn.Conv2d(4, 9, 3, padding=1)
        self.weight = torch.nn.Parameter(torch.randn(6, 4, 3, 3, generator=gen))
        for conv in (self.offset_conv, self.modulator_conv):
            torch.nn.init.normal_(conv.weight, std=0.3, generator=gen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        offset = self.offset_conv(x)
        mask = 2.0 * torch.sigmoid(self.modulator_conv(x))
        return torchvision.ops.deform_conv2d(x, offset, self.weight, None, padding=(1, 1), mask=mask)


def test_deform_conv_exports_as_onnx_deformconv_with_torchvisions_values(tmp_path: Path) -> None:
    """The custom translation keeps torchvision's offset layout and modulation mask: ONNX Runtime's DeformConv gives the same output."""
    ort = pytest.importorskip("onnxruntime")
    from open4dgs.birefnet_trt import ONNX_OPSET, _deform_conv2d_onnx

    model = _Deform().eval()
    x = torch.randn(2, 4, 12, 10, generator=torch.Generator().manual_seed(1))
    path = tmp_path / "deform.onnx"
    torch.onnx.export(
        model,
        (x,),
        str(path),
        input_names=["x"],
        output_names=["y"],
        opset_version=ONNX_OPSET,
        dynamo=True,
        custom_translation_table={torch.ops.torchvision.deform_conv2d.default: _deform_conv2d_onnx},
    )
    import onnx

    assert "DeformConv" in {node.op_type for node in onnx.load(str(path)).graph.node}
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x.numpy()})[0]
    with torch.no_grad():
        want = model(x).numpy()
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def _snapshot(directory: Path, weights: bytes) -> Path:
    directory.mkdir()
    for name in ("birefnet.py", "BiRefNet_config.py", "config.json"):
        (directory / name).write_text(name)
    (directory / "model.safetensors").write_bytes(weights)
    return directory


def test_onnx_path_follows_the_snapshot(tmp_path: Path) -> None:
    from open4dgs.birefnet_trt import onnx_path

    a = _snapshot(tmp_path / "a", b"\x00" * 3_000_000)
    b = _snapshot(tmp_path / "b", b"\x00" * 3_000_000)
    c = _snapshot(tmp_path / "c", b"\x00" * 2_999_999 + b"\x01")
    middle = _snapshot(tmp_path / "middle", b"\x00" * 1_500_000 + b"\x01" + b"\x00" * 1_499_999)
    assert onnx_path(a, tmp_path) == onnx_path(b, tmp_path)
    assert onnx_path(a, tmp_path) != onnx_path(c, tmp_path)
    assert onnx_path(a, tmp_path) != onnx_path(middle, tmp_path), "a weight change anywhere in the file is a new snapshot"
    assert onnx_path(a, tmp_path).parent == tmp_path


def test_a_cpu_device_runs_the_torch_model_and_builds_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from open4dgs import birefnet_trt

    snapshot = _snapshot(tmp_path / "s", b"\x00" * 10)
    sentinel = torch.nn.Identity()
    monkeypatch.setattr(birefnet_trt, "load_birefnet", lambda model_dir, device: sentinel)
    assert birefnet_trt.load_matte_model(snapshot, torch.device("cpu"), tmp_path / "cache") is sentinel
    assert not (tmp_path / "cache").exists()


def _cuda_host(monkeypatch: pytest.MonkeyPatch, sentinel: torch.nn.Module) -> None:
    """A host that looks like it has a CUDA device and TensorRT, with the torch model replaced by ``sentinel``."""
    import trtkit

    from open4dgs import birefnet_trt

    monkeypatch.setattr(trtkit, "tensorrt_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(birefnet_trt, "load_birefnet", lambda model_dir, device: sentinel)


def test_a_failed_engine_build_falls_back_to_torch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from open4dgs import birefnet_trt

    sentinel = torch.nn.Identity()
    _cuda_host(monkeypatch, sentinel)

    def failing_build(model_dir: Path, cache_dir: Path, model_size: int) -> Path:
        raise RuntimeError("tactic selection failed")

    monkeypatch.setattr(birefnet_trt, "build_engine", failing_build)
    assert birefnet_trt.load_matte_model(tmp_path, torch.device("cuda:0"), tmp_path / "cache") is sentinel
    assert "tactic selection failed" in capsys.readouterr().out


def test_an_engine_that_does_not_load_falls_back_to_torch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from open4dgs import birefnet_trt

    sentinel = torch.nn.Identity()
    _cuda_host(monkeypatch, sentinel)
    monkeypatch.setattr(birefnet_trt, "build_engine", lambda model_dir, cache_dir, model_size: tmp_path / "damaged.engine")

    def failing_load(engine: Path) -> None:
        raise RuntimeError(f"could not deserialize {engine.name}")

    monkeypatch.setattr(birefnet_trt, "BiRefNetTrt", failing_load)
    assert birefnet_trt.load_matte_model(tmp_path, torch.device("cuda:0"), tmp_path / "cache") is sentinel
    assert "damaged.engine" in capsys.readouterr().out


def test_the_torch_backend_never_builds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from open4dgs import birefnet_trt

    sentinel = torch.nn.Identity()
    _cuda_host(monkeypatch, sentinel)

    def unexpected_build(model_dir: Path, cache_dir: Path, model_size: int) -> Path:
        raise AssertionError("backend='torch' must not build an engine")

    monkeypatch.setattr(birefnet_trt, "build_engine", unexpected_build)
    assert birefnet_trt.load_matte_model(tmp_path, torch.device("cuda:0"), tmp_path / "cache", backend="torch") is sentinel


def test_a_batch_above_the_engine_batch_runs_in_chunks() -> None:
    from types import SimpleNamespace

    from open4dgs import birefnet_trt

    batches: list[int] = []

    class FakeRuntime:
        """The static engine's contract: at most ``MAX_BATCH`` crops a call."""

        spec = SimpleNamespace(max_batch_size=birefnet_trt.MAX_BATCH)

        def __call__(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            assert inputs["image"].shape[0] <= birefnet_trt.MAX_BATCH
            batches.append(int(inputs["image"].shape[0]))
            return {"logits": inputs["image"][:, :1].clone()}

    model = object.__new__(birefnet_trt.BiRefNetTrt)
    model.runtime = FakeRuntime()
    images = torch.arange(9, dtype=torch.float16).view(9, 1, 1, 1).expand(9, 3, 2, 2).contiguous()
    (logits,) = model(images)
    assert batches == [8, 1]
    assert torch.equal(logits[:, 0, 0, 0], torch.arange(9, dtype=torch.float16))


def test_tensorrt_bindings_that_do_not_import_fall_back_to_torch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The wrapper is discoverable but its compiled binding fails to load: torch mattes, and the reason is printed."""
    import sys

    from open4dgs import birefnet_trt

    sentinel = torch.nn.Identity()
    _cuda_host(monkeypatch, sentinel)
    monkeypatch.setitem(sys.modules, "tensorrt", None)  # `import tensorrt` raises ImportError
    birefnet_trt.register_plugins.cache_clear()
    try:
        assert birefnet_trt.load_matte_model(tmp_path, torch.device("cuda:0"), tmp_path / "cache") is sentinel
    finally:
        birefnet_trt.register_plugins.cache_clear()
    assert "TensorRT bindings do not import" in capsys.readouterr().out


def test_a_failed_setup_is_released_before_torch_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """What the failed TensorRT setup held (its buffers, via the traceback's frames) is gone when the torch model loads."""
    import weakref

    from open4dgs import birefnet_trt

    class EngineBuffers:
        """Stands for the device memory a half-built engine holds."""

    held: list[weakref.ref[EngineBuffers]] = []
    released_at_fallback: list[bool] = []

    def failing_build(model_dir: Path, cache_dir: Path, model_size: int) -> Path:
        buffers = EngineBuffers()
        held.append(weakref.ref(buffers))
        raise RuntimeError("out of memory while building")

    sentinel = torch.nn.Identity()

    def torch_model(model_dir: Path, device: torch.device) -> torch.nn.Module:
        released_at_fallback.append(held[0]() is None)
        return sentinel

    _cuda_host(monkeypatch, sentinel)
    monkeypatch.setattr(birefnet_trt, "load_birefnet", torch_model)
    monkeypatch.setattr(birefnet_trt, "build_engine", failing_build)
    assert birefnet_trt.load_matte_model(tmp_path, torch.device("cuda:0"), tmp_path / "cache") is sentinel
    assert released_at_fallback == [True]
