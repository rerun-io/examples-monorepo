"""Tests for trtkit's additions over the runners it consolidates.

The moved behavior (three-backend parity, CUDA-graph replay, padding) stays
covered by posekit's test suite through its re-exports; this covers what
trtkit adds: the ``allow_tf32`` build axis.
"""

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from trtkit import TrtBuildConfig, build_engine, cached_engine_path, export_onnx, sweep_stale_onnx_exports

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_export_onnx_publishes_deterministic_sidecar_and_removes_temp_dir(tmp_path: Path) -> None:
    """External-data sidecars keep the `<name>.data` name the protobuf references."""
    out_path: Path = tmp_path / "model_v1.onnx"

    def fake_export_fn(model: object, inputs: object, path: str, **kwargs: object) -> None:
        target: Path = Path(path)
        target.write_bytes(b"protobuf")
        target.with_name(f"{target.name}.data").write_bytes(b"weights")

    export_onnx(
        torch.nn.Identity(),
        (torch.zeros(1),),
        out_path,
        input_names=["x"],
        output_names=["y"],
        export_fn=fake_export_fn,
    )

    assert out_path.read_bytes() == b"protobuf"
    assert out_path.with_name("model_v1.onnx.data").read_bytes() == b"weights"
    assert {path.name for path in tmp_path.iterdir()} == {"model_v1.onnx", "model_v1.onnx.data"}


def test_export_onnx_removes_temp_dir_when_export_fails(tmp_path: Path) -> None:
    """A crashing export leaves neither a truncated file nor a temp directory."""

    def failing_export_fn(model: object, inputs: object, path: str, **kwargs: object) -> None:
        Path(path).write_bytes(b"truncated")
        raise RuntimeError("export died")

    with pytest.raises(RuntimeError, match="export died"):
        export_onnx(
            torch.nn.Identity(),
            (torch.zeros(1),),
            tmp_path / "model_v1.onnx",
            input_names=["x"],
            output_names=["y"],
            export_fn=failing_export_fn,
        )

    assert list(tmp_path.iterdir()) == []


def test_sweep_stale_onnx_exports_removes_abandoned_temp_dirs(tmp_path: Path) -> None:
    """Abandoned pid-suffixed temp directories are swept like stale files."""
    abandoned_dir: Path = tmp_path / "model_v1.onnx.part456"
    abandoned_dir.mkdir()
    (abandoned_dir / "model_v1.onnx").write_bytes(b"orphan")
    stale_timestamp: float = time.time() - 7200.0
    os.utime(abandoned_dir, (stale_timestamp, stale_timestamp))
    current: Path = tmp_path / "model_v2.onnx"
    current.write_bytes(b"current")

    removed: list[Path] = sweep_stale_onnx_exports(tmp_path, "model_", keep_paths={current})

    assert removed == [abandoned_dir]
    assert {path.name for path in tmp_path.iterdir()} == {current.name}


def test_sweep_stale_onnx_exports_keeps_current_recent_and_unrelated_files(tmp_path: Path) -> None:
    """Only obsolete exports and abandoned partial files are removed."""
    current: Path = tmp_path / "model_v3.onnx"
    current_sidecar: Path = tmp_path / "model_v3.onnx.part123.data"
    old_export: Path = tmp_path / "model_v2.onnx"
    old_partial: Path = tmp_path / "model_v1.onnx.part456"
    recent_partial: Path = tmp_path / "model_v4.onnx.part789"
    unrelated: Path = tmp_path / "other_v1.onnx"
    for path in (current, current_sidecar, old_export, old_partial, recent_partial, unrelated):
        path.write_bytes(path.name.encode())
    stale_timestamp: float = time.time() - 7200.0
    os.utime(old_partial, (stale_timestamp, stale_timestamp))

    removed: list[Path] = sweep_stale_onnx_exports(
        tmp_path,
        "model_",
        keep_paths={current, current_sidecar},
    )

    assert removed == [old_partial, old_export]
    assert {path.name for path in tmp_path.iterdir()} == {
        current.name,
        current_sidecar.name,
        recent_partial.name,
        unrelated.name,
    }


@pytest.mark.integration
@cuda_only
def test_allow_tf32_cache_key(tmp_path: Path) -> None:
    """Disabling TF32 is part of the engine identity; enabling it keeps legacy names."""
    onnx_path: Path = tmp_path / "dummy.onnx"
    onnx_path.write_bytes(b"cache-key probe")
    default_path: Path = cached_engine_path(onnx_path, TrtBuildConfig(), cache_dir=tmp_path)
    notf32_path: Path = cached_engine_path(onnx_path, TrtBuildConfig(allow_tf32=False), cache_dir=tmp_path)
    assert default_path != notf32_path
    assert "notf32" in notf32_path.name
    assert "notf32" not in default_path.name


def test_a_device_specific_plan_is_keyed_by_gpu_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Two GPU models of one compute capability get two plans; a portable plan does not depend on the model."""
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="11.2.1.2"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
    onnx_path: Path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"onnx")
    paths: dict[str, Path] = {}
    portable: dict[str, Path] = {}
    for device in ("NVIDIA GeForce RTX 5090", "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"):
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=device: device)
        paths[device] = cached_engine_path(onnx_path, TrtBuildConfig(), cache_dir=tmp_path)
        portable[device] = cached_engine_path(onnx_path, TrtBuildConfig(hardware_compatibility="same_compute_capability"), cache_dir=tmp_path)
    assert "_rtx5090_" in paths["NVIDIA GeForce RTX 5090"].name
    assert len(set(paths.values())) == 2
    assert len(set(portable.values())) == 1


def test_same_compute_capability_build_is_cache_keyed_and_recorded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A portable plan applies TensorRT's same-CC mode and records that build axis."""

    class FakeBuilderConfig:
        def __init__(self) -> None:
            self.builder_optimization_level: int = -1
            self.hardware_compatibility_level: object | None = None

        def set_memory_pool_limit(self, pool: object, limit: int) -> None:
            self.memory_pool_limit: tuple[object, int] = (pool, limit)

        def clear_flag(self, flag: object) -> None:
            self.cleared_flag: object = flag

        def add_optimization_profile(self, profile: object) -> None:
            self.optimization_profile: object = profile

    class FakeBuilder:
        def __init__(self, config: FakeBuilderConfig) -> None:
            self.config: FakeBuilderConfig = config

        def create_network(self, flags: int) -> SimpleNamespace:
            self.network_flags: int = flags
            return SimpleNamespace(num_inputs=0, num_layers=0)

        def create_builder_config(self) -> FakeBuilderConfig:
            return self.config

        def create_optimization_profile(self) -> SimpleNamespace:
            return SimpleNamespace()

        def build_serialized_network(self, network: object, config: FakeBuilderConfig) -> bytes:
            self.built_network: object = network
            self.build_config: FakeBuilderConfig = config
            return b"engine"

    class FakeParser:
        num_errors: int = 0

        def parse_from_file(self, path: str) -> bool:
            self.parsed_path: str = path
            return True

    class FakeLogger:
        WARNING: int = 1

        def __init__(self, severity: int) -> None:
            self.severity: int = severity

    fake_builder_config: FakeBuilderConfig = FakeBuilderConfig()
    fake_builder: FakeBuilder = FakeBuilder(fake_builder_config)
    fake_trt: SimpleNamespace = SimpleNamespace(
        __version__="11.2.1.2",
        Builder=lambda logger: fake_builder,
        BuilderFlag=SimpleNamespace(TF32=1),
        HardwareCompatibilityLevel=SimpleNamespace(SAME_COMPUTE_CAPABILITY="same-compute-capability"),
        Logger=FakeLogger,
        MemoryPoolType=SimpleNamespace(WORKSPACE=1),
        NetworkDefinitionCreationFlag=SimpleNamespace(STRONGLY_TYPED=0),
        OnnxParser=lambda network, logger: FakeParser(),
    )
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test-gpu")
    onnx_path: Path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"onnx")
    config: TrtBuildConfig = TrtBuildConfig(hardware_compatibility="same_compute_capability")

    engine_path: Path = cached_engine_path(onnx_path, config, cache_dir=tmp_path)
    build_engine(onnx_path, engine_path, config)

    manifest: dict[str, object] = json.loads(engine_path.with_suffix(".engine.json").read_text())
    assert "samecc" in engine_path.name
    assert fake_builder_config.hardware_compatibility_level == "same-compute-capability"
    assert manifest["portable_engine"] is True
    assert manifest["rebuild_from_onnx_on_target_machine"] is False
    assert manifest["hardware_compatibility"] == "same_compute_capability"


def test_fp32_transposed_conv_islands_share_weights_without_mutating() -> None:
    """bf16 exports isolate transposed convs in fp32 without touching the caller's model."""
    from trtkit.onnx_export import _Fp32Island, _with_fp32_transposed_convs

    model = torch.nn.Sequential(
        torch.nn.Conv2d(2, 4, 3, padding=1),
        torch.nn.ConvTranspose2d(4, 2, 2, stride=2),
    ).eval()
    wrapped: torch.nn.Sequential = cast(torch.nn.Sequential, _with_fp32_transposed_convs(model))

    assert isinstance(wrapped[1], _Fp32Island)
    assert wrapped[1].inner is model[1], "island must share the original conv (weights by reference)"
    assert not any(isinstance(m, _Fp32Island) for m in model.modules()), "caller's tree must stay unmodified"
    rewrapped: torch.nn.Sequential = cast(torch.nn.Sequential, _with_fp32_transposed_convs(wrapped))
    assert rewrapped[1] is wrapped[1], "re-wrapping must be idempotent"

    x = torch.randn(1, 2, 8, 8)
    with torch.inference_mode():
        torch.testing.assert_close(wrapped(x), model(x))


def test_dynamic_dims_share_symbols_and_derive_multiples(tmp_path: Path) -> None:
    """One symbol per name across inputs, derived multiples, AUTO hints, and the autocast nesting."""
    from trtkit import DynamicDim

    captured: dict[str, object] = {}

    def fake_export_fn(model: object, inputs: object, path: str, **kwargs: object) -> None:
        captured.update(kwargs)
        Path(path).write_bytes(b"protobuf")

    export_onnx(
        torch.nn.Identity(),
        (torch.zeros(2, 3, 28, 42), torch.zeros(1, 3, 2, 3), torch.zeros(1, 9)),
        tmp_path / "dyn.onnx",
        input_names=["images", "grid", "tokens"],
        output_names=["y"],
        compute_dtype=torch.float16,
        dynamic_dims={
            "images": {0: DynamicDim("batch", 1, 4), 2: DynamicDim("rows", 2, 8, multiple=14), 3: DynamicDim("cols", 3, 9, multiple=14)},
            "grid": {2: DynamicDim("rows", 2, 8), 3: DynamicDim("cols", 3, 9)},
            "tokens": {1: DynamicDim("tokens", 7, 73, auto=True)},
        },
        export_fn=fake_export_fn,
    )

    shapes = cast(tuple[tuple[dict[int, object], ...]], captured["dynamic_shapes"])
    assert len(shapes) == 1, "autocast wrapper takes *inputs, so torch.export sees one varargs parameter"
    images_dims, grid_dims, token_dims = shapes[0]
    assert str(images_dims[2]) == "14*rows" and str(images_dims[3]) == "14*cols"
    from torch.export.dynamic_shapes import _DerivedDim

    assert isinstance(images_dims[2], _DerivedDim) and isinstance(images_dims[3], _DerivedDim)
    assert images_dims[2].root is grid_dims[2] and images_dims[3].root is grid_dims[3], "derived dims must share the grid's symbols"
    assert isinstance(images_dims[0], torch.export.Dim)
    assert images_dims[0].min == 1 and images_dims[0].max == 4
    assert "AUTO" in str(token_dims[1]) and "min=7" in str(token_dims[1]) and "max=73" in str(token_dims[1])


def test_dynamic_dims_with_a_range_of_one_stay_static() -> None:
    """``min == max`` (a batch pinned to 1 inside a dynamic spec) becomes a static dim instead of an invalid ``torch.export.Dim``."""
    from trtkit import DynamicDim
    from trtkit.onnx_export import _torch_dynamic_shapes

    (images_dims, grid_dims) = _torch_dynamic_shapes(
        ["images", "grid"],
        {"images": {0: DynamicDim("batch", 1, 1), 1: DynamicDim("views", 2, 6)}, "grid": {0: DynamicDim("batch", 1, 1, multiple=14)}},
    )
    assert 0 not in images_dims and 0 not in grid_dims, "a range of one is static"
    assert isinstance(images_dims[1], torch.export.Dim)
    assert images_dims[1].min == 2 and images_dims[1].max == 6


def test_dynamic_dims_reject_conflicts() -> None:
    """The spec is complete and consistent: no batch shorthand beside it, no unknown inputs, no conflicting bounds."""
    from trtkit import DynamicDim
    from trtkit.onnx_export import _torch_dynamic_shapes

    with pytest.raises(ValueError, match="complete shape spec"):
        export_onnx(
            torch.nn.Identity(),
            (torch.zeros(2, 3),),
            Path("/nonexistent/dyn.onnx"),
            input_names=["x"],
            output_names=["y"],
            dynamic_batch_max=4,
            dynamic_dims={"x": {0: DynamicDim("batch", 1, 4)}},
            export_fn=lambda *_args, **_kwargs: None,
        )
    with pytest.raises(ValueError, match="not exported"):
        _torch_dynamic_shapes(["x"], {"y": {0: DynamicDim("batch", 1, 4)}})
    with pytest.raises(ValueError, match="bounds"):
        _torch_dynamic_shapes(["x", "z"], {"x": {0: DynamicDim("n", 1, 4)}, "z": {0: DynamicDim("n", 2, 4)}})
    with pytest.raises(ValueError, match="multiple"):
        _torch_dynamic_shapes(["x"], {"x": {0: DynamicDim("n", 1, 4, multiple=2, auto=True)}})


def test_shape_profiles_pin_dynamic_inputs_and_key_the_engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Profiles set min/opt/max per dynamic input, skip static ones, reject gaps, and change the cache name."""
    from trtkit import InputShapeProfile
    from trtkit.trt_builder import _set_shape_profiles

    class FakeProfile:
        def __init__(self) -> None:
            self.shapes: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = {}

        def set_shape(self, name: str, low: tuple[int, ...], opt: tuple[int, ...], high: tuple[int, ...]) -> None:
            self.shapes[name] = (low, opt, high)

    network = SimpleNamespace(
        num_inputs=2,
        get_input=lambda index: [SimpleNamespace(name="images", shape=(-1, 3, -1, -1)), SimpleNamespace(name="bias", shape=(1, 6, 9, 9))][index],
    )
    profile = FakeProfile()
    entry = InputShapeProfile(name="images", min_shape=(1, 3, 28, 28), opt_shape=(1, 3, 56, 56), max_shape=(4, 3, 112, 112))
    _set_shape_profiles(network, profile, (entry,))
    assert profile.shapes == {"images": (entry.min_shape, entry.opt_shape, entry.max_shape)}
    with pytest.raises(RuntimeError, match="no shape profile"):
        _set_shape_profiles(network, FakeProfile(), ())
    with pytest.raises(RuntimeError, match="missing from the ONNX graph"):
        _set_shape_profiles(network, FakeProfile(), (entry, InputShapeProfile(name="ghost", min_shape=(1,), opt_shape=(1,), max_shape=(1,))))
    with pytest.raises(RuntimeError, match="rank"):
        _set_shape_profiles(network, FakeProfile(), (InputShapeProfile(name="images", min_shape=(1, 3), opt_shape=(1, 3), max_shape=(4, 3)),))

    fake_trt = SimpleNamespace(__version__="11.2.1.2")
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test-gpu")
    onnx_path: Path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"onnx")
    plain: Path = cached_engine_path(onnx_path, TrtBuildConfig(), cache_dir=tmp_path)
    profiled: Path = cached_engine_path(onnx_path, TrtBuildConfig(shape_profiles=(entry,)), cache_dir=tmp_path)
    other: Path = cached_engine_path(
        onnx_path,
        TrtBuildConfig(
            shape_profiles=(InputShapeProfile(name="images", min_shape=(1, 3, 28, 28), opt_shape=(1, 3, 56, 56), max_shape=(2, 3, 112, 112)),)
        ),
        cache_dir=tmp_path,
    )
    assert plain != profiled != other
    assert "_s" not in plain.name.split("_trt")[0].split("_w")[1]


class _ToyDynamic(torch.nn.Module):
    """Conv over a dynamic image plus a batch-1 bias input that broadcasts over the batch."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)

    def forward(self, images: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        return self.conv(images) + bias[:, :, None, None]


@pytest.mark.integration
@cuda_only
def test_dynamic_runtime_runs_two_shapes_from_one_engine(tmp_path: Path) -> None:
    """A shape-profiled engine serves several batch and spatial sizes with batch-1 side inputs."""
    from trtkit import DynamicDim, InputShapeProfile, TensorRtDynamicRuntime, ensure_engine

    model = _ToyDynamic().eval().cuda()
    onnx_path: Path = tmp_path / "toy.onnx"
    export_onnx(
        model,
        (torch.zeros(2, 3, 28, 42, device="cuda"), torch.zeros(1, 4, device="cuda")),
        onnx_path,
        input_names=["images", "bias"],
        output_names=["y"],
        compute_dtype=torch.float16,
        dynamic_dims={"images": {0: DynamicDim("batch", 1, 4), 2: DynamicDim("rows", 2, 6, multiple=14), 3: DynamicDim("cols", 2, 6, multiple=14)}},
    )
    config = TrtBuildConfig(
        max_batch_size=4,
        opt_batch_size=1,
        workspace_gib=1.0,
        shape_profiles=(
            InputShapeProfile(name="images", min_shape=(1, 3, 28, 28), opt_shape=(1, 3, 56, 56), max_shape=(4, 3, 84, 84)),
            InputShapeProfile(name="bias", min_shape=(1, 4), opt_shape=(1, 4), max_shape=(1, 4)),
        ),
    )
    runtime = TensorRtDynamicRuntime(ensure_engine(onnx_path, config, cache_dir=tmp_path), use_cuda_graph=True)
    assert runtime.max_input_shapes == {"images": (4, 3, 84, 84), "bias": (1, 4)}
    bias = torch.randn(1, 4, device="cuda")
    for shape in ((1, 3, 28, 42), (3, 3, 70, 56), (4, 3, 84, 84)):
        images = torch.randn(*shape, device="cuda")
        with torch.inference_mode():
            expected = model(images, bias)
        outputs = runtime({"images": images, "bias": bias})
        assert outputs["y"].shape == expected.shape
        torch.testing.assert_close(outputs["y"].float(), expected, rtol=2e-2, atol=2e-2)
    with pytest.raises(ValueError, match="outside the engine profile"):
        runtime({"images": torch.randn(5, 3, 28, 28, device="cuda"), "bias": bias})


@pytest.mark.integration
@cuda_only
def test_direct_binding_reads_device_inputs_in_place_and_grows_outputs_to_each_call(tmp_path: Path) -> None:
    """`direct_binding`: no input copies, outputs sized per call and grown, views valid until the next call."""
    from trtkit import DynamicDim, InputShapeProfile, TensorRtDynamicRuntime, ensure_engine

    model = _ToyDynamic().eval().cuda()
    onnx_path: Path = tmp_path / "toy.onnx"
    export_onnx(
        model,
        (torch.zeros(2, 3, 28, 42, device="cuda"), torch.zeros(1, 4, device="cuda")),
        onnx_path,
        input_names=["images", "bias"],
        output_names=["y"],
        compute_dtype=torch.float16,
        dynamic_dims={"images": {0: DynamicDim("batch", 1, 4), 2: DynamicDim("rows", 2, 6, multiple=14), 3: DynamicDim("cols", 2, 6, multiple=14)}},
    )
    config = TrtBuildConfig(
        max_batch_size=4,
        opt_batch_size=1,
        workspace_gib=1.0,
        shape_profiles=(
            InputShapeProfile(name="images", min_shape=(1, 3, 28, 28), opt_shape=(1, 3, 56, 56), max_shape=(4, 3, 84, 84)),
            InputShapeProfile(name="bias", min_shape=(1, 4), opt_shape=(1, 4), max_shape=(1, 4)),
        ),
    )
    runtime = TensorRtDynamicRuntime(ensure_engine(onnx_path, config, cache_dir=tmp_path), direct_binding=True)
    assert runtime._input_buffers == {} and runtime._output_buffers == {}, "nothing is allocated at the profile's max shapes"
    bias = torch.randn(1, 4, device="cuda")
    capacities: list[int] = []
    for shape in ((1, 3, 28, 42), (3, 3, 70, 56), (2, 3, 28, 28)):
        images = torch.randn(*shape, device="cuda", dtype=runtime._input_dtypes["images"])
        with torch.inference_mode():
            expected = model(images.float(), bias)
        outputs = runtime({"images": images, "bias": bias.to(runtime._input_dtypes["bias"])})
        assert outputs["y"].shape == expected.shape
        torch.testing.assert_close(outputs["y"].float(), expected, rtol=2e-2, atol=2e-2)
        capacities.append(runtime._output_buffers["y"].numel())
    assert capacities == sorted(capacities) and capacities[1] == capacities[2], "outputs grow to the high-water mark and never shrink"
    with pytest.raises(ValueError, match="contiguous CUDA"):
        runtime({"images": torch.randn(1, 3, 28, 28, device="cuda", dtype=torch.float64), "bias": bias.to(runtime._input_dtypes["bias"])})


@pytest.mark.integration
@cuda_only
def test_close_frees_the_engine_at_once_and_a_closed_runtime_refuses_calls(tmp_path: Path) -> None:
    """`with TensorRtDynamicRuntime(...)` releases its buffers, context and engine at the block's end, not at the next GC."""
    from trtkit import DynamicDim, InputShapeProfile, TensorRtDynamicRuntime, ensure_engine

    onnx_path: Path = tmp_path / "toy.onnx"
    export_onnx(
        _ToyDynamic().eval().cuda(),
        (torch.zeros(2, 3, 28, 42, device="cuda"), torch.zeros(1, 4, device="cuda")),
        onnx_path,
        input_names=["images", "bias"],
        output_names=["y"],
        compute_dtype=torch.float16,
        dynamic_dims={"images": {0: DynamicDim("batch", 1, 4), 2: DynamicDim("rows", 2, 6, multiple=14), 3: DynamicDim("cols", 2, 6, multiple=14)}},
    )
    config = TrtBuildConfig(
        max_batch_size=4,
        opt_batch_size=1,
        workspace_gib=1.0,
        shape_profiles=(
            InputShapeProfile(name="images", min_shape=(1, 3, 28, 28), opt_shape=(1, 3, 56, 56), max_shape=(4, 3, 84, 84)),
            InputShapeProfile(name="bias", min_shape=(1, 4), opt_shape=(1, 4), max_shape=(1, 4)),
        ),
    )
    engine_path: Path = ensure_engine(onnx_path, config, cache_dir=tmp_path)
    images = torch.randn(4, 3, 84, 84, device="cuda")
    bias = torch.randn(1, 4, device="cuda")
    with TensorRtDynamicRuntime(engine_path, direct_binding=True) as runtime:
        output = runtime({"images": images, "bias": bias})["y"]
        output_bytes: int = output.numel() * output.element_size()
        torch.cuda.synchronize()
        del output
        held: int = torch.cuda.memory_allocated()
    assert held - torch.cuda.memory_allocated() >= output_bytes, "the output buffers go with the block, while the runtime is still referenced"
    with pytest.raises(RuntimeError, match="closed"):
        runtime({"images": images, "bias": bias})
    runtime.close()  # idempotent


@pytest.mark.parametrize("direct_binding", [False, True])
def test_an_unresolved_output_shape_is_refused_before_anything_is_bound_or_launched(direct_binding: bool) -> None:
    """A context that resolves an output to `(-1, 2)`: refused by name and shape; nothing bound, allocated or run."""
    from trtkit import TensorRtDynamicRuntime

    class FakeContext:
        def __init__(self) -> None:
            self.bound: list[tuple[str, int]] = []

        def set_input_shape(self, name: str, shape: tuple[int, ...]) -> bool:
            return True

        def get_tensor_shape(self, name: str) -> tuple[int, ...]:
            return (-1, 2)

        def set_tensor_address(self, name: str, address: int) -> None:
            self.bound.append((name, address))

    def launch() -> None:
        raise AssertionError("an unresolved output reached execution")

    runtime = cast(TensorRtDynamicRuntime, object.__new__(TensorRtDynamicRuntime))
    context = FakeContext()
    fields = SimpleNamespace(
        direct_binding=direct_binding,
        device_index=0,
        min_input_shapes={"x": (1, 2)},
        max_input_shapes={"x": (4, 2)},
        _input_dtypes={"x": torch.float32},
        _output_dtypes={"y": torch.float32},
        _active_shapes={},
        _context=context,
        _input_buffers={} if direct_binding else {"x": torch.zeros(8)},
        _output_buffers={} if direct_binding else {"y": torch.zeros(8)},
        _device=torch.device("cpu"),
        _use_cuda_graph=False,
        _graphs={},
        _execute=launch,
    )
    for name, value in vars(fields).items():
        object.__setattr__(runtime, name, value)
    with pytest.raises(ValueError, match=r"'y': \(-1, 2\)"):
        runtime({"x": torch.zeros(3, 2)})
    assert context.bound == []
    assert runtime._output_buffers == ({} if direct_binding else {"y": runtime._output_buffers["y"]})


@pytest.mark.integration
@cuda_only
def test_runtime_activation_resize_sizes_activation_memory_to_each_call(tmp_path: Path) -> None:
    """A `runtime_activation_resize` engine run with `per_shape_activation_memory` binds memory for the call's shapes,
    below the profile max for a small call, grown for a larger one; the flag is part of the engine identity."""
    from trtkit import DynamicDim, InputShapeProfile, TensorRtDynamicRuntime, ensure_engine

    model = _ToyDynamic().eval().cuda()
    onnx_path: Path = tmp_path / "toy.onnx"
    export_onnx(
        model,
        (torch.zeros(2, 3, 28, 42, device="cuda"), torch.zeros(1, 4, device="cuda")),
        onnx_path,
        input_names=["images", "bias"],
        output_names=["y"],
        compute_dtype=torch.float16,
        dynamic_dims={"images": {0: DynamicDim("batch", 1, 8), 2: DynamicDim("rows", 2, 40, multiple=14), 3: DynamicDim("cols", 2, 40, multiple=14)}},
    )
    profiles = (
        InputShapeProfile(name="images", min_shape=(1, 3, 28, 28), opt_shape=(1, 3, 56, 56), max_shape=(8, 3, 560, 560)),
        InputShapeProfile(name="bias", min_shape=(1, 4), opt_shape=(1, 4), max_shape=(1, 4)),
    )
    config = TrtBuildConfig(max_batch_size=8, opt_batch_size=1, workspace_gib=1.0, runtime_activation_resize=True, shape_profiles=profiles)
    plain_path: Path = cached_engine_path(onnx_path, TrtBuildConfig(max_batch_size=8, opt_batch_size=1, workspace_gib=1.0, shape_profiles=profiles), cache_dir=tmp_path)
    engine_path: Path = ensure_engine(onnx_path, config, cache_dir=tmp_path)
    assert "_rar" in engine_path.name and "_rar" not in plain_path.name
    bias = torch.randn(1, 4, device="cuda")
    for direct_binding in (True, False):
        runtime = TensorRtDynamicRuntime(engine_path, direct_binding=direct_binding, per_shape_activation_memory=True)
        sizes: list[int] = []
        for shape in ((1, 3, 28, 28), (8, 3, 560, 560), (1, 3, 28, 28)):
            images = torch.randn(*shape, device="cuda", dtype=runtime._input_dtypes["images"])
            with torch.inference_mode():
                expected = model(images.float(), bias)
            outputs = runtime({"images": images, "bias": bias.to(runtime._input_dtypes["bias"])})
            torch.testing.assert_close(outputs["y"].float(), expected, rtol=2e-2, atol=2e-2)
            assert runtime._activation_memory is not None
            sizes.append(runtime._activation_memory.numel())
        assert sizes[0] < sizes[1] == sizes[2] <= runtime.device_memory_bytes, f"activation bytes per call {sizes}, max {runtime.device_memory_bytes}"
        runtime.close()


def test_per_shape_activation_memory_refuses_cuda_graphs(tmp_path: Path) -> None:
    """Regrown activation memory moves between calls; a graph replays fixed addresses."""
    from trtkit import TensorRtDynamicRuntime

    with pytest.raises(ValueError, match="CUDA graph"):
        TensorRtDynamicRuntime(tmp_path / "unused.engine", use_cuda_graph=True, per_shape_activation_memory=True)


def test_direct_binding_refuses_cuda_graphs(tmp_path: Path) -> None:
    """A graph replays fixed addresses; direct binding binds new ones per call."""
    from trtkit import TensorRtDynamicRuntime

    with pytest.raises(ValueError, match="CUDA graph"):
        TensorRtDynamicRuntime(tmp_path / "unused.engine", use_cuda_graph=True, direct_binding=True)


def _trunk_and_tail_model():
    """Conv -> SiLU -> Resize -> Conv trunk, then a ScaleNorm tail (x / ||x||) that reads a weight the trunk also reads."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    weights = {
        "w1": rng.normal(0, 0.3, (4, 2, 3, 3)),
        "w2": rng.normal(0, 0.3, (4, 4, 1, 1)),
        "shared": np.full((4,), 0.5),  # conv bias in the trunk and a scale in the tail
        "scales": np.array([1.0, 1.0, 2.0, 2.0]),
        "axes": np.array([1], dtype=np.int64),
    }
    nodes = [
        helper.make_node("Conv", ["x", "w1", "shared"], ["c1"], pads=[1, 1, 1, 1]),
        helper.make_node("Sigmoid", ["c1"], ["s1"]),
        helper.make_node("Mul", ["c1", "s1"], ["a1"]),
        helper.make_node("Resize", ["a1", "", "scales"], ["r1"], mode="nearest"),
        helper.make_node("Conv", ["r1", "w2"], ["c2"]),
        helper.make_node("Mul", ["c2", "c2"], ["sq"]),
        helper.make_node("ReduceSum", ["sq", "axes"], ["ss"], keepdims=1),
        helper.make_node("Sqrt", ["ss"], ["norm"]),
        helper.make_node("Div", ["c2", "norm"], ["unit"]),
        helper.make_node("Unsqueeze", ["shared", "axes"], ["shared_col"]),
        helper.make_node("Unsqueeze", ["shared_col", "axes"], ["shared_hw"]),
        helper.make_node("Mul", ["unit", "shared_hw"], ["y"]),
    ]
    initializers = [numpy_helper.from_array(v if v.dtype == np.int64 else v.astype(np.float32), name=k) for k, v in weights.items()]
    graph = helper.make_graph(
        nodes,
        "trunk_and_tail",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 5, 5])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 10, 10])],
        initializers,
    )
    return onnx.helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])


def test_fp16_conv_trunk_halves_the_trunk_and_keeps_the_tail_and_io_fp32() -> None:
    """Nodes at or before a Conv run in fp16; the norm tail, graph I/O and Resize scales stay fp32; numerics hold."""
    import numpy as np
    import onnx
    from onnx import TensorProto
    from onnx.reference import ReferenceEvaluator

    from trtkit.onnx_precision import fp16_conv_trunk

    source = _trunk_and_tail_model()
    converted = fp16_conv_trunk(source)

    types = {v.name: v.type.tensor_type.elem_type for v in [*converted.graph.value_info, *converted.graph.input, *converted.graph.output]}
    types.update({t.name: t.data_type for t in converted.graph.initializer})
    producers = {out: node for node in converted.graph.node for out in node.output}
    conv_inputs = [name for node in converted.graph.node if node.op_type == "Conv" for name in node.input]
    assert all(types[name] == TensorProto.FLOAT16 for name in conv_inputs), "trunk convs read fp16 activations and weights"
    assert types["a1"] == TensorProto.FLOAT16 and types["r1"] == TensorProto.FLOAT16, "SiLU and Resize between convs run in fp16"
    assert types["scales"] == TensorProto.FLOAT, "Resize scales stay float32"
    assert types["ss"] == TensorProto.FLOAT and types["norm"] == TensorProto.FLOAT, "the norm tail stays fp32"
    assert types["x"] == TensorProto.FLOAT and types["y"] == TensorProto.FLOAT, "graph I/O stays fp32"
    assert types["shared"] == TensorProto.FLOAT, "a weight the tail reads keeps its fp32 copy"
    assert producers[next(n for n in conv_inputs if n.startswith("x"))].op_type == "Cast"
    assert source.graph.node[0].input[0] == "x", "the caller's model is not mutated"
    onnx.checker.check_model(converted)

    x = np.random.default_rng(1).normal(0, 1, (1, 2, 5, 5)).astype(np.float32)
    expected_outputs = ReferenceEvaluator(source).run(None, {"x": x})
    actual_outputs = ReferenceEvaluator(converted).run(None, {"x": x})
    assert isinstance(expected_outputs, list) and isinstance(actual_outputs, list)
    (expected,), (actual,) = expected_outputs, actual_outputs
    assert isinstance(expected, np.ndarray) and isinstance(actual, np.ndarray)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, atol=2e-3)


def test_fp16_conv_trunk_rejects_outputs_inside_the_trunk() -> None:
    """A graph that ends in a Conv has no fp32 tail to hand outputs back; say so instead of guessing."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    from trtkit.onnx_precision import fp16_conv_trunk

    weight = numpy_helper.from_array(__import__("numpy").ones((1, 1, 1, 1), dtype="float32"), name="w")
    graph = helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["y"])],
        "conv_only",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 2, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 2, 2])],
        [weight],
    )
    with pytest.raises(ValueError, match="fp16 trunk"):
        fp16_conv_trunk(onnx.helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]))


def test_onnx_content_hash_reads_each_file_version_once(tmp_path: Path) -> None:
    """Workers reload models every session; the multi-GB ONNX is hashed once per (path, size, mtime), not per load."""
    from trtkit import trt_builder

    model = tmp_path / "model.onnx"
    model.write_bytes(b"proto")
    model.with_suffix(".onnx.data").write_bytes(b"weights")
    first = trt_builder.onnx_content_hash(model, cache_dir=tmp_path / "cache")
    reads = trt_builder._hash_files.cache_info().misses
    assert trt_builder.onnx_content_hash(model, cache_dir=tmp_path / "cache") == first
    assert trt_builder._hash_files.cache_info().misses == reads, "an unchanged file is not read again"
    model.with_suffix(".onnx.data").write_bytes(b"other weights")
    assert trt_builder.onnx_content_hash(model, cache_dir=tmp_path / "cache") != first, "a rewritten weight file is hashed again"


def test_onnx_content_hash_survives_a_new_process(tmp_path: Path) -> None:
    """A fresh process does not reread an unchanged multi-GB ONNX just to find its cached engine."""
    from trtkit import trt_builder

    cache = tmp_path / "cache"
    model = tmp_path / "model.onnx"
    model.write_bytes(b"proto")
    weights = model.with_suffix(".onnx.data")
    weights.write_bytes(b"weights")
    first = trt_builder.onnx_content_hash(model, cache_dir=cache)
    trt_builder._hash_files.cache_clear()  # what a new process starts with
    weights.chmod(0)  # unreadable, same size and mtime
    try:
        assert trt_builder.onnx_content_hash(model, cache_dir=cache) == first
    finally:
        weights.chmod(0o644)
    weights.write_bytes(b"other weights")
    assert trt_builder.onnx_content_hash(model, cache_dir=cache) != first, "a rewritten weight file is hashed again"


def test_files_content_hash_covers_every_byte(tmp_path: Path) -> None:
    """A snapshot whose weights change only in the middle (same size) gets a new digest."""
    from trtkit import trt_builder

    config = tmp_path / "config.json"
    config.write_text("{}")
    weights = tmp_path / "model.safetensors"
    payload = bytearray(3 << 20)
    weights.write_bytes(bytes(payload))
    first = trt_builder.files_content_hash([config, weights], cache_dir=tmp_path / "cache")
    payload[len(payload) // 2] = 1
    weights.write_bytes(bytes(payload))
    os.utime(weights, ns=(1, 1))  # a copy that keeps nothing of the old version but the size
    assert trt_builder.files_content_hash([config, weights], cache_dir=tmp_path / "cache") != first


def test_cached_engine_is_none_without_an_onnx_file(tmp_path: Path) -> None:
    from trtkit import TrtBuildConfig, trt_builder

    assert trt_builder.cached_engine(tmp_path / "missing.onnx", TrtBuildConfig(), cache_dir=tmp_path) is None


def test_a_broken_hash_record_means_hashing_again(tmp_path: Path) -> None:
    """The digest record is a cache: a truncated record or an unwritable cache directory never fails a model load."""
    from trtkit import trt_builder

    cache = tmp_path / "cache"
    model = tmp_path / "model.onnx"
    model.write_bytes(b"proto")
    first = trt_builder.onnx_content_hash(model, cache_dir=cache)
    trt_builder._hash_files.cache_clear()
    for record in (cache / "onnx-sha256").iterdir():
        record.write_text("{trunc")
    assert trt_builder.onnx_content_hash(model, cache_dir=cache) == first
    trt_builder._hash_files.cache_clear()
    blocked = tmp_path / "file-not-dir"
    blocked.write_text("")
    assert trt_builder.onnx_content_hash(model, cache_dir=blocked) == first


def test_the_torchscript_exporter_marks_the_batch_of_every_input_and_output_dynamic(tmp_path: Path) -> None:
    """Graphs the dynamo exporter cannot take (a recurrent cell exported with dynamic_axes) keep trtkit's atomic publish."""
    captured: dict[str, object] = {}

    def fake_export_fn(model: object, inputs: object, path: str, **kwargs: object) -> None:
        captured.update(kwargs)
        Path(path).write_bytes(b"protobuf")

    export_onnx(
        torch.nn.Identity(),
        (torch.zeros(2, 4), torch.zeros(2, 5)),
        tmp_path / "gru.onnx",
        input_names=["hidden", "context"],
        output_names=["updated"],
        dynamic_batch_max=128,
        exporter="torchscript",
        export_fn=fake_export_fn,
    )
    assert captured["dynamo"] is False and captured["opset_version"] == 17 and captured["external_data"] is False
    assert captured["dynamic_axes"] == {"hidden": {0: "batch"}, "context": {0: "batch"}, "updated": {0: "batch"}}
    assert "dynamic_shapes" not in captured
    assert (tmp_path / "gru.onnx").read_bytes() == b"protobuf" and [path.name for path in tmp_path.iterdir()] == ["gru.onnx"]


def test_the_dynamo_exporter_takes_an_opset_and_custom_lowerings(tmp_path: Path) -> None:
    """Graphs with an op the exporter does not lower (BiRefNet's deformable convolution) keep trtkit's atomic publish."""
    captured: dict[str, object] = {}

    def fake_export_fn(model: object, inputs: object, path: str, **kwargs: object) -> None:
        captured.update(kwargs)
        Path(path).write_bytes(b"protobuf")
        Path(f"{path}.data").write_bytes(b"weights")

    def lowering() -> None: ...

    export_onnx(
        torch.nn.Identity(),
        (torch.zeros(8, 3),),
        tmp_path / "net.onnx",
        input_names=["image"],
        output_names=["logits"],
        export_fn=fake_export_fn,
        opset_version=20,
        custom_translation_table={"op": lowering},
    )
    assert captured["dynamo"] is True and captured["opset_version"] == 20 and captured["custom_translation_table"] == {"op": lowering}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["net.onnx", "net.onnx.data"]
