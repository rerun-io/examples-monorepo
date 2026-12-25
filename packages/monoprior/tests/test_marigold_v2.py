"""Marigold V2 core on a tiny random network (CPU): it must give the pixels of the authors' inference code."""

import copy
import gc
import importlib.util
import subprocess
import sys
import weakref
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
import pytest
import torch
from jaxtyping import Float32, UInt8
from marigold_v2_assets import UPSTREAM_NAMES, load_upstream
from numpy import ndarray
from PIL import Image
from safetensors.torch import load_file, save_file
from torch import Tensor
from trtkit.calibration_rrd import read_calibration_rrd
from trtkit.onnx_qdq import quantize_qdq

from monopriors.apis import build_marigold_v2_engine
from monopriors.models import marigold_v2 as marigold_v2_module
from monopriors.models import marigold_v2_engine
from monopriors.models.marigold_v2 import MARIGOLD_V2_OUTPUTS, SEED, MarigoldV2, MarigoldV2Output, MarigoldV2Precision, shared_marigold_v2
from monopriors.models.marigold_v2_engine import (
    MAIN_INPUTS,
    OUTPUTS,
    ActivationRanges,
    BlocksForExport,
    block_adapters,
    export_blocks,
    load_ranges,
    precision_plan,
)

if TYPE_CHECKING:
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
    from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel


@pytest.fixture(scope="module")
def upstream() -> ModuleType:
    return load_upstream()


def tiny_networks(upstream: ModuleType) -> tuple["AutoencoderKLQwenImage", "QwenImageTransformer2DModel"]:
    """The released architectures at toy size, with random weights and the real LoRA layers."""
    from diffusers import AutoencoderKLQwenImage, QwenImageTransformer2DModel
    from peft import LoraConfig

    torch.manual_seed(0)
    vae: AutoencoderKLQwenImage = AutoencoderKLQwenImage(base_dim=8, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1).to(torch.bfloat16)
    transformer: QwenImageTransformer2DModel = QwenImageTransformer2DModel(
        in_channels=64, out_channels=16, num_layers=1, attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32, axes_dims_rope=(4, 6, 6)
    )
    transformer.add_adapter(LoraConfig(r=2, lora_alpha=2, target_modules=upstream.LORA_TARGET_MODULES))
    return vae.eval().requires_grad_(False), transformer.eval().requires_grad_(False)


@pytest.fixture(scope="module")
def pair(upstream: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> tuple[MarigoldV2, Any]:
    """Our model and the authors' model over equal, separate copies of one tiny network."""
    vae, transformer = tiny_networks(upstream)
    generator: torch.Generator = torch.Generator().manual_seed(1)
    checkpoint_dir: Path = tmp_path_factory.mktemp("marigold")
    checkpoints: dict[MarigoldV2Output, Path] = {}
    prompts: dict[MarigoldV2Output, Tensor] = {}
    for output in MARIGOLD_V2_OUTPUTS:
        tensors: dict[str, Tensor] = {
            f"Diffuser.{name}": 0.05 * torch.randn(value.shape, generator=generator)
            for name, value in transformer.state_dict().items()
            if "lora_" in name
        }
        if output != "albedo":  # as upstream allows, one checkpoint keeps the stock decoder
            tensors |= {
                f"VAE.{name}": value + 0.01 * torch.randn(value.shape, generator=generator).to(value.dtype)
                for name, value in vae.state_dict().items()
                if name.startswith("decoder.")
            }
        tensors["iREPAStudentProjector.weight"] = torch.zeros(1)  # a leftover of the training, in every released file
        checkpoints[output] = checkpoint_dir / f"{output}.safetensors"
        save_file(tensors, checkpoints[output])
        prompts[output] = torch.randn(1, 5, 32, generator=generator).to(torch.bfloat16)

    theirs: Any = object.__new__(upstream.MarigoldV2)
    theirs.device = torch.device("cpu")
    theirs.vae, theirs.transformer = copy.deepcopy(vae), copy.deepcopy(transformer)
    theirs.checkpoints = {UPSTREAM_NAMES[output]: upstream.load_file(path) for output, path in checkpoints.items()}
    no_padding: Tensor = torch.ones(1, 5, dtype=torch.bool)
    theirs.prompt_embeds = {
        upstream.PROMPT_EMBEDS[upstream.CHECKPOINTS[UPSTREAM_NAMES[output]][1]]: (prompts[output], no_padding) for output in checkpoints
    }
    stock_decoder: dict[str, Tensor] = {k: v.clone() for k, v in vae.state_dict().items() if k.startswith(("decoder.", "post_quant_conv."))}
    vars(theirs)["vae_decoder_state"] = stock_decoder  # read by the authors' load_checkpoint
    prompts["depth"] = prompts["see_through_depth"]  # both depth outputs share one prompt
    return MarigoldV2(vae=vae, transformer=transformer, checkpoints=checkpoints, prompts=prompts, precision="nf4"), theirs


def fresh_model(pair: tuple[MarigoldV2, Any], upstream: ModuleType, precision: MarigoldV2Precision) -> MarigoldV2:
    """Another model over the same tiny weights and checkpoints, with nothing read yet."""
    vae, transformer = tiny_networks(upstream)
    return MarigoldV2(vae=vae, transformer=transformer, checkpoints=pair[0].checkpoints, prompts=pair[0].prompts, precision=precision)


def photo(height: int, width: int) -> UInt8[ndarray, "h w 3"]:
    return np.random.default_rng(3).integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def upstream_pixels(upstream: ModuleType, theirs: Any, rgb: UInt8[ndarray, "h w 3"], monkeypatch: pytest.MonkeyPatch) -> dict[str, Tensor]:
    """Raw decoded pixels of the authors' ``__call__``, taken just before it colours them."""
    monkeypatch.setattr(upstream, "visualize_all", lambda pixels: pixels)
    return theirs(Image.fromarray(rgb))


@pytest.mark.parametrize("image_hw", [(48, 64), (70, 45)])
def test_all_outputs_equal_the_upstream_pixels(
    pair: tuple[MarigoldV2, Any], upstream: ModuleType, monkeypatch: pytest.MonkeyPatch, image_hw: tuple[int, int]
) -> None:
    rgb: UInt8[ndarray, "h w 3"] = photo(*image_hw)
    expected: dict[str, Tensor] = upstream_pixels(upstream, pair[1], rgb, monkeypatch)
    actual: dict[MarigoldV2Output, Float32[Tensor, "3 h w"]] = pair[0].predict_pixels(rgb, MARIGOLD_V2_OUTPUTS)
    for output, pixels in actual.items():
        assert pixels.shape == (3, *image_hw)
        torch.testing.assert_close(pixels, expected[UPSTREAM_NAMES[output]], rtol=0.0, atol=0.0)
    assert not torch.equal(actual["depth"], actual["see_through_depth"])


def test_one_output_does_not_depend_on_the_previous_ones(pair: tuple[MarigoldV2, Any]) -> None:
    rgb: UInt8[ndarray, "h w 3"] = photo(32, 32)
    together: dict[MarigoldV2Output, Float32[Tensor, "3 h w"]] = pair[0].predict_pixels(rgb, MARIGOLD_V2_OUTPUTS)
    for output in reversed(MARIGOLD_V2_OUTPUTS):
        torch.testing.assert_close(pair[0].predict_pixels(rgb, (output,))[output], together[output], rtol=0.0, atol=0.0)


def test_aarch64_reads_the_adapter_without_a_memory_map(
    pair: tuple[MarigoldV2, Any], upstream: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    rgb: UInt8[ndarray, "h w 3"] = photo(32, 32)
    expected: Float32[Tensor, "3 h w"] = pair[0].predict_pixels(rgb, ("depth",))["depth"]

    def no_memory_map(path: Path) -> dict[str, Tensor]:
        raise AssertionError(f"{path} was memory-mapped")

    monkeypatch.setattr(marigold_v2_module.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(marigold_v2_module, "load_file", no_memory_map)
    torch.testing.assert_close(fresh_model(pair, upstream, "nf4").predict_pixels(rgb, ("depth",))["depth"], expected, rtol=0.0, atol=0.0)


def test_each_adapter_is_read_once_until_the_model_moves(
    pair: tuple[MarigoldV2, Any], upstream: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    model: MarigoldV2 = fresh_model(pair, upstream, "nf4")
    reads: list[Path] = []

    def counted(path: Path) -> dict[str, Tensor]:
        reads.append(path)
        return load_file(path)

    monkeypatch.setattr(marigold_v2_module.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(marigold_v2_module, "load_file", counted)
    rgb: UInt8[ndarray, "h w 3"] = photo(32, 32)
    first: dict[MarigoldV2Output, Float32[Tensor, "3 h w"]] = model.predict_pixels(rgb, ("depth", "albedo", "depth"))
    assert reads == [model.checkpoints["depth"], model.checkpoints["albedo"]]
    again: Float32[Tensor, "3 h w"] = model.to("cpu").predict_pixels(rgb, ("depth",))["depth"]
    assert len(reads) == 3
    torch.testing.assert_close(again, first["depth"], rtol=0.0, atol=0.0)


def test_the_modulation_weights_are_gone(pair: tuple[MarigoldV2, Any]) -> None:
    """They depend on the fixed timestep only; the equality tests above prove that the constants are right."""
    assert not [name for name in pair[0].transformer.state_dict() if "_mod." in name]


def test_fp8_is_close_to_nf4_and_switches_adapters(pair: tuple[MarigoldV2, Any], upstream: ModuleType) -> None:
    fp8: MarigoldV2 = fresh_model(pair, upstream, "fp8")
    assert not [name for name, module in fp8.transformer.transformer_blocks.named_modules() if name.endswith(".base") and type(module).__name__ != "Mxfp8Linear"]
    rgb: UInt8[ndarray, "h w 3"] = photo(48, 64)
    exact: dict[MarigoldV2Output, Float32[Tensor, "3 h w"]] = pair[0].predict_pixels(rgb, MARIGOLD_V2_OUTPUTS)
    rounded: dict[MarigoldV2Output, Float32[Tensor, "3 h w"]] = fp8.predict_pixels(rgb, MARIGOLD_V2_OUTPUTS)
    for output in MARIGOLD_V2_OUTPUTS:
        error: float = float((rounded[output] - exact[output]).abs().mean())
        assert 0.0 < error < 0.1 * float(exact[output].std())


def test_a_dropped_model_frees_its_networks(pair: tuple[MarigoldV2, Any], upstream: ModuleType) -> None:
    model: MarigoldV2 = fresh_model(pair, upstream, "fp8")
    networks: list[weakref.ref[torch.nn.Module]] = [weakref.ref(model.vae), weakref.ref(model.transformer)]
    model.predict_pixels(photo(32, 32), ("depth",))
    del model
    gc.collect()
    assert [network() for network in networks] == [None, None]


def test_long_photos_are_processed_at_the_upstream_size(upstream: ModuleType) -> None:
    rgb: UInt8[ndarray, "h w 3"] = photo(1000, 2100)
    ours: Float32[Tensor, "1 3 nh nw"] = marigold_v2_module.preprocess(rgb, torch.device("cpu"))
    assert ours.shape == (1, 3, 736, 1536)
    torch.testing.assert_close(ours, upstream.preprocess(Image.fromarray(rgb), torch.device("cpu")), rtol=0.0, atol=0.0)
    assert upstream.SEED == SEED


def test_a_checkpoint_with_foreign_keys_is_rejected(pair: tuple[MarigoldV2, Any], upstream: ModuleType, tmp_path: Path) -> None:
    path: Path = tmp_path / "foreign.safetensors"
    save_file({"Diffuser.nonsense.lora_A.weight": torch.zeros(1)}, path)
    model: MarigoldV2 = fresh_model(pair, upstream, "nf4")
    model.checkpoints = {"depth": path}
    with pytest.raises(ValueError, match="nonsense"):
        model.predict_pixels(photo(32, 32), ("depth",))


@pytest.fixture
def loads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Replace the loading of weights; the list records the backend and precision of every load."""
    loads: list[tuple[str, str]] = []

    def load(backend: str, precision: str) -> MarigoldV2:
        loads.append((backend, precision))
        return object.__new__(MarigoldV2)

    monkeypatch.setattr(MarigoldV2, "from_pretrained", load)
    marigold_v2_module._shared_models.clear()
    return loads


def test_predictors_share_one_backbone_while_one_of_them_lives(loads: list[tuple[str, str]]) -> None:
    first: MarigoldV2 = shared_marigold_v2("cuda")
    assert shared_marigold_v2("cuda", "tensorrt", "fp8") is first
    assert loads == [("tensorrt", "fp8")]
    other: MarigoldV2 = shared_marigold_v2("cuda", "torch")
    assert other is not first and loads[1:] == [("torch", "fp8")]
    del first
    shared_marigold_v2("cuda")
    assert loads[2:] == [("tensorrt", "fp8")]


def test_what_cannot_run_fails_and_names_what_can(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("trtkit.mxfp8.mxfp8_works", lambda: False)
    marigold_v2_module._shared_models.clear()
    with pytest.raises(RuntimeError, match="precision='nf4'"):
        shared_marigold_v2("cuda", "torch", "fp8")
    with pytest.raises(ValueError, match="backend='torch'"):
        shared_marigold_v2("cuda", "tensorrt", "nf4")


def test_cpu_is_rejected() -> None:
    with pytest.raises(ValueError, match="CUDA"):
        shared_marigold_v2("cpu")


def test_registries_import_without_the_heavy_packages() -> None:
    script: str = """
import sys
for name in ("diffusers", "peft", "bitsandbytes"):
    sys.modules[name] = None  # import raises ModuleNotFoundError
import monopriors.gradio_ui.depth_compare_ui
from monopriors.models.albedo import albedo_predictor_defaults
from monopriors.models.relative_depth import relative_predictor_defaults
from monopriors.models.surface_normal import normal_predictor_defaults
assert {"marigold-v2", "marigold-v2-see-through"} <= set(relative_predictor_defaults)
assert "marigold-v2-normal" in normal_predictor_defaults
assert set(albedo_predictor_defaults) == {"marigold-v2-albedo"}
"""
    result: subprocess.CompletedProcess[str] = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


class BlocksInTorch:
    """Stands in for the engine: the module that is exported, run by PyTorch."""

    def __init__(self, blocks: torch.nn.ModuleList) -> None:
        self.module: BlocksForExport = BlocksForExport(blocks)
        self.input_names: list[str] = [*MAIN_INPUTS, *block_adapters(blocks)]

    def __call__(self, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
        assert list(inputs) == self.input_names
        tables: set[str] = {name for name in MAIN_INPUTS if "_" in name}
        with torch.autocast("cpu", enabled=False):
            outputs = self.module(*(value if name in tables else value.to(torch.bfloat16) for name, value in inputs.items()))
        return dict(zip(OUTPUTS, outputs, strict=True))


def test_the_engine_takes_the_place_of_the_blocks_for_every_output(pair: tuple[MarigoldV2, Any], upstream: ModuleType) -> None:
    vae, transformer = tiny_networks(upstream)
    runtime: BlocksInTorch = BlocksInTorch(pair[0].transformer.transformer_blocks)
    model: MarigoldV2 = MarigoldV2(
        vae=vae, transformer=transformer, checkpoints=pair[0].checkpoints, prompts=pair[0].prompts, precision="nf4"
    )
    model.use_engine(lambda: runtime)
    assert (model.backend, model.precision) == ("tensorrt", "fp8")
    for image_hw in ((48, 64), (70, 45)):
        rgb: UInt8[ndarray, "h w 3"] = photo(*image_hw)
        expected: dict[MarigoldV2Output, Float32[Tensor, "3 h w"]] = pair[0].predict_pixels(rgb, MARIGOLD_V2_OUTPUTS)
        for output, pixels in model.predict_pixels(rgb, MARIGOLD_V2_OUTPUTS).items():
            # Rotation tables in real numbers round differently; another output's adapter is 0.05 and more away.
            assert float((pixels - expected[output]).abs().mean()) < 0.01, (output, image_hw)


def test_an_engine_does_not_leave_the_gpu(pair: tuple[MarigoldV2, Any], upstream: ModuleType) -> None:
    model: MarigoldV2 = fresh_model(pair, upstream, "nf4")
    model.use_engine(lambda: BlocksInTorch(pair[0].transformer.transformer_blocks))
    with pytest.raises(RuntimeError, match="cannot move to the CPU.*backend='torch'"):
        model.to("cpu")


def test_8_bit_weights_are_not_taken_for_an_export(pair: tuple[MarigoldV2, Any], upstream: ModuleType) -> None:
    with pytest.raises(ValueError, match="precision='nf4'"):
        BlocksForExport(fresh_model(pair, upstream, "fp8").transformer.transformer_blocks)


def test_the_export_is_quantized_by_the_plan(pair: tuple[MarigoldV2, Any], tmp_path: Path) -> None:
    blocks: torch.nn.ModuleList = pair[0].transformer.transformer_blocks
    export_blocks(blocks, tmp_path / "blocks.onnx")
    exported = onnx.load(tmp_path / "blocks.onnx")
    assert [value.name for value in exported.graph.input] == [*MAIN_INPUTS, *block_adapters(blocks)]
    ranges: ActivationRanges = load_ranges()
    first_block: ActivationRanges = ActivationRanges(
        {name: amax for name, amax in ranges.input_amax.items() if name.startswith("0.")},
        {name: amax for name, amax in ranges.attention_amax.items() if name.startswith("0.")},
    )
    for unquantized, fp8_tensors in ((1, 0), (0, 3)):
        quantized = quantize_qdq(copy.deepcopy(exported), precision_plan(first_block, unquantized))
        names: set[str] = {tensor.name for tensor in quantized.graph.initializer}
        assert {f"blocks.{name}.base.w_fp8" for name in first_block.input_amax} <= names
        assert len([name for name in names if name.startswith("blocks.0.attn.") and name.endswith((".q.a_s8", ".k.a_s8", ".v.a_s8"))]) == fp8_tensors


def test_the_committed_ranges_cover_every_layer() -> None:
    ranges: ActivationRanges = load_ranges()
    assert len(ranges.input_amax) == 60 * 12 and len(ranges.attention_amax) == 60 * 3
    assert all(0.0 < amax < 1e6 for amax in (*ranges.input_amax.values(), *ranges.attention_amax.values()))


def test_calibration_makes_the_images_of_the_committed_ranges_and_starts_no_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng: np.random.Generator = np.random.default_rng(0)
    for index in range(9):
        Image.fromarray(rng.integers(0, 256, (90, 120, 3), dtype=np.uint8)).save(tmp_path / f"{index}.png")
    measured: dict[str, UInt8[ndarray, "h w 3"]] = {}

    def measure_ranges(model: Any, photos: dict[str, UInt8[ndarray, "h w 3"]]) -> ActivationRanges:
        measured.update(photos)
        return ActivationRanges({"0.attn.to_q": 2.0}, {"0.attn.q": 3.0})

    def no_build() -> Path:
        raise AssertionError("a calibration must not start the 10-minute build")

    monkeypatch.setattr(build_marigold_v2_engine.MarigoldV2, "from_pretrained", lambda *args, **kwargs: None)
    monkeypatch.setattr(build_marigold_v2_engine, "measure_ranges", measure_ranges)
    monkeypatch.setattr(build_marigold_v2_engine, "ensure_marigold_v2_engine", no_build)
    ranges_path: Path = tmp_path / "out" / "ranges.rrd"
    build_marigold_v2_engine.main(build_marigold_v2_engine.Config(calibration_dir=tmp_path, ranges_path=ranges_path))
    assert load_ranges(ranges_path).input_amax == {"0.attn.to_q": 2.0}
    committed = read_calibration_rrd(marigold_v2_engine.RANGES_PATH, marigold_v2_engine.CALIBRATION_MODEL)
    assert sorted(measured) == committed.tables["/split/calibration"]["source"]
    assert [measured[name].shape[:2] for name in ("plain0", "over1", "sketch3", "shape320x240")] == [(1152, 1536), (576, 768), (864, 1152), (240, 320)]


def test_a_machine_without_tensorrt_is_told_to_use_pytorch(monkeypatch: pytest.MonkeyPatch) -> None:
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *args: None if name == "tensorrt" else find_spec(name, *args))
    marigold_v2_module._shared_models.clear()
    with pytest.raises(RuntimeError, match="not installed.*backend='torch'"):
        shared_marigold_v2("cuda")
    with pytest.raises(RuntimeError, match="not installed.*backend='torch'"):
        build_marigold_v2_engine.main(build_marigold_v2_engine.Config())


def test_a_calibration_without_fp8_products_says_so_before_it_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for index in range(6):
        Image.fromarray(photo(20, 30)).save(tmp_path / f"{index}.png")
    monkeypatch.setattr("trtkit.mxfp8.mxfp8_works", lambda: False)
    monkeypatch.setattr("diffusers.AutoencoderKLQwenImage.from_pretrained", lambda *args, **options: pytest.fail("the weights load"))
    with pytest.raises(RuntimeError, match="no working FP8 product"):
        build_marigold_v2_engine.main(build_marigold_v2_engine.Config(calibration_dir=tmp_path))


@pytest.mark.parametrize("short", ["host RAM", "disk", "GPU memory"])
def test_the_build_is_refused_before_it_starts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, short: str) -> None:
    gib: int = 2**30
    monkeypatch.setattr(marigold_v2_engine, "_available_ram_gib", lambda: 8.0 if short == "host RAM" else 500.0)
    monkeypatch.setattr(marigold_v2_engine.shutil, "disk_usage", lambda path: SimpleNamespace(free=(3 if short == "disk" else 500) * gib))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: ((3 if short == "GPU memory" else 500) * gib, 500 * gib))
    monkeypatch.setattr(marigold_v2_engine.subprocess, "run", lambda *args, **options: pytest.fail("a build step started"))
    with pytest.raises(RuntimeError, match=f"{short}.* needed.*backend='torch'"):
        marigold_v2_engine._build(tmp_path / "cache" / "blocks.engine")


def test_a_build_says_what_it_does_and_leaves_only_the_engine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    steps: list[str] = []

    def run(command: list[str], **options: Any) -> None:
        step, source, target = command[-3], Path(command[-2]), Path(command[-1])
        assert step == "export" or source.exists()
        steps.append(step)
        target.write_text(step)

    monkeypatch.setattr(marigold_v2_engine, "check_build_resources", lambda directory: None)
    monkeypatch.setattr(marigold_v2_engine.subprocess, "run", run)
    engine: Path = tmp_path / "cache" / "blocks.engine"
    marigold_v2_engine._build(engine)
    assert steps == ["export", "quantize", "build"] and list(engine.parent.iterdir()) == [engine]
    printed: str = capsys.readouterr().out
    assert "10 minutes" in printed and "GiB of host RAM" in printed and "backend='torch'" in printed
