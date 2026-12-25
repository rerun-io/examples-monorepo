"""Marigold V2: depth, see-through depth, normals and albedo from one Qwen-Image-Edit backbone.

Port of the authors' inference code (https://huggingface.co/spaces/toshas/Marigold-V2 at e28f59a, code
https://github.com/huawei-bayerlab/marigold-v2, paper https://arxiv.org/abs/2609.08084). Every output is one model step:
encode the photo, run the transformer with the LoRA adapter of that output, decode.

This module returns only the raw decoded pixels. What they mean is the matter of the adapters: log depth in
:mod:`monopriors.models.relative_depth.marigold_v2`, axes in :mod:`monopriors.models.surface_normal.marigold_v2`, colour
in :mod:`monopriors.models.albedo.marigold_v2`.

``diffusers``, ``peft`` and ``bitsandbytes`` load on first use: only the monoprior environments install them all.
"""

from __future__ import annotations

import gc
import math
import os
import platform
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from timeit import default_timer as timer
from types import MethodType
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, get_args
from unittest.mock import patch
from weakref import WeakValueDictionary

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from huggingface_hub import hf_hub_download
from jaxtyping import Float, Float32, UInt8
from numpy import ndarray
from PIL import Image
from safetensors.torch import load, load_file
from torch import Tensor

from monopriors.models.moge_v2.predictor import MoGeV2TorchPredictor

if TYPE_CHECKING:
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
    from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel
else:
    AutoencoderKLQwenImage = object
    QwenImageTransformer2DModel = object

MarigoldV2Output: TypeAlias = Literal["depth", "see_through_depth", "normals", "albedo"]
"""``see_through_depth`` is the depth of the scene behind glass."""
MARIGOLD_V2_OUTPUTS: tuple[MarigoldV2Output, ...] = get_args(MarigoldV2Output)

MarigoldV2Backend: TypeAlias = Literal["tensorrt", "torch"]
"""What runs the transformer blocks.

- ``tensorrt``: an FP8 TensorRT engine, the fastest. The first use on a machine builds it, in about 10 minutes.
- ``torch``: PyTorch. It starts without a build and runs both precisions.
"""
DEFAULT_BACKEND: MarigoldV2Backend = "tensorrt"
MarigoldV2Precision: TypeAlias = Literal["fp8", "nf4"]
"""How the transformer's weights are stored and multiplied. Both start from the 4-bit NF4 weights, because the adapters
were trained on them.

- ``fp8``: 8-bit products, the faster one. Against ground truth no measurable loss, but not the same: normals move by about
  2 deg on average, four times as much as with another encoder seed. In PyTorch it needs a Blackwell GPU.
- ``nf4``: unpacked for each bfloat16 product, as the authors do. Needs the least memory. PyTorch only.
"""
DEFAULT_PRECISION: MarigoldV2Precision = "fp8"
BlockRuntime: TypeAlias = Callable[[dict[str, Tensor]], dict[str, Tensor]]
"""An engine: tensors by name in and out."""

BASE_REPO_ID: str = "Qwen/Qwen-Image-Edit-2509"
BASE_REVISION: str = "d3968ef930e841f4c73640fb8afa3b306a78167e"
MODEL_REPO_ID: str = "huawei-bayerlab/marigold-v2-0"
MODEL_REVISION: str = "cdf9810fb690886391a63aec012b5f501064fb0d"
CHECKPOINT_FILES: dict[MarigoldV2Output, str] = {
    "depth": "depth/Log-stage2/trainables.safetensors",
    "see_through_depth": "depth/Log-layered/trainables.safetensors",
    "normals": "normals/trainables.safetensors",
    "albedo": "albedo/trainables.safetensors",
}
"""LoRA adapter and VAE decoder of each output."""
PROMPT_NAMES: dict[MarigoldV2Output, str] = {
    "depth": "qwen_edit_2509_qwen_depth_realimg512",
    "see_through_depth": "qwen_edit_2509_qwen_depth_realimg512",
    "normals": "qwen_edit_2509_qwen_normals_dummy512",
    "albedo": "qwen_edit_2509_qwen_albedo_rgb_dummy512",
}
"""Stored prompt embeddings; they replace the text encoder."""
LORA_TARGET_MODULES: list[str] = [
    "img_in",
    "txt_in",
    "norm_out.linear",
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "add_q_proj",
    "add_k_proj",
    "add_v_proj",
    "to_add_out",
    "img_mlp.net.0.proj",
    "img_mlp.net.2",
    "txt_mlp.net.0.proj",
    "txt_mlp.net.2",
]
MAX_LONG_SIDE: int = 1536
"""Longer photos are processed at this size; the outputs come back at the photo's size."""
COMPILE_CACHE_DIR: Path = Path("~/.cache/monoprior/torch-compile").expanduser()
RECOMPILE_LIMIT: int = 64
"""PyTorch's default of 8 variants per function is too few for the VAE's blocks, which share one; the rest would stay eager."""
WARM_UP_SIZES_HW: tuple[tuple[int, int], ...] = ((768, 512), (640, 512), (496, 752))
"""``torch.compile`` generalizes the kernels over these photo sizes; after them no other size compiles again."""
SEED: int = 2026
"""Seed of the VAE encoder's sample: the authors' choice, so equal photos give equal outputs."""


class MarigoldV2:
    """One backbone for all outputs. A call switches to the adapter of each output it needs, so calls take a lock."""

    def __init__(
        self,
        vae: AutoencoderKLQwenImage,
        transformer: QwenImageTransformer2DModel,
        checkpoints: Mapping[MarigoldV2Output, Path],
        prompts: Mapping[MarigoldV2Output, Float[Tensor, "1 n_tokens dim"]],
        precision: MarigoldV2Precision,
    ) -> None:
        """Wrap loaded networks; :func:`shared_marigold_v2` is the usual way to get the released ones.

        Args:
            vae: bfloat16 VAE with the stock decoder.
            transformer: Transformer with empty LoRA layers for ``LORA_TARGET_MODULES``.
            checkpoints: Adapter file of each output.
            prompts: bfloat16 prompt embeddings of each output, without padding.
            precision: Arithmetic of the transformer blocks.
        """
        self.backend: MarigoldV2Backend = "torch"
        """What runs the transformer blocks; :meth:`use_engine` changes it."""
        self.precision: MarigoldV2Precision = precision
        self.vae: AutoencoderKLQwenImage = vae
        self.transformer: QwenImageTransformer2DModel = transformer
        self.checkpoints: dict[MarigoldV2Output, Path] = dict(checkpoints)
        self.prompts: dict[MarigoldV2Output, Float[Tensor, "1 n_tokens dim"]] = dict(prompts)
        _convolve_single_frames(vae)
        _fold_modulation(transformer)
        # Most checkpoints ship a fine-tuned VAE decoder; keep the stock one for those that do not.
        self._stock_decoder: dict[str, Tensor] = {
            name: value.to("cpu", copy=True) for name, value in vae.state_dict().items() if name.startswith(("decoder.", "post_quant_conv."))
        }
        self._swapped: dict[str, torch.nn.Parameter] = {
            f"Diffuser.{name}": parameter for name, parameter in transformer.named_parameters() if "lora_" in name
        } | {f"VAE.{name}": parameter for name, parameter in vae.named_parameters() if name in self._stock_decoder}
        """Everything that differs between the outputs, by its name in the checkpoints."""
        _replace_linears(transformer, precision)
        self._adapters: dict[MarigoldV2Output, dict[str, Tensor]] = {}
        """Adapters read so far. They stay on the device (1.7 GiB each), so that a switch copies nothing."""
        self._active: MarigoldV2Output | None = None
        self._moge: MoGeV2TorchPredictor | None = None
        self._lock: threading.RLock = threading.RLock()

    @classmethod
    def from_pretrained(cls, backend: MarigoldV2Backend, precision: MarigoldV2Precision, compiled: bool = True) -> MarigoldV2:
        """Download (once, 46 GB) the released weights and load them on the GPU, and build the engine if the machine has none.

        Args:
            backend: What runs the transformer blocks.
            precision: Their arithmetic.
            compiled: Compile the networks now, which pays off after a few photos.

        Raises:
            RuntimeError: If this machine cannot run what is asked for; the message names what it can run.
        """
        if (backend, precision) == ("torch", "fp8"):
            from trtkit.mxfp8 import mxfp8_works

            if not mxfp8_works():
                raise RuntimeError("Marigold V2: this GPU has no working FP8 product in PyTorch; choose precision='nf4'.")
        from diffusers import BitsAndBytesConfig
        from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
        from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel
        from peft import LoraConfig, prepare_model_for_kbit_training

        engine: Path | None = None
        if backend == "tensorrt":
            from monopriors.models import marigold_v2_engine

            engine = marigold_v2_engine.ensure_marigold_v2_engine()  # first: a build needs the GPU for itself
        print(f"Loading Marigold V2 (backend {backend}, precision {precision})...")
        start: float = timer()
        # The outputs and photo sizes need blocks of many sizes. PyTorch's usual cache keeps up to 6 GiB of misfits, and with a
        # second model beside this one that fills a 32 GB card; segments that grow in place keep it near what is in use.
        torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
        vae: AutoencoderKLQwenImage = AutoencoderKLQwenImage.from_pretrained(
            BASE_REPO_ID, revision=BASE_REVISION, subfolder="vae", torch_dtype=torch.bfloat16, device_map="cuda", use_safetensors=True
        )
        # diffusers would allocate one block for the whole transformer first. Its own cache of position tables, which outlives
        # the model, then keeps those 9.5 GiB from ever going back to the GPU, here and after the 8-bit conversion.
        with patch("diffusers.models.modeling_utils._caching_allocator_warmup"):
            transformer: QwenImageTransformer2DModel = QwenImageTransformer2DModel.from_pretrained(
                BASE_REPO_ID,
                revision=BASE_REVISION,
                subfolder="transformer",
                torch_dtype=torch.bfloat16,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    llm_int8_skip_modules=["transformer_blocks.0.img_mod"],
                ),
                device_map="cuda",
                # Memory-mapped copies to the GPU are slow on the DGX Spark; elsewhere they save the RAM of a 10 GB shard.
                disable_mmap=platform.machine() == "aarch64",
            )
        # Training kept the non-quantized parameters in fp32 through this call; mirror it for identical numerics.
        prepare_model_for_kbit_training(transformer, use_gradient_checkpointing=False)
        transformer.add_adapter(LoraConfig(r=128, lora_alpha=128, target_modules=LORA_TARGET_MODULES))
        for name, parameter in transformer.named_parameters():
            if "lora_" in name:
                parameter.data = parameter.data.to(torch.bfloat16)
        transformer.requires_grad_(False)

        def fetch(filename: str) -> Path:
            return Path(hf_hub_download(MODEL_REPO_ID, filename, revision=MODEL_REVISION))

        def load_prompt(name: str) -> Float[Tensor, "1 n_tokens dim"]:
            embeds: Float[Tensor, "b n_tokens dim"] = torch.load(fetch(f"qwen_text_embeddings/{name}_prompt_embeds.pt"), weights_only=True)
            mask: Tensor = torch.load(fetch(f"qwen_text_embeddings/{name}_prompt_mask.pt"), weights_only=True)
            if not (mask[:1] > 0).all():
                raise ValueError(f"Marigold V2: the stored prompt {name} has padding, which the transformer call does not mask.")
            return embeds[:1].to("cuda", torch.bfloat16)

        model: MarigoldV2 = cls(
            vae=vae,
            transformer=transformer,
            checkpoints={output: fetch(filename) for output, filename in CHECKPOINT_FILES.items()},
            prompts={output: load_prompt(name) for output, name in PROMPT_NAMES.items()},
            precision=precision if engine is None else "nf4",  # an 8-bit conversion would be thrown away
        )
        if engine is not None:
            model.use_engine(lambda: marigold_v2_engine.load_engine(engine))
        torch.cuda.empty_cache()  # what the conversion left
        if compiled and os.environ.get("PIXI_DEV_MODE") != "1":  # beartype is on: compiled code cannot run under it
            model.compile()
        print(f"Marigold V2 loaded. Time: {timer() - start:.2f}s")
        return model

    def use_engine(self, load: Callable[[], BlockRuntime]) -> None:
        """Let an engine run the transformer blocks, and free their weights before it loads."""
        from monopriors.models.marigold_v2_engine import EngineBlocks, block_adapters

        adapters: dict[str, Tensor] = block_adapters(self.transformer.transformer_blocks)
        self.transformer.transformer_blocks = torch.nn.ModuleList()
        gc.collect()
        torch.cuda.empty_cache()
        self.transformer.transformer_blocks = torch.nn.ModuleList([EngineBlocks(adapters, load())])
        self.backend, self.precision = "tensorrt", "fp8"

    def compile(self) -> None:
        """Compile the transformer blocks and the VAE's residual blocks, and warm them up for every photo size.

        The rest of the VAE stays eager: compiling it whole saves another 30 ms per output but takes 18 s more on a first start.
        ``torch.compile`` keeps its kernels on disk, so the first start on a machine takes longest.
        """
        from diffusers.models.autoencoders.autoencoder_kl_qwenimage import QwenImageResidualBlock
        from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformerBlock

        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(COMPILE_CACHE_DIR))
        print("Compiling Marigold V2 (once per start; longest on the first start of a machine)...")
        for block in self.transformer.transformer_blocks:
            if isinstance(block, QwenImageTransformerBlock):  # not an engine
                block.compile(dynamic=True, recompile_limit=RECOMPILE_LIMIT)
        for module in self.vae.modules():
            if isinstance(module, QwenImageResidualBlock):
                module.compile(dynamic=True, recompile_limit=RECOMPILE_LIMIT)
        for height, width in WARM_UP_SIZES_HW:
            self.predict_pixels(np.zeros((height, width, 3), dtype=np.uint8), ("depth",))

    @property
    def moge(self) -> MoGeV2TorchPredictor:
        """MoGe-2, loaded on first use: the depth adapters take the log range and the camera from it."""
        with self._lock:
            if self._moge is None:
                self._moge = MoGeV2TorchPredictor(encoder="vitl", heads="geometry")
            return self._moge

    def to(self, device: Literal["cpu", "cuda"], /) -> MarigoldV2:
        """Move all networks, for every predictor that shares them. Prediction needs CUDA.

        Raises:
            RuntimeError: If a TensorRT engine is to leave the GPU, which it cannot.
        """
        if self.backend == "tensorrt" and device == "cpu":
            raise RuntimeError("Marigold V2: a TensorRT engine cannot move to the CPU. Drop its predictors to free the GPU, or choose backend='torch'.")
        with self._lock:
            # pyrefly reads diffusers' wrapped ``to`` as unbound.
            self.vae.to(device)  # pyrefly: ignore[bad-argument-type]
            self.transformer.to(device)  # pyrefly: ignore[bad-argument-type]
            if self._moge is not None:
                self._moge.model.to(device)
            self._adapters.clear()  # they are on the old device; the next prediction reads what it needs again
            self._active = None
        return self

    def _activate(self, output: MarigoldV2Output) -> None:
        """Point the shared networks at the LoRA adapter and the VAE decoder of one output."""
        if self._active == output:
            return
        if output not in self._adapters:
            self._adapters[output] = self._read_adapter(output)
        for name, tensor in self._adapters[output].items():
            self._swapped[name].data = tensor
        self._active = output

    def _read_adapter(self, output: MarigoldV2Output) -> dict[str, Tensor]:
        path: Path = self.checkpoints[output]
        # As for the transformer: copying a memory-mapped adapter to the GPU takes 7 s on the DGX Spark, reading it first 1 s.
        tensors: dict[str, Tensor] = load(path.read_bytes()) if platform.machine() == "aarch64" else load_file(path)
        # The files also hold a projector that only the training used.
        tensors = {name: value for name, value in tensors.items() if name.startswith(("Diffuser.", "VAE."))}
        tensors = {f"VAE.{name}": value for name, value in self._stock_decoder.items()} | tensors
        if tensors.keys() != self._swapped.keys():
            unexpected, missing = sorted(tensors.keys() - self._swapped.keys()), sorted(self._swapped.keys() - tensors.keys())
            raise ValueError(f"Marigold V2 {output}: unexpected keys {unexpected}, missing keys {missing}")
        return {name: value.to(self._swapped[name].device, self._swapped[name].dtype) for name, value in tensors.items()}

    @torch.no_grad()
    def predict_pixels(self, rgb: UInt8[ndarray, "h w 3"], outputs: Sequence[MarigoldV2Output]) -> dict[MarigoldV2Output, Float32[Tensor, "3 h w"]]:
        """Predict the raw decoded pixels of the requested outputs, about [-1, 1], at the photo's size.

        An output does not depend on which others are requested with it.

        Args:
            rgb: uint8 photo.
            outputs: Outputs to compute, in this order.
        """
        with self._lock:
            device: torch.device = self.vae.device
            pixels: dict[MarigoldV2Output, Float32[Tensor, "3 h w"]] = {}
            with torch.autocast(device.type, dtype=torch.bfloat16):
                rgb_latents: Float[Tensor, "1 c 1 lh lw"] = _encode(preprocess(rgb, device), self.vae)
                for output in outputs:
                    self._activate(output)
                    latents: Float[Tensor, "1 c 1 lh lw"] = _flow_step(rgb_latents, self.transformer, self.prompts[output])
                    decoded: Float[Tensor, "1 3 nh nw"] = _decode(latents, self.vae)
                    pixels[output] = F.interpolate(decoded.float(), size=rgb.shape[:2], mode="bilinear", align_corners=False)[0]
        return pixels


_shared_models: WeakValueDictionary[tuple[MarigoldV2Backend, MarigoldV2Precision], MarigoldV2] = WeakValueDictionary()
_shared_lock: threading.Lock = threading.Lock()


def shared_marigold_v2(
    device: Literal["cpu", "cuda"], backend: MarigoldV2Backend = DEFAULT_BACKEND, precision: MarigoldV2Precision = DEFAULT_PRECISION
) -> MarigoldV2:
    """Return this process's one loaded backbone; its memory is free again when the last predictor drops it.

    ``backend`` and ``precision`` of the result say what runs.

    Raises:
        ValueError: If CPU is requested, or ``nf4`` with TensorRT.
        RuntimeError: If this machine cannot run what is asked for; the message names what it can run.
    """
    if device != "cuda":
        raise ValueError(f"Marigold V2 predictors require CUDA; device={device!r} is unsupported.")
    if backend == "tensorrt" and precision == "nf4":
        raise ValueError("Marigold V2: precision 'nf4' runs in PyTorch only; choose backend='torch' with it.")
    with _shared_lock:
        model: MarigoldV2 | None = _shared_models.get((backend, precision))
        if model is None:
            model = MarigoldV2.from_pretrained(backend, precision)
            _shared_models[backend, precision] = model
        return model


def preprocess(rgb: UInt8[ndarray, "h w 3"], device: torch.device) -> Float32[Tensor, "1 3 nh nw"]:
    """Resize to at most ``MAX_LONG_SIDE``, both sides multiples of 16, and scale to [-1, 1]."""
    height, width, _ = rgb.shape
    scale: float = min(1.0, MAX_LONG_SIDE / max(height, width))
    network_wh: tuple[int, int] = (math.ceil(round(width * scale) / 16) * 16, math.ceil(round(height * scale) / 16) * 16)
    resized: Image.Image = Image.fromarray(rgb).resize(network_wh, Image.Resampling.LANCZOS)
    scaled: Float32[ndarray, "nh nw 3"] = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
    return rearrange(torch.from_numpy(scaled), "h w c -> 1 c h w").to(device)


def _latent_stats(vae: AutoencoderKLQwenImage, like: Tensor) -> tuple[Float[Tensor, "1 c 1 1 1"], Float[Tensor, "1 c 1 1 1"]]:
    mean: Float[Tensor, "c"] = torch.tensor(vae.config["latents_mean"], device=like.device, dtype=like.dtype)
    # The inverse, in the latents' own dtype, on purpose: its rounding is part of the reference numerics.
    std_inverse: Float[Tensor, "c"] = 1.0 / torch.tensor(vae.config["latents_std"], device=like.device, dtype=like.dtype)
    return rearrange(mean, "c -> 1 c 1 1 1"), rearrange(std_inverse, "c -> 1 c 1 1 1")


def _encode(rgb: Float32[Tensor, "1 3 nh nw"], vae: AutoencoderKLQwenImage) -> Float[Tensor, "1 c 1 lh lw"]:
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

    # The networks themselves instead of ``vae.encode``, which also keeps a copy of every layer's input for a next video frame.
    moments: Float[Tensor, "1 c2 1 lh lw"] = vae.quant_conv(vae.encoder(rgb.to(vae.dtype).unsqueeze(2)))
    latents: Float[Tensor, "1 c 1 lh lw"] = DiagonalGaussianDistribution(moments).sample(torch.Generator(rgb.device).manual_seed(SEED))
    mean, std_inverse = _latent_stats(vae, latents)
    return (latents - mean) * std_inverse


def _decode(latents: Float[Tensor, "1 c 1 lh lw"], vae: AutoencoderKLQwenImage) -> Float[Tensor, "1 3 nh nw"]:
    mean, std_inverse = _latent_stats(vae, latents)
    return vae.decoder(vae.post_quant_conv(latents / std_inverse + mean))[:, :, 0].clamp(-1.0, 1.0)


def _convolve_single_frames(vae: AutoencoderKLQwenImage) -> None:
    """Run the causal 3D convolutions of this video VAE as 2D ones; the weights and their names stay as they are.

    A photo is a video of one frame. Before it the causal padding puts only zeros, so of each kernel only the last
    temporal slice sees data: a 2D convolution with that slice is the same sum with a third of the work.
    """
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage import QwenImageCausalConv3d

    def forward(self: QwenImageCausalConv3d, x: Float[Tensor, "b c 1 h w"], cache_x: None = None) -> Float[Tensor, "b c2 1 h2 w2"]:
        if x.shape[2] != 1 or cache_x is not None:
            raise ValueError("Marigold V2 runs the VAE on single frames only.")
        padding_hw: tuple[int, int] = (int(self._padding[2]), int(self._padding[0]))
        return F.conv2d(x[:, :, 0], self.weight[:, :, -1], self.bias, stride=self.stride[1:], padding=padding_hw).unsqueeze(2)

    for module in vae.modules():
        if isinstance(module, QwenImageCausalConv3d):
            module.forward = MethodType(forward, module)


def _timestep(device: torch.device) -> Float[Tensor, "1"]:
    """The one timestep of this model, in bf16 arithmetic on purpose: this is how it was computed during training."""
    return torch.full((1,), 499.0, device=device, dtype=torch.bfloat16) / 1000.0


class _Constant(torch.nn.Module):
    """Stands in for a layer whose input never changes."""

    value: Tensor

    def __init__(self, value: Tensor) -> None:
        super().__init__()
        self.register_buffer("value", value, persistent=False)

    def forward(self, unused: Tensor | None) -> Tensor:
        return self.value


@torch.no_grad()
def _fold_modulation(transformer: QwenImageTransformer2DModel) -> None:
    """Replace the modulation layers of all blocks by their outputs.

    They depend only on the timestep, which is fixed, and no output has an adapter for them. They are a third of the
    20 billion weights.
    """
    from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformerBlock

    device: torch.device = transformer.device
    with torch.autocast(device.type, dtype=torch.bfloat16):
        like: Float[Tensor, "0"] = torch.empty(0, device=device, dtype=torch.bfloat16)
        embedding: Float[Tensor, "1 dim"] = transformer.time_text_embed(_timestep(device), like)
        for block in transformer.transformer_blocks:
            assert isinstance(block, QwenImageTransformerBlock)
            block.register_module("img_mod", _Constant(block.img_mod(embedding)))
            block.register_module("txt_mod", _Constant(block.txt_mod(embedding)))
    gc.collect()  # the replaced layers sit in reference cycles and would keep 3.5 GiB


class _UnpackedNf4(torch.nn.Module):
    """A 4-bit layer that unpacks its weights for each product: bitsandbytes' arithmetic, in a form that compiles."""

    def __init__(self, layer: torch.nn.Module) -> None:
        super().__init__()
        self.layer: Any = layer

    @property
    def weight(self) -> Tensor:
        """The 4-bit weights, for :func:`dense_weight`."""
        return self.layer.weight

    @property
    def bias(self) -> Tensor | None:
        return self.layer.bias

    def forward(self, x: Float[Tensor, "*batch in"]) -> Float[Tensor, "*batch out"]:
        bias: Tensor | None = None if self.layer.bias is None else self.layer.bias.to(torch.bfloat16)
        return F.linear(x.to(torch.bfloat16), dense_weight(self.layer), bias)


class AdaptedLinear(torch.nn.Module):
    """A linear layer plus the LoRA adapter that is active."""

    def __init__(self, base: torch.nn.Module, down: torch.nn.Linear, up: torch.nn.Linear) -> None:
        super().__init__()
        self.base: torch.nn.Module = base
        self.down: torch.nn.Linear = down
        self.up: torch.nn.Linear = up

    def forward(self, x: Float[Tensor, "*batch in"]) -> Float[Tensor, "*batch out"]:
        return self.base(x) + self.up(self.down(x))


def dense_weight(layer: Any) -> Float[Tensor, "out in"]:
    """The bfloat16 weights of a linear layer, unpacked if bitsandbytes stores them in 4 bits.

    Raises:
        ValueError: If the layer has 8-bit weights: those are rounded, and mean nothing without their scales.
    """
    weight: Any = layer.weight
    if weight.dtype == torch.float8_e4m3fn:
        raise ValueError("Marigold V2: 8-bit weights cannot be unpacked; load precision='nf4'.")
    quant_state: Any = getattr(weight, "quant_state", None)
    if quant_state is None:
        return weight.to(torch.bfloat16)
    from bitsandbytes.functional import dequantize_4bit

    return dequantize_4bit(weight, quant_state).to(torch.bfloat16)


@torch.no_grad()
def _replace_linears(transformer: QwenImageTransformer2DModel, precision: MarigoldV2Precision) -> None:
    """Put plain modules in the place of PEFT's and bitsandbytes' layers; the LoRA parameters stay the same objects.

    With ``fp8`` the layers of the blocks get 8-bit weights. The three layers around the blocks keep their precision.
    """
    from peft.tuners.lora import LoraLayer
    from trtkit.mxfp8 import Mxfp8Linear

    for name, layer in list(transformer.named_modules()):
        if not isinstance(layer, LoraLayer):
            continue
        base: Any = layer.base_layer
        new_base: torch.nn.Module
        if precision == "fp8" and name.startswith("transformer_blocks."):
            new_base = Mxfp8Linear(dense_weight(base), base.bias)
        elif hasattr(base.weight, "quant_state"):
            new_base = _UnpackedNf4(base)
        else:
            new_base = base
        parent, _, child = name.rpartition(".")
        transformer.get_submodule(parent).register_module(
            child, AdaptedLinear(new_base, down=layer.lora_A["default"], up=layer.lora_B["default"])
        )
    gc.collect()  # PEFT's layers sit in reference cycles


def _flow_step(
    latents: Float[Tensor, "1 c 1 lh lw"],
    transformer: QwenImageTransformer2DModel,
    prompt_embeds: Float[Tensor, "1 n_tokens dim"],
) -> Float[Tensor, "1 c 1 lh lw"]:
    """One step from the photo's latents to the output's latents."""
    half_height: int = latents.shape[3] // 2
    half_width: int = latents.shape[4] // 2
    packed: Float[Tensor, "1 n c4"] = rearrange(latents, "b c 1 (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2).to(torch.bfloat16)
    velocity: Float[Tensor, "1 n c4"] = transformer(
        hidden_states=packed,
        timestep=_timestep(latents.device),
        encoder_hidden_states=prompt_embeds,
        # The prompts have no padding. An all-true mask changes nothing but keeps PyTorch from its fastest attention kernel.
        encoder_hidden_states_mask=None,
        img_shapes=[[(1, half_height, half_width)]],
        return_dict=False,
    )[0]
    unpacked: Float[Tensor, "1 c 1 lh lw"] = rearrange(
        velocity, "b (h w) (c ph pw) -> b c 1 (h ph) (w pw)", h=half_height, w=half_width, ph=2, pw=2
    )
    return latents - unpacked.to(latents.dtype)
