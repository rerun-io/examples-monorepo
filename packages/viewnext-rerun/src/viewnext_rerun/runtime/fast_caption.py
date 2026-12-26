"""Exact BF16 warm Gemma 4 E4B captioner and pinned-host 2-slot async H3 Ref2VA text encoder."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from safetensors import safe_open

from viewnext_rerun.runtime.memory import (
    HostSwap,
    PackedBlockSlabs,
    clear_error_frames,
    empty_cache,
    pack_block_slabs,
    point_slots,
    slot_tensor,
    tensor_slots,
)
from viewnext_rerun.runtime.placement import BlockStreamer


def load_ref2va_text_layers_only(ref2va_root: Path, *, num_layers: int = 50) -> tuple[Any, Any]:
    from accelerate import init_empty_weights
    from diffsynth.models.minimax_h3_text_encoder import MiniMaxH3TextEncoder
    from transformers import AutoProcessor

    text_dir = ref2va_root / "text_encoder"
    wm: dict[str, str] = json.loads((text_dir / "model.safetensors.index.json").read_text())["weight_map"]
    prefixes: tuple[str, ...] = ("model.language_model.embed_tokens.", *(f"model.language_model.layers.{i}." for i in range(num_layers)))
    shard_to_keys: dict[str, list[str]] = {}
    for k, s in wm.items():
        if k.startswith(prefixes):
            shard_to_keys.setdefault(s, []).append(k)
    # Meta-device construction: a real one allocates and randomly initializes ~88 GiB of float32 that the
    # checkpoint then replaces, which was most of the 5-minute cold load.
    with init_empty_weights():
        encoder = MiniMaxH3TextEncoder(num_retained_layers=num_layers)
    encoder.model.visual = nn.Identity()  # type: ignore[assignment]
    state: dict[str, torch.Tensor] = {}
    for s, keys in sorted(shard_to_keys.items()):
        with safe_open(str(text_dir / s), framework="pt", device="cpu") as f:
            for k in keys:
                state[k] = f.get_tensor(k).to(torch.bfloat16)
    encoder.load_state_dict(state, strict=False, assign=True)
    if unloaded := unloaded_parameters(encoder.model.language_model):
        raise RuntimeError(f"Ref2VA checkpoint leaves {len(unloaded)} text parameters without weights, e.g. {unloaded[:3]}")
    return encoder.eval(), AutoProcessor.from_pretrained(str(ref2va_root / "processor"))


def unloaded_parameters(module: nn.Module) -> list[str]:
    """Names of parameters still on the meta device, which have a shape but no data."""
    return [name for name, p in module.named_parameters() if p.is_meta]


class FastRef2VAEncoder:
    """Warm exact-BF16 MiniMax-H3 Ref2VA text encoder: layers in pinned host RAM, streamed through 2 GPU slots per call."""

    def __init__(self, ref2va_root: Path, *, device: str = "cuda") -> None:
        self.ref2va_root, self.device = ref2va_root, torch.device(device)
        self._lock: threading.Lock = threading.Lock()
        self._encoder: Any = None
        self._processor: Any = None
        self._host: PackedBlockSlabs | None = None

    def ensure_loaded(self) -> None:
        if self._encoder is not None:
            return
        with self._lock:
            if self._encoder is not None:
                return
            t0: float = time.perf_counter()
            print("fast_caption: loading Ref2VA (bf16, 50 layers) on first uncached caption...", flush=True)
            encoder, processor = load_ref2va_text_layers_only(self.ref2va_root, num_layers=50)
            layers: nn.ModuleList = encoder.model.language_model.layers
            encoder.model.language_model.rotary_emb.to(self.device)
            empty_cache()
            layouts = [tensor_slots(layer) for layer in layers]
            raw_layers: list[list[torch.Tensor]] = [
                [slot_tensor(o, n, is_p) for o, n, is_p in layout] for layout in layouts
            ]
            packed: PackedBlockSlabs = pack_block_slabs(raw_layers)
            for layout, views in zip(layouts, packed.views, strict=True):
                point_slots(layout, views)
            self._host = packed
            self._encoder, self._processor = encoder, processor
            print(f"fast_caption: Ref2VA (bf16, pinned-slab, 50 layers) ready in {time.perf_counter() - t0:.1f} s", flush=True)

    @torch.inference_mode()
    def __call__(self, text: str) -> torch.Tensor:
        from diffsynth.models.minimax_h3_text_encoder import presentation_t2va

        self.ensure_loaded()
        assert self._processor is not None and self._encoder is not None
        token_ids, _tags = presentation_t2va(self._processor.tokenizer, text or " ")
        lm = self._encoder.model.language_model
        dev: torch.device = self.device
        streamer: BlockStreamer = BlockStreamer(lm.layers, tuple(range(len(lm.layers))), dev, host=self._host, wrap=False)
        try:
            inputs_embeds: torch.Tensor = lm.embed_tokens(token_ids.unsqueeze(0)).to(device=dev, dtype=torch.bfloat16)
            seq_len: int = inputs_embeds.shape[1]
            pos_ids: torch.Tensor = torch.arange(seq_len, device=dev, dtype=torch.long).view(1, 1, seq_len).expand(3, 1, seq_len)
            mask: torch.Tensor = torch.ones((1, seq_len), device=dev, dtype=torch.long)
            out = lm(inputs_embeds=inputs_embeds, attention_mask=mask, position_ids=pos_ids, use_cache=False, output_hidden_states=False, return_dict=True)
            hidden: torch.Tensor = out.last_hidden_state[0]
            return hidden.detach().cpu().to(torch.bfloat16).contiguous()
        finally:
            streamer.close()
            del streamer
            empty_cache()


def keep_per_layer_embeddings_on_cpu(model: nn.Module, device: torch.device) -> nn.Module:
    """Make Gemma 4's 5.25 GiB per-layer token table look its rows up on the CPU and send only those to `device`.

    Returns the table module, for the caller to keep out of the GPU swap. A model without the table raises:
    the DiT release is sized for a Gemma that leaves it on the host.
    """
    table: nn.Module = model.get_submodule("model.language_model.embed_tokens_per_layer")
    lookup = table.forward

    def lookup_on_cpu(input_ids: torch.Tensor) -> torch.Tensor:
        return lookup(input_ids.to("cpu")).to(device)

    table.forward = lookup_on_cpu  # type: ignore[method-assign]
    return table


def quantize_gemma_mxfp8(model: nn.Module, device: torch.device) -> int:
    """Quantize 32-aligned linears in Gemma's language layers to MXFP8, leaving embeddings, vision tower, and lm_head in BF16.

    Quantization runs per-linear on `device` and returns the quantized weight to CPU so Gemma stays under ~6.1 GiB VRAM
    (-3.4 GiB vs BF16) without a load-time spike. Returns the number of linears quantized.
    """
    from trtkit.mxfp8 import Mxfp8Linear

    layers: nn.Module = model.get_submodule("model.language_model.layers")
    count: int = 0
    with torch.no_grad():
        try:
            for parent in layers.modules():
                for child_name, child in list(parent.named_children()):
                    if isinstance(child, nn.Linear) and child.in_features % 32 == 0 and child.out_features % 32 == 0:
                        w_dev: torch.Tensor = child.weight.detach().to(device)
                        b_dev: torch.Tensor | None = None if child.bias is None else child.bias.detach().to(device)
                        q_lin: Mxfp8Linear = Mxfp8Linear(w_dev, b_dev).to("cpu")
                        del w_dev, b_dev
                        setattr(parent, child_name, q_lin)
                        count += 1
        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return count


class FastGemmaCaptioner:
    """Warm Gemma 4 E4B captioner: no audio tower, per-layer table on CPU, optional MXFP8 language layers, pinned swap between captions."""

    def __init__(self, model_dir: Path, *, device: str = "cuda", quantize_mxfp8: bool = False) -> None:
        self.model_dir, self.device = model_dir, torch.device(device)
        self.quantize_mxfp8: bool = quantize_mxfp8
        self._lock: threading.Lock = threading.Lock()
        self._processor: Any = None
        self._model: Any = None
        self._swap: HostSwap | None = None

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            from transformers import AutoModelForImageTextToText, AutoProcessor

            t0: float = time.perf_counter()
            self._processor = AutoProcessor.from_pretrained(str(self.model_dir))
            model = AutoModelForImageTextToText.from_pretrained(str(self.model_dir), dtype=torch.bfloat16).eval()
            for attr in ("audio_tower", "embed_audio", "audio_projector"):
                setattr(model.model, attr, None)
            q_count: int = quantize_gemma_mxfp8(model, self.device) if self.quantize_mxfp8 else 0
            table: nn.Module = keep_per_layer_embeddings_on_cpu(model, self.device)
            swap: HostSwap = HostSwap(
                model, on_device=lambda _t: True, to_device=lambda t: t.to(self.device, non_blocking=True),
                keep_host_copy=True, exclude=(table,), pack_pinned=True,
            )
            swap.release()
            # Assigned last: a first release that fails (it pins about 9 GiB) leaves the captioner unloaded, so the next call tries again.
            self._swap, self._model = swap, model
            fmt: str = f"mxfp8 {q_count} linears" if q_count else "bf16"
            print(f"fast_caption: Gemma 4 E4B ({fmt}) ready in {time.perf_counter() - t0:.1f} s", flush=True)

    @torch.inference_mode()
    def __call__(self, images: list[Image.Image], *, attempts: int = 3, max_new_tokens: int = 768) -> str:
        from inference.captions import INSTRUCTION, WORDS, caption_problem, revision_instruction

        self.ensure_loaded()
        assert self._swap is not None
        restored: bool = False
        try:
            self._swap.restore()
            restored = True
            views: list[Image.Image] = [img.convert("RGB").resize(_short_side(img.size, 384)) for img in images]
            conv = [{"role": "user", "content": [*({"type": "image", "image": v} for v in views), {"type": "text", "text": INSTRUCTION.format(**WORDS)}]}]
            caption: str = ""
            for attempt in range(attempts):
                revision = [
                    {"role": "assistant", "content": [{"type": "text", "text": caption}]},
                    {"role": "user", "content": [{"type": "text", "text": revision_instruction(caption)}]},
                ]
                turns = conv if not attempt else conv + revision
                inputs = self._processor.apply_chat_template(
                    [turns], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", padding=True, enable_thinking=False,
                ).to(self.device, dtype=torch.bfloat16)
                out = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
                decoded: str = self._processor.batch_decode(out[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)[0]
                caption = " ".join(decoded.strip().strip('"').split())
                if caption_problem(caption) is None:
                    break
            return caption
        except Exception as error:
            clear_error_frames(error)
            raise
        finally:
            if restored:
                self._swap.release()
            else:
                empty_cache(collect=False)


def _short_side(size: tuple[int, int], short: int) -> tuple[int, int]:
    """`size` scaled so its short side is `short` pixels."""
    return max(1, round(size[0] * short / min(size))), max(1, round(size[1] * short / min(size)))
