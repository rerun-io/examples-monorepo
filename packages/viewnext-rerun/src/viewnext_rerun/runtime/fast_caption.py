"""Warm Gemma 4 E4B captioning and unpinned-streamed / quantized H3 Ref2VA text encoding."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from safetensors.torch import load_file

from viewnext_rerun.kernels.derived_cache import cache_key, load_quantized_dit, save_quantized_dit
from viewnext_rerun.kernels.quant_blackwell import QuantFormat, quantize_linear
from viewnext_rerun.runtime.memory import HostSwap, empty_cache
from viewnext_rerun.runtime.placement import BlockStreamer


def _quantize_module_linears(module: nn.Module, fmt: QuantFormat, *, skip_names: tuple[str, ...] = (), four_over_six: bool = False) -> int:
    replaced = 0
    for name, child in list(module.named_modules()):
        if not isinstance(child, nn.Linear) or any(s in name for s in skip_names) or child.in_features % 32 or child.out_features % 32:
            continue
        p_name, _, attr = name.rpartition(".")
        setattr(module.get_submodule(p_name) if p_name else module, attr, quantize_linear(child, fmt, four_over_six=four_over_six))
        replaced += 1
    return replaced


def load_ref2va_text_layers_only(ref2va_root: Path, *, num_layers: int = 50, embed_only: bool = False) -> tuple[Any, Any]:
    from diffsynth.models.minimax_h3_text_encoder import MiniMaxH3TextEncoder
    from transformers import AutoProcessor

    text_dir = ref2va_root / "text_encoder"
    wm: dict[str, str] = json.loads((text_dir / "model.safetensors.index.json").read_text())["weight_map"]
    prefixes: tuple[str, ...] = ("model.language_model.embed_tokens.",) if embed_only else ("model.language_model.embed_tokens.", *(f"model.language_model.layers.{i}." for i in range(num_layers)))
    shard_to_keys: dict[str, list[str]] = {}
    for k, s in wm.items():
        if k.startswith(prefixes):
            shard_to_keys.setdefault(s, []).append(k)
    encoder = MiniMaxH3TextEncoder(num_retained_layers=num_layers)
    encoder.model.visual = nn.Identity()  # type: ignore[assignment]
    state: dict[str, torch.Tensor] = {}
    for s, keys in sorted(shard_to_keys.items()):
        loaded = load_file(str(text_dir / s), device="cpu")
        for k in keys:
            state[k] = loaded[k].to(torch.bfloat16)
    encoder.load_state_dict(state, strict=False, assign=True)
    return encoder.eval(), AutoProcessor.from_pretrained(str(ref2va_root / "processor"))


class FastRef2VAEncoder:
    """Warm MiniMax-H3 Ref2VA text encoder (~0.3-7.8 s, < 1.5 GiB VRAM) preserving exact BF16 option."""

    def __init__(self, ref2va_root: Path, *, device: str = "cuda", quant_fmt: QuantFormat = "bf16", cache_dir: Path | None = None) -> None:
        self.ref2va_root, self.device, self.quant_fmt, self.cache_dir = ref2va_root, torch.device(device), quant_fmt, cache_dir
        self._encoder: Any = None
        self._processor: Any = None
        self._streamer: Any = None

    def ensure_loaded(self) -> None:
        if self._encoder is not None:
            return
        t0: float = time.perf_counter()
        key: str | None = cache_key(f"ref2va:{self.quant_fmt}", None, {"num_layers": 50, "four_over_six": False}, None) if self.cache_dir and self.quant_fmt != "bf16" else None
        cache_hit: bool = bool(self.cache_dir and key and (self.cache_dir / key / "COMPLETE").is_file())
        encoder, processor = load_ref2va_text_layers_only(self.ref2va_root, num_layers=50, embed_only=cache_hit)
        layers: nn.ModuleList = encoder.model.language_model.layers
        loaded_from_cache: bool = bool(cache_hit and self.cache_dir and key and load_quantized_dit(layers, self.cache_dir, key, "cpu"))
        if not loaded_from_cache:
            if cache_hit:
                encoder, processor = load_ref2va_text_layers_only(self.ref2va_root, num_layers=50, embed_only=False)
                layers = encoder.model.language_model.layers
            if self.quant_fmt != "bf16":
                with torch.no_grad():
                    for layer in layers:
                        layer.to(self.device)
                        _quantize_module_linears(layer, self.quant_fmt, four_over_six=False)
                        layer.to("cpu")
                if self.cache_dir and key:
                    save_quantized_dit(layers, self.cache_dir, key, {"quant_fmt": self.quant_fmt, "num_layers": 50})
        encoder.model.language_model.rotary_emb.to(self.device)
        empty_cache()
        if self.quant_fmt == "bf16":
            dev: torch.device = self.device
            for layer in layers:
                pairs: list[tuple[torch.Tensor, torch.Tensor]] = [*((p, p.data) for p in layer.parameters()), *((b, b.data) for b in layer.buffers())]
                layer.register_forward_pre_hook(lambda _m, _a, ps=pairs: [setattr(o, "data", h.to(dev)) for o, h in ps] and None)  # type: ignore[arg-type]
                layer.register_forward_hook(lambda _m, _a, _o, ps=pairs: [setattr(o, "data", h) for o, h in ps] and None)  # type: ignore[arg-type]
            self._streamer = None
        else:
            self._streamer = BlockStreamer(layers, tuple(range(len(layers))), self.device, slots=2)
        self._encoder, self._processor = encoder, processor
        src: str = "cache" if loaded_from_cache else ("unpinned" if self.quant_fmt == "bf16" else "quantized")
        print(f"fast_caption: Ref2VA ({self.quant_fmt}, {src}, 50 layers) ready in {time.perf_counter() - t0:.1f} s", flush=True)

    @torch.inference_mode()
    def __call__(self, text: str) -> torch.Tensor:
        from diffsynth.models.minimax_h3_text_encoder import presentation_t2va

        self.ensure_loaded()
        assert self._processor is not None and self._encoder is not None
        token_ids, _tags = presentation_t2va(self._processor.tokenizer, text or " ")
        lm = self._encoder.model.language_model
        inputs_embeds: torch.Tensor = lm.embed_tokens(token_ids.unsqueeze(0)).to(device=self.device, dtype=torch.bfloat16)
        seq_len: int = int(inputs_embeds.shape[1])
        pos_ids: torch.Tensor = torch.arange(seq_len, device=self.device, dtype=torch.long).view(1, 1, seq_len).expand(3, 1, seq_len)
        hidden: torch.Tensor = lm(inputs_embeds=inputs_embeds, attention_mask=torch.ones((1, seq_len), device=self.device, dtype=torch.long), position_ids=pos_ids, use_cache=False, output_hidden_states=False, return_dict=True).last_hidden_state[0]
        return hidden.detach().cpu().to(torch.bfloat16).contiguous()


class FastGemmaCaptioner:
    """Warm Gemma 4 E4B captioner: strips unused audio tower and avoids pinned-RAM contention."""

    def __init__(self, model_dir: Path, *, device: str = "cuda", quant_fmt: QuantFormat = "mxfp8", keep_resident: bool = True) -> None:
        self.model_dir, self.device, self.quant_fmt, self.keep_resident = model_dir, torch.device(device), quant_fmt, keep_resident
        self._processor: Any = None
        self._model: Any = None
        self._swap: HostSwap | None = None

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForImageTextToText, AutoProcessor

        t0: float = time.perf_counter()
        self._processor = AutoProcessor.from_pretrained(str(self.model_dir))
        model = AutoModelForImageTextToText.from_pretrained(str(self.model_dir), dtype=torch.bfloat16).eval()
        if (inner := getattr(model, "model", None)) is not None:
            for attr in ("audio_tower", "embed_audio", "audio_projector"):
                if hasattr(inner, attr):
                    setattr(inner, attr, None)
        if self.quant_fmt != "bf16":
            with torch.no_grad():
                for name, child in list(model.named_modules()):
                    if isinstance(child, nn.Linear) and not any(s in name for s in ("lm_head", "embed", "vision", "audio", "multi_modal")) and child.in_features % 32 == 0 and child.out_features % 32 == 0:
                        p_name, _, attr = name.rpartition(".")
                        child.to(self.device)
                        setattr(model.get_submodule(p_name) if p_name else model, attr, quantize_linear(child, self.quant_fmt, four_over_six=False).to("cpu"))
            empty_cache()
        if self.keep_resident:
            free_bytes, _ = torch.cuda.mem_get_info(self.device)
            need = sum(t.numel() * t.element_size() for t in [*model.parameters(), *model.buffers()])
            model.to(self.device) if need + 3 * (2**30) <= free_bytes else setattr(self, "keep_resident", False)
        self._model = model
        if not self.keep_resident:
            self._swap = HostSwap(model, on_device=lambda _t: True, to_host=lambda t: t.detach().to("cpu"), to_device=lambda t: t.to(self.device, non_blocking=True), keep_host_copy=True)
            self._swap.release()
            empty_cache()
        print(f"fast_caption: Gemma 4 E4B ({self.quant_fmt}, resident={self.keep_resident}) ready in {time.perf_counter() - t0:.1f} s", flush=True)

    @torch.inference_mode()
    def __call__(self, images: list[Image.Image], *, attempts: int = 3, max_new_tokens: int = 768) -> str:
        from inference.captions import INSTRUCTION, WORDS, caption_problem, revision_instruction

        self.ensure_loaded()
        if self._swap is not None:
            self._swap.restore()
        try:
            views: list[Image.Image] = [img.convert("RGB").resize((max(1, round(img.size[0] * 384 / min(img.size))), max(1, round(img.size[1] * 384 / min(img.size))))) for img in images]
            conv = [{"role": "user", "content": [*({"type": "image", "image": v} for v in views), {"type": "text", "text": INSTRUCTION.format(**WORDS)}]}]
            caption: str = ""
            for attempt in range(attempts):
                turns = conv if not attempt else conv + [{"role": "assistant", "content": [{"type": "text", "text": caption}]}, {"role": "user", "content": [{"type": "text", "text": revision_instruction(caption)}]}]
                inputs = self._processor.apply_chat_template([turns], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", padding=True, enable_thinking=False).to(self.device, dtype=torch.bfloat16)
                out = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
                caption = " ".join(self._processor.batch_decode(out[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)[0].strip().strip('"').split())
                if caption_problem(caption) is None:
                    break
            return caption
        finally:
            if self._swap is not None:
                self._swap.release()
                empty_cache()
