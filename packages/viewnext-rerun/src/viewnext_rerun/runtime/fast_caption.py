"""Exact BF16 warm Gemma 4 E4B captioner and pinned-host 2-slot async H3 Ref2VA text encoder."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from safetensors import safe_open

from viewnext_rerun.runtime.memory import HostSwap, empty_cache, pinned_host_copy, point_slots, slot_tensor, tensor_slots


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
    """Warm exact-BF16 MiniMax-H3 Ref2VA text encoder (pinned host RAM, ephemeral 2-slot async DMA)."""

    def __init__(self, ref2va_root: Path, *, device: str = "cuda") -> None:
        self.ref2va_root, self.device = ref2va_root, torch.device(device)
        self._lock: threading.Lock = threading.Lock()
        self._encoder: Any = None
        self._processor: Any = None
        self._layout: list[list[tuple[nn.Module, str, bool]]] = []
        self._host: list[list[torch.Tensor]] = []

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
            self._layout, self._host = [], []
            for layer in layers:
                slots = tensor_slots(layer)
                pinned = [slot_tensor(o, n, p).detach().to("cpu").pin_memory() for o, n, p in slots]
                point_slots(slots, pinned)
                self._layout.append(slots)
                self._host.append(pinned)
            self._encoder, self._processor = encoder, processor
            print(f"fast_caption: Ref2VA (bf16, pinned-ephemeral, 50 layers) ready in {time.perf_counter() - t0:.1f} s", flush=True)

    @torch.inference_mode()
    def __call__(self, text: str) -> torch.Tensor:
        from diffsynth.models.minimax_h3_text_encoder import presentation_t2va

        self.ensure_loaded()
        assert self._processor is not None and self._encoder is not None
        token_ids, _tags = presentation_t2va(self._processor.tokenizer, text or " ")
        lm = self._encoder.model.language_model
        layers: nn.ModuleList = lm.layers
        dev, n_layers, n_slots = self.device, len(layers), 2
        bufs = [[torch.empty_like(t, device=dev) for t in self._host[0]] for _ in range(n_slots)]
        ready, free = [torch.cuda.Event() for _ in range(n_slots)], [torch.cuda.Event() for _ in range(n_slots)]
        copy_stream = torch.cuda.Stream(dev)

        def fetch(idx: int) -> None:
            if idx >= n_layers:
                return
            slot = idx % n_slots
            copy_stream.wait_event(free[slot])
            with torch.cuda.stream(copy_stream):
                for tgt, src in zip(bufs[slot], self._host[idx], strict=True):
                    tgt.copy_(src, non_blocking=True)
                ready[slot].record(copy_stream)

        handles: list[Any] = []
        for idx in range(n_layers):
            def _pre(_m: nn.Module, _a: Any, i: int = idx) -> None:
                torch.cuda.current_stream(dev).wait_event(ready[i % n_slots])
                point_slots(self._layout[i], bufs[i % n_slots])

            def _post(_m: nn.Module, _a: Any, _o: Any, i: int = idx) -> None:
                free[i % n_slots].record(torch.cuda.current_stream(dev))
                point_slots(self._layout[i], self._host[i])
                fetch(i + n_slots)

            handles.append(layers[idx].register_forward_pre_hook(_pre))
            handles.append(layers[idx].register_forward_hook(_post))

        try:
            for idx in range(min(n_slots, n_layers)):
                fetch(idx)
            inputs_embeds: torch.Tensor = lm.embed_tokens(token_ids.unsqueeze(0)).to(device=dev, dtype=torch.bfloat16)
            seq_len: int = inputs_embeds.shape[1]
            pos_ids: torch.Tensor = torch.arange(seq_len, device=dev, dtype=torch.long).view(1, 1, seq_len).expand(3, 1, seq_len)
            hidden: torch.Tensor = lm(inputs_embeds=inputs_embeds, attention_mask=torch.ones((1, seq_len), device=dev, dtype=torch.long), position_ids=pos_ids, use_cache=False, output_hidden_states=False, return_dict=True).last_hidden_state[0]
            return hidden.detach().cpu().to(torch.bfloat16).contiguous()
        finally:
            torch.cuda.synchronize(dev)
            for h in handles:
                h.remove()
            for idx in range(n_layers):
                point_slots(self._layout[idx], self._host[idx])
            del bufs, copy_stream, ready, free
            empty_cache()


def keep_per_layer_embeddings_on_cpu(model: nn.Module, device: torch.device) -> set[int]:
    """Keep Gemma 4's 5.25 GiB per-layer token lookup table on CPU; transfer only looked-up rows to `device`."""
    inner: Any = getattr(model, "model", None)
    lm: Any = getattr(inner, "language_model", None) if inner is not None else None
    ple: nn.Module | None = getattr(lm, "embed_tokens_per_layer", None) if lm is not None else None
    if ple is None:
        return set()
    orig_forward = ple.forward

    def _cpu_forward(input_ids: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = orig_forward(input_ids.to("cpu"))
        return out.to(device, non_blocking=True)

    ple.forward = _cpu_forward  # type: ignore[method-assign]
    return {id(m) for m in ple.modules()}


class FastGemmaCaptioner:
    """Warm exact-BF16 Gemma 4 E4B captioner: strips unused audio tower and swaps cleanly to host."""

    def __init__(self, model_dir: Path, *, device: str = "cuda", keep_resident: bool = False) -> None:
        self.model_dir, self.device, self.keep_resident = model_dir, torch.device(device), keep_resident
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
            if (inner := getattr(model, "model", None)) is not None:
                for attr in ("audio_tower", "embed_audio", "audio_projector"):
                    if hasattr(inner, attr):
                        setattr(inner, attr, None)
            if self.keep_resident:
                free_bytes, _ = torch.cuda.mem_get_info(self.device)
                need = sum(t.numel() * t.element_size() for t in [*model.parameters(), *model.buffers()])
                model.to(self.device) if need + 3 * (2**30) <= free_bytes else setattr(self, "keep_resident", False)
            self._model = model
            if not self.keep_resident:
                use_pinned: bool = os.environ.get("VIEWNEXT_PINNED_SWAP", "1") != "0"
                cpu_ple: bool = os.environ.get("VIEWNEXT_GEMMA_CPU_PLE", "1") != "0"
                exclude_owners: set[int] = keep_per_layer_embeddings_on_cpu(model, self.device) if cpu_ple else set()
                to_host = pinned_host_copy if use_pinned else (lambda t: t.detach().to("cpu"))
                self._swap = HostSwap(
                    model,
                    on_device=lambda _t: True,
                    to_host=to_host,
                    to_device=lambda t: t.to(self.device, non_blocking=True),
                    keep_host_copy=True,
                    exclude_owners=exclude_owners,
                    sync_on_restore=use_pinned,
                    pack_pinned=use_pinned,
                )
                self._swap.release()
                empty_cache(collect=False)
            print(f"fast_caption: Gemma 4 E4B (bf16, resident={self.keep_resident}) ready in {time.perf_counter() - t0:.1f} s", flush=True)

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
                empty_cache(collect=False)
