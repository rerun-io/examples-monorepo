"""Local Gemma 4 E4B + MiniMax-H3 Ref2VA text encoder."""

import hashlib
import sys
import time
import traceback
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import torch
from diffsynth.core import ModelConfig
from PIL import Image
from trtkit.on_demand import empty_cache

from viewnext_rerun.runtime.memory import GIB, MemoryManager

Embedded: TypeAlias = tuple[torch.Tensor, str]
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()
MAX_CAPTION_VIEWS: int = 4
GEMMA_BYTES: int = 20 * GIB
H3_ENCODER_BYTES: int = 66 * GIB
STREAMED_ENCODER_HOST_BYTES: int = 66 * GIB
STREAMED_ENCODER_GPU_BYTES: int = 6 * GIB
STREAMED_VRAM_LIMIT_GIB: float = 4.0


def cache_key(prompt: str | None, refs_key: str) -> str:
    return f"text:{hashlib.sha256(prompt.encode()).hexdigest()}" if prompt else f"refs:{refs_key}"


@dataclass(slots=True)
class LocalTextEncoder:
    memory: MemoryManager
    caption: Callable[[list[Image.Image]], str]
    encode: Callable[[str], torch.Tensor]
    cache_get: Callable[[str], Embedded | None]
    cache_put: Callable[[str, Embedded], None]
    fallback: Embedded
    caption_view: Callable[[Image.Image], Image.Image]
    encode_beside_dit: bool = False

    def __call__(self, prompt: str | None, images: list[Image.Image], headers: dict[str, str], key: str) -> Embedded:
        del headers
        name = cache_key(prompt, key)
        if (hit := self.cache_get(name)) is not None:
            print(f"caption cache hit ({name[:4]})", flush=True)
            return hit
        if prompt:
            with self._for_encode():
                value: Embedded = (self.encode(prompt), prompt)
        elif (captioned := self._caption_embedding(images[:MAX_CAPTION_VIEWS], name)) is not None:
            value = captioned
        else:
            print("local caption failed: generic scene embedding", flush=True)
            return self.fallback
        self.cache_put(name, value)
        return value

    def _for_encode(self) -> AbstractContextManager[None]:
        return self.memory.resident("dit") if self.encode_beside_dit else self.memory.released("dit")

    def _encode_timed(self, text: str) -> tuple[torch.Tensor, float] | None:
        try:
            t0: float = time.time()
            return self.encode(text), time.time() - t0
        except BeartypeException:
            raise
        except Exception:
            traceback.print_exc()
            return None

    def _caption_embedding(self, images: list[Image.Image], name: str) -> Embedded | None:
        with self.memory.released("dit"):
            try:
                t0: float = time.time()
                text: str = self.caption([self.caption_view(img) for img in images])
                gemma_s: float = time.time() - t0
            except BeartypeException:
                raise
            except Exception:
                traceback.print_exc()
                return None
            encoded: tuple[torch.Tensor, float] | None = None if self.encode_beside_dit else self._encode_timed(text)
        if self.encode_beside_dit:
            with self._for_encode():
                encoded = self._encode_timed(text)
        if encoded is None:
            return None
        emb, encode_s = encoded
        print(f"local caption ({name[:13]}): {len(text.split())} words, Gemma 4 E4B {gemma_s:.1f} s, H3 Ref2VA encode {encode_s:.1f} s, {len(images)} views; {text[:160]!r}", flush=True)
        return emb, text


def gemma_captioner(model_dir: Path, memory: MemoryManager, device: str = "cuda") -> Callable[[list[Image.Image]], str]:
    def caption(images: list[Image.Image]) -> str:
        from inference.captions import write_caption

        memory.require(GEMMA_BYTES, "Gemma 4 E4B", on="gpu" if device.startswith("cuda") else "host")
        return write_caption(images, model=str(model_dir), device=device)

    return caption


def h3_text_encoder(ref2va_root: Path, memory: MemoryManager, device: str = "cuda") -> Callable[[str], torch.Tensor]:
    def encode(text: str) -> torch.Tensor:
        from inference.captions import encode as encode_captions

        memory.require(H3_ENCODER_BYTES, "the H3 text encoder", on="gpu" if device.startswith("cuda") else "host")
        return encode_captions([text], ref2va_root, device=device)[0]

    return encode


def streamed_encoder_config(shards: list[Path], device: str) -> ModelConfig:
    return ModelConfig(path=[str(p) for p in shards], offload_device="cpu", offload_dtype=torch.bfloat16, onload_device="cpu", onload_dtype=torch.bfloat16, preparing_device=device, preparing_dtype=torch.bfloat16, computation_device=device, computation_dtype=torch.bfloat16)


def encode_streamed(texts: list[str], ref2va_root: Path, device: str = "cuda") -> list[torch.Tensor]:
    from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, MiniMaxH3Unit_PromptEmbedder
    from inference.captions import text_encoder_files

    shards, processor = text_encoder_files(ref2va_root)
    pipe = MiniMaxH3Pipeline.from_pretrained(device=device, torch_dtype=torch.bfloat16, vram_limit=STREAMED_VRAM_LIMIT_GIB, model_configs=[streamed_encoder_config(shards, device)], processor_config=ModelConfig(path=str(processor)))
    embedder, out = MiniMaxH3Unit_PromptEmbedder(), []
    try:
        pipe.text_encoder.eval()
        for text in texts:
            with torch.inference_mode():
                emb = embedder.process(pipe, text or " ")["prompt_embeds"].detach().cpu().to(torch.bfloat16)
            out.append((emb[0] if emb.dim() == 3 else emb).contiguous())
        return out
    finally:
        del pipe, embedder
        empty_cache()


def h3_streamed_text_encoder(ref2va_root: Path, memory: MemoryManager, device: str = "cuda") -> Callable[[str], torch.Tensor]:
    def encode(text: str) -> torch.Tensor:
        memory.require(STREAMED_ENCODER_GPU_BYTES, "the streamed H3 text encoder", on="gpu")
        memory.require(STREAMED_ENCODER_HOST_BYTES, "the streamed H3 text encoder's host copy", on="host")
        return encode_streamed([text], ref2va_root, device=device)[0]

    return encode
