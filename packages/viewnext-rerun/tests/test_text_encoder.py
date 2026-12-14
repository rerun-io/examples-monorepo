"""The local text encoder that replaces the Space's private encoder Space (`_embedding` in app.py)."""

import pytest
import torch
from PIL import Image

from viewnext_rerun.runtime.memory import MemoryManager
from viewnext_rerun.runtime.text_encoder import Embedded, LocalTextEncoder, cache_key


class Recorder:
    def __init__(self, log: list[str]) -> None:
        self.log = log

    def release(self) -> None:
        self.log.append("release dit")

    def restore(self) -> None:
        self.log.append("restore dit")


def make_encoder(log: list[str], cache: dict[str, Embedded], fail_caption: bool = False, encode_beside_dit: bool = False) -> LocalTextEncoder:
    memory = MemoryManager(available_bytes=lambda: 200 * 2**30)
    memory.register("dit", Recorder(log))

    def caption(images: list[Image.Image]) -> str:
        log.append(f"caption {len(images)} views {images[0].size}")
        if fail_caption:
            raise RuntimeError("Gemma failed")
        return "A sunny courtyard."

    def encode(text: str) -> torch.Tensor:
        log.append(f"encode {text!r}")
        return torch.ones(3, 5120, dtype=torch.bfloat16)

    return LocalTextEncoder(memory=memory, caption=caption, encode=encode, cache_get=cache.get,
                            cache_put=cache.__setitem__, fallback=(torch.zeros(8, 5120), "A photo of a real-world scene."),
                            caption_view=lambda image: image.resize((384, 384)), encode_beside_dit=encode_beside_dit)


def test_cache_keys_match_the_space() -> None:
    assert cache_key("hello", "unused") == "text:2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    assert cache_key(None, "b2d84269") == "refs:b2d84269"


def test_a_template_caption_hits_the_cache_without_loading_anything() -> None:
    log: list[str] = []
    template: Embedded = (torch.full((4, 5120), 2.0), "A courtyard in Athens.")
    encoder = make_encoder(log, {"refs:b2d84269": template})
    assert encoder(None, [Image.new("RGB", (768, 536))], {}, "b2d84269") is template
    assert log == []


def test_new_photos_free_the_dit_then_caption_and_encode_then_cache() -> None:
    log: list[str] = []
    cache: dict[str, Embedded] = {}
    encoder = make_encoder(log, cache)
    images = [Image.new("RGB", (800, 600)) for _ in range(6)]
    embedding, text = encoder(None, images, {}, "abc")
    assert text == "A sunny courtyard."
    assert embedding.shape == (3, 5120)
    assert log == ["release dit", "caption 4 views (384, 384)", "encode 'A sunny courtyard.'", "restore dit"]
    assert cache["refs:abc"][1] == "A sunny courtyard."


def test_a_failed_caption_falls_back_to_the_generic_scene_and_is_not_cached() -> None:
    log: list[str] = []
    cache: dict[str, Embedded] = {}
    encoder = make_encoder(log, cache, fail_caption=True)
    embedding, text = encoder(None, [Image.new("RGB", (800, 600))], {}, "abc")
    assert text == "A photo of a real-world scene."
    assert embedding.shape == (8, 5120)
    assert cache == {}
    assert log[-1] == "restore dit"


def test_a_written_prompt_is_encoded_as_is() -> None:
    log: list[str] = []
    cache: dict[str, Embedded] = {}
    encoder = make_encoder(log, cache)
    _, text = encoder("A red door.", [Image.new("RGB", (800, 600))], {}, "abc")
    assert text == "A red door."
    assert log == ["release dit", "encode 'A red door.'", "restore dit"]
    assert list(cache) == [cache_key("A red door.", "abc")]


def test_a_failed_prompt_encode_fails_the_render() -> None:
    log: list[str] = []
    encoder = make_encoder(log, {})
    encoder.encode = lambda text: (_ for _ in ()).throw(MemoryError("no room"))
    with pytest.raises(MemoryError):
        encoder("A red door.", [Image.new("RGB", (800, 600))], {}, "abc")
    assert log == ["release dit", "restore dit"]


def test_a_local_caption_leaves_a_log_line_naming_its_key_and_length(capsys: pytest.CaptureFixture[str]) -> None:
    encoder = make_encoder([], {})
    encoder(None, [Image.new("RGB", (800, 600))], {}, "abcdef0123")
    out = capsys.readouterr().out
    assert "local caption (refs:abcdef01): 3 words" in out
    assert "Gemma 4 E4B" in out and "H3 Ref2VA" in out


def test_a_failed_caption_says_it_fell_back(capsys: pytest.CaptureFixture[str]) -> None:
    encoder = make_encoder([], {}, fail_caption=True)
    encoder(None, [Image.new("RGB", (800, 600))], {}, "abc")
    assert "local caption failed: generic scene embedding" in capsys.readouterr().out


def test_streamed_encoder_config_keeps_weights_off_the_gpu_and_computes_on_it(tmp_path) -> None:
    from viewnext_rerun.runtime.text_encoder import streamed_encoder_config

    config = streamed_encoder_config([tmp_path / "model-00001.safetensors"], device="cuda")
    assert config.path == [str(tmp_path / "model-00001.safetensors")]
    assert config.offload_device == "cpu" and config.onload_device == "cpu" and config.offload_dtype == torch.bfloat16
    assert config.computation_device == "cuda" and config.computation_dtype == torch.bfloat16


def test_a_streamed_encoder_runs_beside_the_restored_dit() -> None:
    log: list[str] = []
    cache: dict[str, Embedded] = {}
    encoder = make_encoder(log, cache, encode_beside_dit=True)
    images = [Image.new("RGB", (800, 600))]
    encoder(None, images, {}, "abc")
    assert log == ["release dit", "caption 1 views (384, 384)", "restore dit", "encode 'A sunny courtyard.'"]


def test_a_written_prompt_beside_the_dit_does_not_release_it() -> None:
    log: list[str] = []
    encoder = make_encoder(log, {}, encode_beside_dit=True)
    encoder("A red door.", [], {}, "abc")
    assert log == ["encode 'A red door.'"]


def _lock_taken_elsewhere(memory: MemoryManager) -> bool:
    """Whether another thread is kept out of the memory lock right now."""
    import threading

    got: list[bool] = []

    def probe() -> None:
        acquired: bool = memory._lock.acquire(timeout=0)
        if acquired:
            memory._lock.release()
        got.append(acquired)

    thread = threading.Thread(target=probe)
    thread.start()
    thread.join()
    return not got[0]


@pytest.mark.parametrize("prompt", [None, "A written prompt."])
def test_an_encode_beside_the_dit_holds_the_memory_lock(prompt: str | None) -> None:
    memory = MemoryManager(available_bytes=lambda: 200 * 2**30)
    memory.register("dit", Recorder([]))
    held: list[bool] = []

    def encode(text: str) -> torch.Tensor:
        held.append(_lock_taken_elsewhere(memory))
        return torch.ones(3, 5120, dtype=torch.bfloat16)

    encoder = LocalTextEncoder(memory=memory, caption=lambda images: "A sunny courtyard.", encode=encode, cache_get=lambda key: None,
                               cache_put=lambda key, value: None, fallback=(torch.zeros(8, 5120), "fallback"),
                               caption_view=lambda image: image, encode_beside_dit=True)
    encoder(prompt, [Image.new("RGB", (800, 600))], {}, "abc")
    assert held == [True]   # a render or a MapAnything lift in another thread waits for the encode


def test_a_failed_dit_restore_is_raised_not_hidden_as_a_caption_fallback() -> None:
    class BrokenRestore(Recorder):
        def restore(self) -> None:
            raise OSError("snapshot unreadable")

    memory = MemoryManager(available_bytes=lambda: 200 * 2**30)
    memory.register("dit", BrokenRestore([]))
    encoder = LocalTextEncoder(memory=memory, caption=lambda images: "A sunny courtyard.", encode=lambda text: torch.ones(3, 5120),
                               cache_get=lambda key: None, cache_put=lambda key, value: None,
                               fallback=(torch.zeros(8, 5120), "fallback"), caption_view=lambda image: image)
    with pytest.raises(OSError, match="snapshot unreadable"):
        encoder(None, [Image.new("RGB", (800, 600))], {}, "abc")


def test_the_caption_log_times_gemma_and_the_encode_separately(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    import viewnext_rerun.runtime.text_encoder as module

    clock = iter([0.0, 10.0, 40.0, 43.0])   # caption start, caption end; encode start (after a slow restore), end
    monkeypatch.setattr(module.time, "time", lambda: next(clock))
    encoder = make_encoder([], {}, encode_beside_dit=True)
    encoder(None, [Image.new("RGB", (800, 600))], {}, "abc")
    assert "Gemma 4 E4B 10.0 s, H3 Ref2VA encode 3.0 s" in capsys.readouterr().out
