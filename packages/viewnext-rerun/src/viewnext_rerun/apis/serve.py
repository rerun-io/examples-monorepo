"""Serve the pinned ViewNeXt Space locally on 127.0.0.1:$VIEWNEXT_PORT."""

import functools
import importlib.util
import os
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import patch

from viewnext_rerun.download import models_dir
from viewnext_rerun.kernels.attention import UPSTREAM_ATTENTION, install_sdpa
from viewnext_rerun.runtime.fast_route import FAST_ROUTES, adapt_fast_caption, caption_dit_swap, hook_vae_decode_profile, with_step_cache
from viewnext_rerun.runtime.hub import LocalHub, pinned_torch_hub_load
from viewnext_rerun.runtime.memory import GIB, HostSwap, MemoryManager, ModuleSwap, discrete_gpu_probe
from viewnext_rerun.runtime.placement import OFFLOAD_BUDGET_BYTES, Route, resolve_route
from viewnext_rerun.runtime.placement import install as install_placement
from viewnext_rerun.runtime.routes import local_device, localize
from viewnext_rerun.runtime.safety import without_safety_checker
from viewnext_rerun.runtime.text_encoder import LocalTextEncoder, gemma_captioner, h3_streamed_text_encoder, h3_text_encoder
from viewnext_rerun.studio import DEFAULT_PORT, space_dir


@dataclass(frozen=True, slots=True)
class ServeConfig:
    """The operator switches, read once at start."""

    route: Route
    """`VIEWNEXT_DIT_ROUTE`: `auto` picks by GPU memory and compute capability."""
    offload_budget_bytes: int = OFFLOAD_BUDGET_BYTES
    """`VIEWNEXT_OFFLOAD_GIB`: the GPU budget for resident DiT blocks on the small-GPU routes."""
    preload_caption: bool = False
    """`VIEWNEXT_PRELOAD_CAPTION=1`: load the fast route's caption models at start, not on the first new photo."""

    @staticmethod
    def from_env(env: Mapping[str, str], gpu_total_bytes: int, gpu_capability: tuple[int, int]) -> "ServeConfig":
        gib: str = env.get("VIEWNEXT_OFFLOAD_GIB", "").strip()
        preload: str = env.get("VIEWNEXT_PRELOAD_CAPTION", "0").strip()
        if preload not in ("0", "1"):
            raise ValueError(f"VIEWNEXT_PRELOAD_CAPTION must be 0 or 1, got {preload!r}")
        return ServeConfig(
            route=resolve_route(env.get("VIEWNEXT_DIT_ROUTE", "auto"), gpu_total_bytes, gpu_capability),
            offload_budget_bytes=round(float(gib) * GIB) if gib else OFFLOAD_BUDGET_BYTES,
            preload_caption=preload == "1",
        )


def pin_torch_hub() -> None:
    import torch.hub

    tree: Path = Path(sys.prefix) / "share" / "dinov2"
    if not (tree / "hubconf.py").is_file():
        raise FileNotFoundError(f"{tree}/hubconf.py is missing: dinov2-src is not installed")
    patch.object(torch.hub, "load", pinned_torch_hub_load({"facebookresearch/dinov2": tree}, torch.hub.load)).start()


def load_h3_on(device: str) -> None:
    from diffsynth.nvs.video import MiniMaxH3VideoNVSPipeline

    nvs_cls: Any = MiniMaxH3VideoNVSPipeline
    orig = nvs_cls.from_pretrained.__func__
    patch.object(nvs_cls, "from_pretrained", classmethod(lambda cls, *a, **kw: orig(cls, *a, **{**kw, "device": device}))).start()


def load_space_app(space: Path, hub: LocalHub) -> Any:
    import huggingface_hub

    patch.object(huggingface_hub, "hf_hub_download", hub.hf_hub_download).start()
    patch.object(huggingface_hub, "snapshot_download", hub.snapshot_download).start()
    sys.path.insert(0, str(space))
    from viewnext import multiview  # pyrefly: ignore[missing-import]

    def cpu_multiview_init(self: Any, model_path: str, lifter: Any, device: str = "cuda") -> None:
        from mapanything.models import MapAnything

        self.model, self.lifter, self.device = MapAnything.from_pretrained(model_path).eval(), lifter, device

    patch.object(multiview.MultiView, "__init__", cpu_multiview_init).start()
    spec = importlib.util.spec_from_file_location("app", space / "app.py")
    assert spec is not None and spec.loader is not None
    module: Any = importlib.util.module_from_spec(spec)
    sys.modules["app"] = module
    spec.loader.exec_module(module)
    return module


def holding(memory: MemoryManager, name: str, function: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with memory.resident(name):
            return function(*args, **kwargs)

    return wrapper


def gpu_entry(memory: MemoryManager, function: Callable[..., Any], *, step_cache_dit: Any | None = None) -> Callable[..., Any]:
    """Run `function` while the DiT is held, with the step cache when `step_cache_dit` is given."""
    # The step cache patches module globals. Outside the lock, two overlapping renders save each other's
    # patches as the originals and leave them installed for good.
    return holding(memory, "dit", function if step_cache_dit is None else with_step_cache(step_cache_dit, function))


def peak_logged(name: str, function: Callable[..., Any]) -> Callable[..., Any]:
    import torch

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        torch.cuda.reset_peak_memory_stats()
        try:
            return function(*args, **kwargs)
        finally:
            reserved, allocated = torch.cuda.max_memory_reserved() / GIB, torch.cuda.max_memory_allocated() / GIB
            print(f"{name}: GPU peak reserved {reserved:.2f} GiB, allocated {allocated:.2f} GiB", flush=True)

    return wrapper


def on_gpu_while(weights: Any, function: Callable[..., Any]) -> Callable[..., Any]:
    import torch

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        weights.to("cuda")
        try:
            return function(*args, **kwargs)
        finally:
            weights.to("cpu")
            torch.cuda.empty_cache()

    return wrapper


def vae_offloaded_on_error(nvs: Any, function: Callable[..., Any]) -> Callable[..., Any]:
    """On an error, send the VAE back to host memory (it has a host copy only on `bf16-offload`)."""
    import torch

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return function(*args, **kwargs)
        except Exception:
            if nvs.placement.vae is not None:
                nvs.placement.vae.offload()
            torch.cuda.empty_cache()
            raise

    return wrapper


def caption_encoder(app: Any, models: Path, memory: MemoryManager, *, streamed: bool) -> LocalTextEncoder:
    """The upstream Gemma captioner and Ref2VA encoder; `streamed` streams Ref2VA beside the DiT."""
    ref2va: Path = models / "MiniMax-H3" / "Ref2VA"
    return LocalTextEncoder(
        memory=memory, caption=gemma_captioner(models / "gemma-4-E4B-it", memory),
        encode=h3_streamed_text_encoder(ref2va, memory) if streamed else h3_text_encoder(ref2va, memory),
        cache_get=app._cache_get, cache_put=app._cache_put, fallback=(app.EMBEDDINGS["scene"], app.DEFAULT_PROMPT),
        caption_view=app._caption_view, encode_beside_dit=streamed,
    )


def hold_multiview_on_cpu(app: Any, memory: MemoryManager) -> None:
    """Keep MapAnything on the CPU and give it the GPU only while it holds the DiT's slot."""
    import torch

    app.MULTIVIEW.model.to("cpu")
    torch.cuda.empty_cache()
    for name in ("reconstruct", "reconstruct_posed"):
        patch.object(app.MULTIVIEW, name, holding(memory, "dit", on_gpu_while(app.MULTIVIEW.model, getattr(app.MULTIVIEW, name)))).start()
    patch.object(app, "_lift_gpu", holding(memory, "dit", app._lift_gpu)).start()


def wrap_gpu_entries(app: Any, memory: MemoryManager, *, offloaded: bool, step_cache_dit: Any | None = None) -> None:
    for name, label in (("_render_gpu", "render"), ("_window_gpu", "video window")):
        function: Callable[..., Any] = peak_logged(label, getattr(app, name))
        if offloaded:
            function = vae_offloaded_on_error(app.NVS, function)
        patch.object(app, name, gpu_entry(memory, function, step_cache_dit=step_cache_dit)).start()


def adapt_resident(app: Any, models: Path) -> None:
    """`bf16-resident`: the merged DiT stays on the GPU and swaps out only from its saved merge."""
    memory: MemoryManager = MemoryManager(gpu_available_bytes=discrete_gpu_probe())
    adapter: str = Path(app.ADAPTER_FILE).stem
    memory.register("dit", ModuleSwap(app.NVS.pipe.dit, models / "cache" / f"h3-fl2va-dit-{adapter}-merged", device="cuda"))
    patch.object(app, "_embedding", caption_encoder(app, models, memory, streamed=False)).start()
    wrap_gpu_entries(app, memory, offloaded=False)


def adapt_offload(app: Any, models: Path) -> None:
    """`bf16-offload`: the upstream kernels with streamed DiT blocks and a host-swapped DiT for captions."""
    memory: MemoryManager = MemoryManager(gpu_available_bytes=discrete_gpu_probe())
    memory.register("dit", HostSwap(app.NVS.pipe.dit))
    hold_multiview_on_cpu(app, memory)
    patch.object(app, "_embedding", caption_encoder(app, models, memory, streamed=True)).start()
    wrap_gpu_entries(app, memory, offloaded=True)


def adapt_fast(app: Any, models: Path, *, preload_caption: bool) -> None:
    """`bf16-fast`: pinned partial DiT swaps, the warm captioner, the step cache and the fast watermark."""
    from viewnext_rerun.runtime.fast_postprocess import install_fast_postprocess

    memory: MemoryManager = MemoryManager(gpu_available_bytes=discrete_gpu_probe())
    memory.register("dit", caption_dit_swap(app.NVS.pipe.dit))
    hold_multiview_on_cpu(app, memory)
    adapt_fast_caption(app, models, memory, preload=preload_caption)
    wrap_gpu_entries(app, memory, offloaded=True, step_cache_dit=app.NVS.pipe.dit)
    hook_vae_decode_profile(app)
    install_fast_postprocess(app)


def main() -> None:
    import torch
    import uvicorn

    models: Path = models_dir().resolve()
    data: Path = Path(os.environ.get("VIEWNEXT_DATA") or "data/outputs").resolve()
    port: int = int(os.environ.get("VIEWNEXT_PORT", DEFAULT_PORT))
    os.environ.setdefault("H3_ROOT", str(models / "MiniMax-H3"))
    os.environ.setdefault("DEMO_DATA", str(data))
    started: float = time.time()
    config: ServeConfig = ServeConfig.from_env(os.environ, torch.cuda.get_device_properties(0).total_memory, torch.cuda.get_device_capability(0))
    pin_torch_hub()
    without_safety_checker(sys.modules)
    # The fast route is measured pixel-exact with the SDPA kernel only; the other routes keep upstream's.
    attention: str = install_sdpa() if config.route in FAST_ROUTES else UPSTREAM_ATTENTION
    print(f"viewnext-rerun: DiT route {config.route}, attention {attention}", flush=True)
    if config.route == "bf16-resident":
        load_h3_on("cuda")
    else:
        install_placement(config.route, config.offload_budget_bytes)
    app: ModuleType = load_space_app(space_dir(), LocalHub(models))
    if config.route == "bf16-resident":
        adapt_resident(app, models)
    elif config.route == "bf16-offload":
        adapt_offload(app, models)
    else:
        adapt_fast(app, models, preload_caption=config.preload_caption)
    localize(app.app, device=local_device(torch.cuda.get_device_name(0), config.route))
    print(f"viewnext-rerun: app loaded in {time.time() - started:.0f} s, startup {app.STARTUP}", flush=True)
    print(f"Running on local URL: http://127.0.0.1:{port}", flush=True)
    uvicorn.run(app.app, host="127.0.0.1", port=port, proxy_headers=True, forwarded_allow_ips="127.0.0.1")


if __name__ == "__main__":
    main()
