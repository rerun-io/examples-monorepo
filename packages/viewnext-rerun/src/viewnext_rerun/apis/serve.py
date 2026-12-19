"""Serve the pinned ViewNeXt Space locally on 127.0.0.1:$VIEWNEXT_PORT."""

import functools
import importlib.util
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

from viewnext_rerun.download import models_dir
from viewnext_rerun.kernels.attention import install as install_attention
from viewnext_rerun.runtime.fast_route import FAST_ROUTES, FastConfig, adapt_fast_caption, hook_vae_decode_profile, with_step_cache
from viewnext_rerun.runtime.hub import LocalHub, pinned_torch_hub_load
from viewnext_rerun.runtime.memory import GIB, HostSwap, MemoryManager, ModuleSwap, discrete_gpu_probe
from viewnext_rerun.runtime.placement import OFFLOAD_BUDGET_BYTES, Route, resolve_route
from viewnext_rerun.runtime.placement import install as install_placement
from viewnext_rerun.runtime.routes import local_device, localize
from viewnext_rerun.runtime.safety import without_safety_checker
from viewnext_rerun.runtime.text_encoder import LocalTextEncoder, gemma_captioner, h3_streamed_text_encoder, h3_text_encoder
from viewnext_rerun.studio import DEFAULT_PORT, space_dir


def pin_torch_hub() -> None:
    import torch.hub

    tree: Path = Path(sys.prefix) / "share" / "dinov2"
    if not (tree / "hubconf.py").is_file():
        raise FileNotFoundError(f"{tree}/hubconf.py is missing: dinov2-src is not installed")
    torch.hub.load = pinned_torch_hub_load({"facebookresearch/dinov2": tree}, torch.hub.load)


def load_h3_on(device: str) -> None:
    from diffsynth.nvs.video import MiniMaxH3VideoNVSPipeline

    nvs_cls: Any = MiniMaxH3VideoNVSPipeline
    orig = nvs_cls.from_pretrained.__func__
    nvs_cls.from_pretrained = classmethod(lambda cls, *a, **kw: orig(cls, *a, **{**kw, "device": device}))


def load_space_app(space: Path, hub: LocalHub) -> Any:
    import huggingface_hub

    hf: Any = huggingface_hub
    hf.hf_hub_download, hf.snapshot_download = hub.hf_hub_download, hub.snapshot_download
    sys.path.insert(0, str(space))
    from viewnext import multiview as _mv  # pyrefly: ignore[missing-import]

    def _cpu_mv_init(self: Any, model_path: str, lifter: Any, device: str = "cuda") -> None:
        from mapanything.models import MapAnything

        self.model, self.lifter, self.device = MapAnything.from_pretrained(model_path).eval(), lifter, device

    _mv.MultiView.__init__ = _cpu_mv_init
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
            print(f"{name}: GPU peak reserved {torch.cuda.max_memory_reserved() / GIB:.2f} GiB, allocated {torch.cuda.max_memory_allocated() / GIB:.2f} GiB", flush=True)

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
    import torch

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return function(*args, **kwargs)
        except Exception:
            if hasattr(nvs, "placement") and nvs.placement.vae is not None:
                nvs.placement.vae.offload()
            elif hasattr(nvs, "pipe"):
                nvs.pipe.load_models_to_device([])
            torch.cuda.empty_cache()
            raise

    return wrapper


def offload_budget_bytes() -> int:
    gib: str | None = os.environ.get("VIEWNEXT_OFFLOAD_GIB")
    return round(float(gib) * GIB) if gib else OFFLOAD_BUDGET_BYTES


def dit_route() -> Route:
    import torch

    return resolve_route(os.environ.get("VIEWNEXT_DIT_ROUTE", "auto"), torch.cuda.get_device_properties(0).total_memory, torch.cuda.get_device_capability(0))


def adapt(app: Any, models: Path, route: Route) -> None:
    small_gpu: bool = route != "bf16-resident"
    cfg: FastConfig | None = FastConfig.from_env(route) if route in FAST_ROUTES else None
    memory: MemoryManager = MemoryManager(gpu_available_bytes=discrete_gpu_probe())
    ref2va: Path = models / "MiniMax-H3" / "Ref2VA"
    if small_gpu:
        import torch

        memory.register("dit", HostSwap(app.NVS.pipe.dit))
        app.MULTIVIEW.model.to("cpu")
        torch.cuda.empty_cache()
        for m in ("reconstruct", "reconstruct_posed"):
            setattr(app.MULTIVIEW, m, holding(memory, "dit", on_gpu_while(app.MULTIVIEW.model, getattr(app.MULTIVIEW, m))))
        app._lift_gpu = holding(memory, "dit", app._lift_gpu)
    else:
        adapter: str = Path(app.ADAPTER_FILE).stem
        memory.register("dit", ModuleSwap(app.NVS.pipe.dit, models / "cache" / f"h3-fl2va-dit-{adapter}-merged", device="cuda"))
    if cfg is not None and cfg.fast_caption:
        adapt_fast_caption(app, models, memory, cfg)
    else:
        encode: Callable[[str], Any] = h3_streamed_text_encoder(ref2va, memory) if small_gpu else h3_text_encoder(ref2va, memory)
        app._embedding = LocalTextEncoder(
            memory=memory, caption=gemma_captioner(models / "gemma-4-E4B-it", memory), encode=encode,
            cache_get=app._cache_get, cache_put=app._cache_put, fallback=(app.EMBEDDINGS["scene"], app.DEFAULT_PROMPT),
            caption_view=app._caption_view, encode_beside_dit=small_gpu,
        )
    cached_dit: Any | None = app.NVS.pipe.dit if cfg is not None and cfg.step_cache else None
    for name, label in (("_render_gpu", "render"), ("_window_gpu", "video window")):
        fn: Callable[..., Any] = peak_logged(label, getattr(app, name))
        setattr(app, name, gpu_entry(memory, vae_offloaded_on_error(app.NVS, fn) if small_gpu else fn, step_cache_dit=cached_dit))
    if cfg is not None:
        from viewnext_rerun.runtime.fast_postprocess import install_fast_postprocess

        hook_vae_decode_profile(app)
        if cfg.fast_postprocess:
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
    pin_torch_hub()
    without_safety_checker(sys.modules)
    route: Route = dit_route()
    # The fast route is measured pixel-exact with the SDPA kernel only; the other routes keep upstream's.
    print(f"viewnext-rerun: DiT route {route}, attention {install_attention('sdpa' if route in FAST_ROUTES else None)}", flush=True)
    if route == "bf16-resident":
        load_h3_on("cuda")
    else:
        install_placement(route, offload_budget_bytes())
    app: ModuleType = load_space_app(space_dir(), LocalHub(models))
    adapt(app, models, route)
    localize(app.app, device=local_device(torch.cuda.get_device_name(0), route))
    print(f"viewnext-rerun: app loaded in {time.time() - started:.0f} s, startup {app.STARTUP}", flush=True)
    print(f"Running on local URL: http://127.0.0.1:{port}", flush=True)
    uvicorn.run(app.app, host="127.0.0.1", port=port, proxy_headers=True, forwarded_allow_ips="127.0.0.1")


if __name__ == "__main__":
    main()
