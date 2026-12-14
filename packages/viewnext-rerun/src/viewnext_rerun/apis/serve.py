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
    try:
        from viewnext import multiview as _mv  # pyrefly: ignore[missing-import]

        def _cpu_mv_init(self: Any, model_path: str, lifter: Any, device: str = "cuda") -> None:
            from mapanything.models import MapAnything

            self.model, self.lifter, self.device = MapAnything.from_pretrained(model_path).eval(), lifter, device

        _mv.MultiView.__init__ = _cpu_mv_init
    except Exception:
        pass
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

    return resolve_route(os.environ.get("VIEWNEXT_DIT_ROUTE", "auto"), torch.cuda.get_device_properties(0).total_memory)


def adapt(app: Any, models: Path, route: Route) -> None:
    small_gpu: bool = route != "bf16-resident"
    memory: MemoryManager = MemoryManager(gpu_available_bytes=discrete_gpu_probe())
    ref2va: Path = models / "MiniMax-H3" / "Ref2VA"
    if small_gpu:
        import torch

        memory.register("dit", HostSwap(app.NVS.pipe.dit))
        encode: Callable[[str], Any] = h3_streamed_text_encoder(ref2va, memory)
        app.MULTIVIEW.model.to("cpu")
        torch.cuda.empty_cache()
        for m in ("reconstruct", "reconstruct_posed"):
            setattr(app.MULTIVIEW, m, holding(memory, "dit", on_gpu_while(app.MULTIVIEW.model, getattr(app.MULTIVIEW, m))))
        app._lift_gpu = holding(memory, "dit", app._lift_gpu)
    else:
        adapter: str = Path(app.ADAPTER_FILE).stem
        memory.register("dit", ModuleSwap(app.NVS.pipe.dit, models / "cache" / f"h3-fl2va-dit-{adapter}-merged", device="cuda"))
        encode = h3_text_encoder(ref2va, memory)
    app._embedding = LocalTextEncoder(
        memory=memory, caption=gemma_captioner(models / "gemma-4-E4B-it", memory), encode=encode,
        cache_get=app._cache_get, cache_put=app._cache_put, fallback=(app.EMBEDDINGS["scene"], app.DEFAULT_PROMPT),
        caption_view=app._caption_view, encode_beside_dit=small_gpu,
    )
    for name, label in (("_render_gpu", "render"), ("_window_gpu", "video window")):
        fn: Callable[..., Any] = peak_logged(label, getattr(app, name))
        setattr(app, name, holding(memory, "dit", vae_offloaded_on_error(app.NVS, fn) if small_gpu else fn))
    if route in FAST_ROUTES:
        from viewnext_rerun.runtime.fast_postprocess import install_fast_postprocess

        cfg: FastConfig = FastConfig.from_env(route)  # type: ignore[arg-type]
        hook_vae_decode_profile(app, max_batch=cfg.vae_max_batch, tile_overlap_override=cfg.vae_tile_overlap, image_repeat=cfg.vae_image_repeat, image_frame=cfg.vae_image_frame)
        if cfg.fast_postprocess:
            install_fast_postprocess(app)
        if cfg.step_cache:
            app._render_gpu = with_step_cache(app.NVS.pipe.dit, app._render_gpu, lambda: int(app.DEMO_STEPS))
            app._window_gpu = with_step_cache(app.NVS.pipe.dit, app._window_gpu, lambda: int(app.VIDEO_STEPS))
        if cfg.fast_caption:
            adapt_fast_caption(app, models, memory, keep_gemma_resident=(route not in ("mxfp8", "bf16-fast")), gemma_default="bf16" if route == "bf16-fast" else "nvfp4_1lvl")


def main() -> None:
    import torch
    import uvicorn

    models, data = Path(os.environ.get("VIEWNEXT_MODELS", "data/models")).resolve(), Path(os.environ.get("VIEWNEXT_DATA", "data/outputs")).resolve()
    port: int = int(os.environ.get("VIEWNEXT_PORT", DEFAULT_PORT))
    os.environ.setdefault("H3_ROOT", str(models / "MiniMax-H3"))
    os.environ.setdefault("DEMO_DATA", str(data))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    started: float = time.time()
    pin_torch_hub()
    without_safety_checker(sys.modules)
    route: Route = dit_route()
    print(f"viewnext-rerun: DiT route {route}, attention {install_attention()}", flush=True)
    load_h3_on("cuda") if route == "bf16-resident" else install_placement(route, offload_budget_bytes())
    app: ModuleType = load_space_app(space_dir(), LocalHub(models))
    adapt(app, models, route)
    localize(app.app, device=local_device(torch.cuda.get_device_name(0), route))
    print(f"viewnext-rerun: app loaded in {time.time() - started:.0f} s, startup {app.STARTUP}", flush=True)
    print(f"Running on local URL: http://127.0.0.1:{port}", flush=True)
    uvicorn.run(app.app, host="127.0.0.1", port=port, proxy_headers=True, forwarded_allow_ips="127.0.0.1")


if __name__ == "__main__":
    main()
