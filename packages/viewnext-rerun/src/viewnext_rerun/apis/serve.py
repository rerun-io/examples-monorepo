"""Serve the pinned ViewNeXt Space locally on 127.0.0.1:$VIEWNEXT_PORT."""

import functools
import importlib.util
import os
import sys
import time
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

from monopriors.models.multiview.multiview_model import MultiviewPred
from monopriors.models.multiview.multiview_predictor import (
    BACKENDS,
    BackendUnavailableError,
    KnownCameras,
    MultiviewModelName,
    MultiviewPredictor,
    MultiviewPredictorConfig,
    is_multiview_model_name,
)
from starlette.routing import BaseRoute
from trtkit.on_demand import HostSwap, empty_cache
from trtkit.streaming import disable_huge_pages

from viewnext_rerun.download import models_dir
from viewnext_rerun.kernels.attention import UPSTREAM_ATTENTION, install_sdpa
from viewnext_rerun.runtime.examples import example_routes
from viewnext_rerun.runtime.fast_route import FAST_ROUTES, adapt_fast_caption, caption_dit_swap, hook_vae_decode_profile, with_step_cache
from viewnext_rerun.runtime.geometry import GeometryModels, LoadedGeometry, OfferedModel, install_geometry_routes
from viewnext_rerun.runtime.hub import LocalHub
from viewnext_rerun.runtime.memory import (
    GIB,
    MemoryManager,
    ModuleSwap,
    discrete_gpu_probe,
)
from viewnext_rerun.runtime.multiview import Photo, StudioMultiView
from viewnext_rerun.runtime.placement import LOW_VRAM_ROUTES, MXFP8_DIT_AND_CAPTION_ROUTES, OFFLOAD_BUDGET_BYTES, Route, resolve_route
from viewnext_rerun.runtime.placement import install as install_placement
from viewnext_rerun.runtime.routes import local_device, localize, smooth_seam_route
from viewnext_rerun.runtime.safety import without_safety_checker
from viewnext_rerun.runtime.text_encoder import LocalTextEncoder, gemma_captioner, h3_streamed_text_encoder, h3_text_encoder
from viewnext_rerun.studio import DEFAULT_PORT, GEOMETRY_MODELS, space_dir

DEFAULT_GEOMETRY: MultiviewModelName = MultiviewPredictorConfig().model_name
"""The studio's default for several photos is monopriors' own."""


@dataclass(frozen=True, slots=True)
class ServeConfig:
    """The operator switches, read once at start."""

    route: Route
    """`VIEWNEXT_DIT_ROUTE`: `auto` picks by GPU memory and compute capability."""
    offload_budget_bytes: int = OFFLOAD_BUDGET_BYTES
    """`VIEWNEXT_OFFLOAD_GIB`: the GPU budget for resident DiT blocks on the small-GPU routes."""
    preload_caption: bool = False
    """`VIEWNEXT_PRELOAD_CAPTION=1`: load the fast route's caption models at start, not on the first new photo."""
    geometry: str = DEFAULT_GEOMETRY
    """`VIEWNEXT_GEOMETRY`: the model for several photos when a request names none."""
    examples: Path | None = None
    """`VIEWNEXT_EXAMPLES`: a folder with your own scenes for the example picker; unset or empty adds none."""

    @staticmethod
    def from_env(env: Mapping[str, str], gpu_total_bytes: int, gpu_capability: tuple[int, int]) -> "ServeConfig":
        gib: str = env.get("VIEWNEXT_OFFLOAD_GIB", "").strip()
        preload: str = env.get("VIEWNEXT_PRELOAD_CAPTION", "0").strip()
        if preload not in ("0", "1"):
            raise ValueError(f"VIEWNEXT_PRELOAD_CAPTION must be 0 or 1, got {preload!r}")
        geometry: str = env.get("VIEWNEXT_GEOMETRY", "").strip() or DEFAULT_GEOMETRY
        if geometry not in GEOMETRY_MODELS:
            raise ValueError(f"VIEWNEXT_GEOMETRY must be one of {', '.join(GEOMETRY_MODELS)}, got {geometry!r}")
        route: Route = resolve_route(env.get("VIEWNEXT_DIT_ROUTE", "auto"), gpu_total_bytes, gpu_capability)
        default_budget: int = 0 if route in LOW_VRAM_ROUTES else OFFLOAD_BUDGET_BYTES
        return ServeConfig(
            route=route,
            offload_budget_bytes=round(float(gib) * GIB) if gib else default_budget,
            preload_caption=preload == "1",
            geometry=geometry,
            examples=Path(examples) if (examples := env.get("VIEWNEXT_EXAMPLES", "").strip()) else None,
        )


def load_h3_on(device: str) -> None:
    from diffsynth.nvs.video import MiniMaxH3VideoNVSPipeline

    nvs_cls: Any = MiniMaxH3VideoNVSPipeline
    orig = nvs_cls.from_pretrained.__func__
    patch.object(nvs_cls, "from_pretrained", classmethod(lambda cls, *a, **kw: orig(cls, *a, **{**kw, "device": device}))).start()


def load_space_app(space: Path, models: Path) -> Any:
    """Import the Space's `app.py`, with its weights from `models` and without its own multi-view model.

    `app.py` keeps the patched download functions it imports; monopriors, which loads later, gets the real ones.
    """
    import huggingface_hub

    hub: LocalHub = LocalHub(models)
    sys.path.insert(0, str(space))
    from viewnext import multiview  # pyrefly: ignore[missing-import]

    spec = importlib.util.spec_from_file_location("app", space / "app.py")
    assert spec is not None and spec.loader is not None
    module: Any = importlib.util.module_from_spec(spec)
    sys.modules["app"] = module
    with (
        patch.object(huggingface_hub, "hf_hub_download", hub.hf_hub_download),
        patch.object(huggingface_hub, "snapshot_download", hub.snapshot_download),
        # `install_geometry` replaces the two routes that would use it.
        patch.object(multiview, "MultiView", lambda *_: None),
    ):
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


def vae_offloaded_on_error(nvs: Any, function: Callable[..., Any], *, release_streamer_after: bool = False) -> Callable[..., Any]:
    """On an error, send the VAE back to host memory; in low-VRAM mode also release stream slots and cache after every call."""
    import torch

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return function(*args, **kwargs)
        except Exception:
            if nvs.placement.offload_vae is not None:
                nvs.placement.offload_vae()
            torch.cuda.empty_cache()
            raise
        finally:
            if release_streamer_after:
                if nvs.placement.streamer is not None:
                    nvs.placement.streamer.release_buffers()
                torch.cuda.empty_cache()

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


def offered_model(name: MultiviewModelName, lifter: Any, memory: MemoryManager, *, parked: bool) -> OfferedModel:
    """Load one of monopriors' multi-view models for the studio's jobs, or say why it cannot be loaded.

    Args:
        name: The model.
        lifter: The Space's MoGe-2 lifter.
        memory: The manager that holds the DiT; every run of the model is a visit to the GPU in the DiT's turn.
        parked: Whether the model waits on the CPU between its runs.
    """
    backend = BACKENDS[name]
    try:
        # The service runs offline (HF_HUB_OFFLINE); the start tasks fill the caches.
        predictor: MultiviewPredictor = MultiviewPredictor(MultiviewPredictorConfig(model_name=name, local_files_only=True))
    except BackendUnavailableError as error:
        # A gated checkpoint is a per-user download. Without it the rest of the studio still works.
        print(f"viewnext-rerun: {backend.label} is off: {error.reason}", flush=True)
        return OfferedModel(backend.label, error.reason)
    if parked:
        predictor.to("cpu")
        empty_cache()

    def run(photos: list[Photo], known: KnownCameras | None) -> list[MultiviewPred]:
        return predictor(photos, known_cameras=known)

    # The peak is logged inside the turn: outside, a waiting request would reset the peak of the render it waits for.
    measured: Callable[..., list[MultiviewPred]] = peak_logged(backend.label, run)

    def predict(photos: list[Photo], known: KnownCameras | None) -> list[MultiviewPred]:
        with memory.visiting(backend.label, predictor if parked else None, backend.gpu_bytes(len(photos))):
            return measured(photos, known)

    views: StudioMultiView = StudioMultiView(
        predict, lifter, name=name, label=backend.label, metric=backend.metric, takes_known_cameras=backend.takes_known_cameras
    )
    # The whole job stays in the DiT's turn; MoGe-2 lifts the photos beside it, after the model has left the GPU.
    return OfferedModel(backend.label, LoadedGeometry(holding(memory, "dit", views.reconstruct), holding(memory, "dit", views.reconstruct_posed)))


def install_geometry(app: Any, memory: MemoryManager, default: str, *, parked: bool) -> None:
    """Load the multi-view models the studio offers, and install the several-photos routes that let each request choose."""
    names: list[MultiviewModelName] = [name for name in GEOMETRY_MODELS if is_multiview_model_name(name)]
    # A model loads on the GPU before it is parked, and there is little room beside the DiT.
    with memory.released("dit") if parked else nullcontext():
        offered: dict[str, OfferedModel] = {name: offered_model(name, app.LIFTER, memory, parked=parked) for name in names}
    install_geometry_routes(app, GeometryModels(default=default, offered=offered))


def wrap_gpu_entries(app: Any, memory: MemoryManager, *, offloaded: bool, step_cache_dit: Any | None = None, release_streamer_after: bool = False) -> None:
    for name, label in (("_render_gpu", "render"), ("_window_gpu", "video window")):
        function: Callable[..., Any] = peak_logged(label, getattr(app, name))
        if offloaded:
            function = vae_offloaded_on_error(app.NVS, function, release_streamer_after=release_streamer_after)
        patch.object(app, name, gpu_entry(memory, function, step_cache_dit=step_cache_dit)).start()


def adapt_resident(app: Any, models: Path, memory: MemoryManager) -> None:
    """`bf16-resident`: the merged DiT stays on the GPU and swaps out only from its saved merge."""
    adapter: str = Path(app.ADAPTER_FILE).stem
    memory.register("dit", ModuleSwap(app.NVS.pipe.dit, models / "cache" / f"h3-fl2va-dit-{adapter}-merged", device="cuda"))
    patch.object(app, "_embedding", caption_encoder(app, models, memory, streamed=False)).start()
    wrap_gpu_entries(app, memory, offloaded=False)


def adapt_offload(app: Any, models: Path, memory: MemoryManager) -> None:
    """`bf16-offload`: the upstream kernels with streamed DiT blocks and a host-swapped DiT for captions."""
    memory.register("dit", HostSwap(app.NVS.pipe.dit))
    patch.object(app, "_lift_gpu", holding(memory, "dit", app._lift_gpu)).start()
    patch.object(app, "_embedding", caption_encoder(app, models, memory, streamed=True)).start()
    wrap_gpu_entries(app, memory, offloaded=True)


def adapt_fast(app: Any, models: Path, memory: MemoryManager, route: Route, *, preload_caption: bool) -> None:
    """`bf16-fast` / `bf16-low-vram` / `mxfp8-low-vram`: pinned swaps, warm captioner, step cache and fast watermark."""
    import torch

    from viewnext_rerun.runtime.fast_postprocess import install_fast_postprocess

    low_vram: bool = route in LOW_VRAM_ROUTES
    resident: bool = app.NVS.placement.resident_blocks > 0
    if low_vram:
        from viewnext_rerun.runtime.low_vram import LowVramDiTSwap, wrap_on_demand_lifter

        wrap_on_demand_lifter(app.LIFTER, torch.device("cuda"))
        inner = caption_dit_swap(app.NVS.pipe.dit) if resident else None
        memory.register("dit", LowVramDiTSwap(streamer=app.NVS.placement.streamer, inner=inner))
    else:
        memory.register("dit", caption_dit_swap(app.NVS.pipe.dit))
    patch.object(app, "_lift_gpu", holding(memory, "dit", app._lift_gpu)).start()
    adapt_fast_caption(
        app, models, memory, preload=preload_caption, quantize_gemma_mxfp8=route in MXFP8_DIT_AND_CAPTION_ROUTES, encode_beside_dit=not (low_vram and resident)
    )
    wrap_gpu_entries(app, memory, offloaded=True, step_cache_dit=app.NVS.pipe.dit, release_streamer_after=low_vram)
    hook_vae_decode_profile(app)
    install_fast_postprocess(app)


def data_dir() -> Path:
    return Path(os.environ.get("VIEWNEXT_DATA") or "data/outputs").resolve()


def load_renderer(config: ServeConfig) -> tuple[Any, MemoryManager]:
    """The Space's app with the render model on `config.route`. The caption models load on the first prompt that is not in its cache."""
    disable_huge_pages()
    models: Path = models_dir().resolve()
    os.environ.setdefault("H3_ROOT", str(models / "MiniMax-H3"))
    os.environ.setdefault("DEMO_DATA", str(data_dir()))
    without_safety_checker(sys.modules)
    # The fast route is measured pixel-exact with the SDPA kernel only; the other routes keep upstream's.
    attention: str = install_sdpa() if config.route in FAST_ROUTES else UPSTREAM_ATTENTION
    print(f"viewnext-rerun: DiT route {config.route}, attention {attention}", flush=True)
    if config.route == "bf16-resident":
        load_h3_on("cuda")
    else:
        install_placement(config.route, config.offload_budget_bytes)
    app: Any = load_space_app(space_dir(), models)
    memory: MemoryManager = MemoryManager(gpu_available_bytes=discrete_gpu_probe())
    if config.route == "bf16-resident":
        adapt_resident(app, models, memory)
    elif config.route == "bf16-offload":
        adapt_offload(app, models, memory)
    else:
        adapt_fast(app, models, memory, config.route, preload_caption=config.preload_caption)
    return app, memory


def main() -> None:
    import torch
    import uvicorn

    port: int = int(os.environ.get("VIEWNEXT_PORT", DEFAULT_PORT))
    started: float = time.time()
    config: ServeConfig = ServeConfig.from_env(os.environ, torch.cuda.get_device_properties(0).total_memory, torch.cuda.get_device_capability(0))
    # Before the models load, so that a mistake in the folder shows at once.
    local_examples: list[BaseRoute] = example_routes(config.examples, space_dir() / "studio" / "templates") if config.examples else []
    app, memory = load_renderer(config)
    install_geometry(app, memory, config.geometry, parked=config.route != "bf16-resident")
    localize(app.app, device=local_device(torch.cuda.get_device_name(0), config.route))
    app.app.router.routes[:0] = [*local_examples, smooth_seam_route()]
    print(f"viewnext-rerun: app loaded in {time.time() - started:.0f} s, startup {app.STARTUP}", flush=True)
    print(f"Running on local URL: http://127.0.0.1:{port}", flush=True)
    uvicorn.run(app.app, host="127.0.0.1", port=port, proxy_headers=True, forwarded_allow_ips="127.0.0.1")


if __name__ == "__main__":
    main()
