"""Render saved requests that share one prompt, as a batch job that needs about half the host memory of the studio.

The text encoder runs first and alone; its result goes to a file. Then the render model loads. The studio's caption model never loads.
"""

import hashlib
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import tyro
import uvicorn
from serde.json import from_json
from simplecv.catalog_layers import atomic_write
from trtkit.streaming import release_pinned

from viewnext_rerun.apis.serve import ServeConfig, data_dir, load_renderer
from viewnext_rerun.client import Example, read_request, render_request
from viewnext_rerun.download import models_dir
from viewnext_rerun.records import GenerateResult, RenderSummary
from viewnext_rerun.runtime.fast_caption import FastRef2VAEncoder
from viewnext_rerun.runtime.memory import give_back_freed_memory
from viewnext_rerun.runtime.text_encoder import cache_key
from viewnext_rerun.studio import Mode, StudioRequest


@dataclass(frozen=True, slots=True)
class Config:
    """Configuration for one batch of renders with the same prompt."""

    requests: tyro.conf.Positional[tuple[Path, ...]]
    """Folders with ``cameras.json`` and ``input-NN.jpg``, as ``viewnext-run`` saves them. The views or the video go into the same folder.
    A folder with a completed render of the same prompt and resolution is skipped; delete its ``summary.json`` to render it again."""
    prompt: str
    """What the scene looks like, for all requests."""
    mode: Mode = "image"
    """Generation mode (``image`` or ``video``)."""
    resolution: Literal["480p", "768p"] = "480p"
    """Target spatial resolution preset."""
    seed: int = 0
    """Deterministic RNG seed."""
    timeout_s: float = 1800.0
    """Maximum time for one request in seconds."""


def finished(folder: Path, config: Config) -> bool:
    if not (folder / "summary.json").is_file():
        return False
    summary: RenderSummary = from_json(RenderSummary, (folder / "summary.json").read_text())
    return (summary.status, summary.mode, summary.resolution, summary.prompt) == ("COMPLETED", config.mode, config.resolution, config.prompt)


def save_prompt_embedding(prompt: str, file: Path) -> None:
    """Encode `prompt` with the studio's exact BF16 text encoder and save it as the Space saves its own; the encoder's memory is free afterwards."""
    embedding: torch.Tensor = FastRef2VAEncoder(models_dir().resolve() / "MiniMax-H3" / "Ref2VA")(prompt)
    release_pinned()
    give_back_freed_memory()
    with atomic_write(file) as partial:
        torch.save(embedding, partial)


def serve_in_background(asgi: Any) -> str:
    """Serve `asgi` on a free local port from a thread of this process, and return its base URL."""
    server: uvicorn.Server = uvicorn.Server(uvicorn.Config(asgi, host="127.0.0.1", port=0, log_level="warning"))
    thread: threading.Thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        if not thread.is_alive():
            raise RuntimeError("the local render server stopped before it answered")
        time.sleep(0.05)
    return f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"


def main(config: Config) -> None:
    """Render every request that is not finished yet.

    Raises:
        RuntimeError: When a render fails; the finished ones stay, and the next run continues with the failed one.
    """
    # All folders are read before a model loads, so that a mistake in the last one shows at once.
    pending: dict[Path, StudioRequest] = {folder: read_request(folder) for folder in config.requests if not finished(folder, config)}
    print(f"viewnext-oneshot: {len(pending)} of {len(config.requests)} requests to render", flush=True)
    if not pending:
        return
    started: float = time.time()
    embedding: Path = data_dir() / "embeddings" / f"{hashlib.sha256(config.prompt.encode()).hexdigest()}.pt"
    if not embedding.is_file():
        save_prompt_embedding(config.prompt, embedding)
        print(f"viewnext-oneshot: prompt encoded in {time.time() - started:.0f} s -> {embedding}", flush=True)
    loading: float = time.time()
    app, _ = load_renderer(ServeConfig(route="bf16-low-vram", offload_budget_bytes=0))
    app._cache_put(cache_key(config.prompt, ""), (torch.load(embedding), config.prompt))
    base: str = serve_in_background(app.app)
    print(f"viewnext-oneshot: render model loaded in {time.time() - loading:.0f} s", flush=True)
    for folder, request in pending.items():
        example: Example = Example(folder.name, "photos", config.mode, None, config.resolution)
        job: GenerateResult = render_request(base, example, request, folder, config.seed, config.prompt, config.timeout_s)
        if job.status != "COMPLETED":
            raise RuntimeError(f"{folder}: {job.error}")
