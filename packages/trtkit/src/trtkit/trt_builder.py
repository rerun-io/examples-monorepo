"""TensorRT engine building and machine-local caching (the hub layer).

Device-specific engines stay machine-local. Engines built with an explicit
hardware-compatibility level may be distributed to matching targets. Every
plan remains TensorRT-version-specific, and a JSON manifest records how it was
produced.

When TensorRT miscompiles a graph whose fusion spans an input-derived
reduction all the way to an output (garbage/NaN at every precision), mark the
reduction results as extra ONNX outputs to force materialization and split
the fusion — see prompt-da's ``export_promptda_onnx`` for a worked example.
"""

import hashlib
import importlib.util
import json
import os
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
import torch
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from trtkit.artifacts import build_once

DEFAULT_TRT_CACHE_DIR: Path = Path(os.environ.get("TRTKIT_TRT_CACHE", "~/.cache/trtkit/trt")).expanduser()
"""Machine-local engine cache; override with the ``TRTKIT_TRT_CACHE`` env var."""

HardwareCompatibility: TypeAlias = Literal["none", "same_compute_capability"]
"""TensorRT plan portability requested at build time."""


@dataclass(frozen=True, slots=True)
class InputShapeProfile:
    """Optimization-profile bounds of one dynamic engine input."""

    name: str
    """ONNX input name."""
    min_shape: tuple[int, ...]
    """Smallest accepted shape."""
    opt_shape: tuple[int, ...]
    """Shape TensorRT tunes kernels for."""
    max_shape: tuple[int, ...]
    """Largest accepted shape; buffers and activation memory size from it."""


@dataclass(frozen=True, slots=True)
class TrtBuildConfig:
    """How to build (and cache-key) a TensorRT engine from an ONNX file."""

    max_batch_size: int = 32
    """Largest batch a dynamic-batch engine accepts (profile max). Static-batch
    ONNX graphs must match this value and yield a static engine."""
    opt_batch_size: int = 8
    """Batch size TensorRT tunes kernels for (dynamic profile optimum)."""
    allow_tf32: bool = True
    """Allow TF32 math for fp32-typed layers (TensorRT's default). Disable when
    a model needs strict fp32 numerics."""
    workspace_gib: float = 24.0
    """Workspace memory pool limit handed to the builder — a cap on tactic
    memory, not an upfront allocation."""
    builder_optimization_level: int = 3
    """TensorRT builder optimization level (0-5)."""
    hardware_compatibility: HardwareCompatibility = "none"
    """Plan portability: device-specific, or portable across GPUs with the same compute capability."""
    fp8_attention: bool = False
    """Quantize the normalization output of each native attention with FP8 inputs to FP8 with scale 1/448; attentions that
    keep their precision are left alone."""
    extra_output_patterns: tuple[str, ...] = ()
    """Mark every intermediate tensor whose name contains one of these substrings as
    an additional engine output. Materializing a tensor bars TensorRT from fusing it
    with its consumers — the escape hatch for miscompiled fusions (e.g. plane-sweep
    cost-volume GridSample). Each pattern must match at least one tensor. Part of
    the engine cache key."""
    runtime_activation_resize: bool = False
    """Build with TensorRT's ``RUNTIME_ACTIVATION_RESIZE_10_10`` preview feature, so a context can size activation
    memory to the shapes it runs (``TensorRtDynamicRuntime(per_shape_activation_memory=True)``) instead of the
    profile's max. Part of the engine cache key."""
    shape_profiles: tuple[InputShapeProfile, ...] = ()
    """Per-input min/opt/max shapes for engines whose dynamic dims go beyond the
    batch (or whose inputs do not share one batch dim). When set, every dynamic
    ONNX input must be listed, static inputs are accepted as they are, and the
    batch fields above no longer constrain the graph. Part of the engine cache key."""


def gpu_model_key() -> str:
    """The current CUDA device's model as a file-name token: ``NVIDIA GeForce RTX 5090`` -> ``rtx5090``."""
    name: str = torch.cuda.get_device_name().lower().replace("nvidia", "").replace("geforce", "")
    return re.sub(r"[^a-z0-9]+", "", name)


def cached_engine_path(onnx_path: Path, config: TrtBuildConfig, *, cache_dir: Path = DEFAULT_TRT_CACHE_DIR, onnx_sha256: str | None = None) -> Path:
    """Return the machine-local cache path for an engine built from this ONNX file.

    The name encodes everything that invalidates an engine: ONNX content hash,
    batch, a disabled-TF32 marker, workspace, optimization level, TensorRT
    version, GPU compute capability and, for a device-specific plan, the GPU
    model (two models of one compute capability get their own plans: TensorRT
    tunes tactics per device and warns when a plan moves to another model). Compute dtype is not a knob: every
    build is strongly typed, so precision lives in the ONNX graph (and thus in
    the content hash).

    Args:
        onnx_path: ONNX interchange file the engine is built from.
        config: Build configuration contributing to the cache key.
        cache_dir: Engine cache root.
        onnx_sha256: Precomputed :func:`onnx_content_hash` digest, to avoid
            re-hashing large files; computed here when omitted.

    Returns:
        Deterministic engine path inside ``cache_dir``.
    """
    if not 1 <= config.opt_batch_size <= config.max_batch_size:
        raise ValueError(f"opt_batch_size must be within [1, max_batch_size], got opt={config.opt_batch_size} max={config.max_batch_size}.")
    import tensorrt as trt
    capability: tuple[int, int] = torch.cuda.get_device_capability()
    onnx_hash: str = (onnx_sha256 or onnx_content_hash(onnx_path))[:12]
    precision_key: str = "strong" if config.allow_tf32 else "strong-notf32"
    if config.fp8_attention:
        precision_key += "-fp8attn"
    extra_outputs_key: str = (
        f"_x{hashlib.sha256('|'.join(config.extra_output_patterns).encode()).hexdigest()[:8]}"
        if config.extra_output_patterns
        else ""
    )
    hardware_key: str = "_hcsamecc" if config.hardware_compatibility == "same_compute_capability" else f"_{gpu_model_key()}"
    activation_key: str = "_rar" if config.runtime_activation_resize else ""
    profiles_key: str = (
        f"_s{hashlib.sha256(repr([asdict(profile) for profile in config.shape_profiles]).encode()).hexdigest()[:8]}"
        if config.shape_profiles
        else ""
    )
    name: str = (
        f"{onnx_path.stem}_b1-{config.opt_batch_size}-{config.max_batch_size}_{precision_key}"
        f"_w{config.workspace_gib:g}o{config.builder_optimization_level}{hardware_key}{activation_key}{extra_outputs_key}{profiles_key}"
        f"_trt{trt.__version__}_sm{capability[0]}{capability[1]}_{onnx_hash}.engine"
    )
    return cache_dir / name


@lru_cache(maxsize=1)
def _logger() -> Any:
    """One logger for the life of the process: networks and builders keep a bare pointer to theirs."""
    import tensorrt

    trt: Any = tensorrt
    return trt.Logger(trt.Logger.WARNING)


def parse_network(onnx_path: Path, config: TrtBuildConfig) -> tuple[Any, Any]:
    """Parse an ONNX file into a TensorRT network, with the network changes that ``config`` asks for.

    Returns:
        The network and the builder that owns it.

    Raises:
        RuntimeError: If ONNX parsing fails or an extra output pattern matches nothing.
    """
    import tensorrt

    trt: Any = tensorrt  # the compiled bindings have incomplete stubs
    logger: Any = _logger()
    builder: Any = trt.Builder(logger)
    # TensorRT 11 removed weak typing (and the EXPLICIT_BATCH flag with it):
    # every network is strongly typed and compute dtypes come from the graph.
    network_flags: int = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network: Any = builder.create_network(network_flags)
    parser: Any = trt.OnnxParser(network, logger)
    # parse_from_file (not parse(bytes)) so ONNX external weight data resolves
    # relative to the model file (dynamo exports of large models use it).
    if not parser.parse_from_file(str(onnx_path.expanduser())):
        errors: str = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX parse failed for {onnx_path}:\n{errors}")
    if config.fp8_attention:
        layers: list[Any] = [network.get_layer(index) for index in range(int(network.num_layers))]
        producers: dict[str, Any] = {str(layer.get_output(0).name): layer for layer in layers if int(layer.num_outputs) == 1}
        for layer in layers:
            if layer.type != trt.LayerType.ATTENTION_INPUT:
                continue
            source: Any = producers.get(str(layer.get_input(0).name))
            # The parser multiplies the attention's scale into the query, behind its Q/DQ.
            if source is not None and source.type == trt.LayerType.ELEMENTWISE:
                source = producers.get(str(source.get_input(0).name))
            if source is not None and source.type == trt.LayerType.DEQUANTIZE:
                layer.__class__ = trt.IAttentionInputLayer
                layer.attention.normalization_quantize_to_type = trt.DataType.FP8
                scale: Any = network.add_constant((), trt.Weights(np.array(1.0 / 448.0, dtype=np.float32)))
                layer.attention.normalization_quantize_scale = scale.get_output(0)
    for pattern in config.extra_output_patterns:
        matched: bool = False
        for layer_index in range(int(network.num_layers)):
            layer: Any = network.get_layer(layer_index)
            for output_index in range(int(layer.num_outputs)):
                candidate: Any = layer.get_output(output_index)
                if pattern in candidate.name and not candidate.is_network_output:
                    network.mark_output(candidate)
                    matched = True
        if not matched:
            raise RuntimeError(f"extra_output_patterns entry {pattern!r} matched no network tensor in {onnx_path}.")
    return network, builder


def build_engine(onnx_path: Path, engine_path: Path, config: TrtBuildConfig, *, onnx_sha256: str | None = None) -> None:
    """Build a TensorRT engine from ONNX and write it plus a manifest.

    Args:
        onnx_path: ONNX interchange file. Its batch dimension may be dynamic;
            a dynamic profile spans ``1..config.max_batch_size`` (opt at
            ``config.opt_batch_size``) so callers run true batch sizes.
        engine_path: Output engine path (a ``.json`` manifest is written beside it).
        config: Batch/TF32/workspace build options.
        onnx_sha256: Precomputed :func:`onnx_content_hash` digest for the
            manifest; computed here when omitted.

    Raises:
        RuntimeError: If ONNX parsing or engine serialization fails.
    """
    import tensorrt

    trt: Any = tensorrt  # the compiled bindings have incomplete stubs
    network, builder = parse_network(onnx_path, config)
    builder_config: Any = builder.create_builder_config()
    builder_config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(config.workspace_gib * (1 << 30)))
    if config.fp8_attention:
        builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    builder_config.builder_optimization_level = int(config.builder_optimization_level)
    if config.runtime_activation_resize:
        builder_config.set_preview_feature(trt.PreviewFeature.RUNTIME_ACTIVATION_RESIZE_10_10, True)
    if config.hardware_compatibility == "same_compute_capability":
        builder_config.hardware_compatibility_level = trt.HardwareCompatibilityLevel.SAME_COMPUTE_CAPABILITY
    if not config.allow_tf32:
        builder_config.clear_flag(trt.BuilderFlag.TF32)
    profile: Any = builder.create_optimization_profile()
    if config.shape_profiles:
        _set_shape_profiles(network, profile, config.shape_profiles)
        builder_config.add_optimization_profile(profile)
    else:
        has_dynamic_batch: bool = False
        for idx in range(int(network.num_inputs)):
            tensor: Any = network.get_input(idx)
            shape: tuple[int, ...] = tuple(int(dim) for dim in tensor.shape)
            if any(dim < 0 for dim in shape[1:]):
                raise RuntimeError(f"ONNX input {tensor.name!r} has dynamic non-batch dims {shape}; trtkit requires static per-sample shapes.")
            if shape[0] < 0:
                has_dynamic_batch = True
                per_sample: tuple[int, ...] = shape[1:]
                profile.set_shape(tensor.name, (1, *per_sample), (config.opt_batch_size, *per_sample), (config.max_batch_size, *per_sample))
            elif shape[0] != config.max_batch_size:
                raise RuntimeError(
                    f"ONNX input {tensor.name!r} has static batch {shape[0]} but the build requests {config.max_batch_size}; re-export or match batch sizes."
                )
        if has_dynamic_batch:
            builder_config.add_optimization_profile(profile)

    # Not a progress bar on purpose: TensorRT emits progress callbacks for only
    # ~1% of an o3 build (measured), so any fraction-complete display is fiction.
    spinner: Progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        transient=True,
        disable=not Console().is_terminal,
    )
    build_started: float = time.perf_counter()
    with spinner:
        spinner.add_task("TensorRT build (one-time, can take a few minutes)", total=None)
        serialized: Any = builder.build_serialized_network(network, builder_config)
    build_seconds: float = time.perf_counter() - build_started
    if serialized is None:
        raise RuntimeError(f"TensorRT engine build failed for {onnx_path}.")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    # Publish atomically: ensure_engine trusts the cache path by existence, so a
    # killed build must never leave a truncated engine there.
    tmp_path: Path = engine_path.with_name(f"{engine_path.name}.tmp-{os.getpid()}")
    tmp_path.write_bytes(memoryview(serialized))  # no copy: a plan can be 13 GB
    manifest: dict[str, Any] = {
        "onnx_path": str(onnx_path),
        "onnx_sha256": onnx_sha256 or onnx_content_hash(onnx_path),
        "engine_path": str(engine_path),
        "portable_engine": config.hardware_compatibility != "none",
        "rebuild_from_onnx_on_target_machine": config.hardware_compatibility == "none",
        "max_batch_size": config.max_batch_size,
        "opt_batch_size": config.opt_batch_size,
        "strongly_typed": True,
        "allow_tf32": config.allow_tf32,
        "fp8_attention": config.fp8_attention,
        "workspace_gib": config.workspace_gib,
        "builder_optimization_level": config.builder_optimization_level,
        "hardware_compatibility": config.hardware_compatibility,
        "runtime_activation_resize": config.runtime_activation_resize,
        "build_seconds": build_seconds,
        "tensorrt_version": str(trt.__version__),
        "cuda_device_name": torch.cuda.get_device_name(),
        "cuda_compute_capability": list(torch.cuda.get_device_capability()),
    }
    if config.shape_profiles:
        manifest["shape_profiles"] = [asdict(profile) for profile in config.shape_profiles]
    engine_path.with_suffix(engine_path.suffix + ".json").write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp_path, engine_path)


def _set_shape_profiles(network: Any, profile: Any, shape_profiles: tuple[InputShapeProfile, ...]) -> None:
    """Pin every dynamic network input to its declared min/opt/max shapes.

    Raises:
        RuntimeError: If a dynamic input has no profile, a profile names an
            unknown input, or a profile's rank disagrees with the input.
    """
    by_name: dict[str, InputShapeProfile] = {entry.name: entry for entry in shape_profiles}
    seen: set[str] = set()
    for idx in range(int(network.num_inputs)):
        tensor: Any = network.get_input(idx)
        shape: tuple[int, ...] = tuple(int(dim) for dim in tensor.shape)
        entry: InputShapeProfile | None = by_name.get(str(tensor.name))
        if entry is None:
            if any(dim < 0 for dim in shape):
                raise RuntimeError(f"ONNX input {tensor.name!r} has dynamic dims {shape} but no shape profile was declared for it.")
            continue
        seen.add(entry.name)
        for bound in (entry.min_shape, entry.opt_shape, entry.max_shape):
            if len(bound) != len(shape):
                raise RuntimeError(f"shape profile for {tensor.name!r} has rank {len(bound)} but the input has shape {shape}.")
        profile.set_shape(tensor.name, entry.min_shape, entry.opt_shape, entry.max_shape)
    unknown: set[str] = set(by_name) - seen
    if unknown:
        raise RuntimeError(f"shape profiles name inputs missing from the ONNX graph: {sorted(unknown)}.")


def ensure_engine(onnx_path: Path, config: TrtBuildConfig, *, cache_dir: Path = DEFAULT_TRT_CACHE_DIR) -> Path:
    """Return a cached engine for this ONNX file, building it on first use.

    Args:
        onnx_path: ONNX interchange file the engine is built from.
        config: Batch/TF32/workspace build options.
        cache_dir: Engine cache root.

    Returns:
        Path to a ready-to-load engine matching this machine and config.
    """
    onnx_sha256: str = onnx_content_hash(onnx_path, cache_dir=cache_dir)
    engine_path: Path = cached_engine_path(onnx_path, config, cache_dir=cache_dir, onnx_sha256=onnx_sha256)

    def build() -> None:
        print(f"[trtkit] building TensorRT engine (one-time, may take minutes): {engine_path.name}")
        build_engine(onnx_path, engine_path, config, onnx_sha256=onnx_sha256)

    return build_once(engine_path, build)


def cached_engine(onnx_path: Path, config: TrtBuildConfig, *, cache_dir: Path = DEFAULT_TRT_CACHE_DIR) -> Path | None:
    """The engine :func:`ensure_engine` would return when this machine has already built it; checks the caches only.

    Lets a caller fall back to another backend instead of waiting for an export or a build.

    Args:
        onnx_path: ONNX interchange file the engine is built from.
        config: Build configuration contributing to the cache key.
        cache_dir: Engine cache root.

    Returns:
        The engine path, or None when the ONNX file or the engine is missing or TensorRT is not installed.
    """
    if not onnx_path.exists():
        return None
    if importlib.util.find_spec("tensorrt") is None:  # the engine name carries its version
        return None
    engine: Path = cached_engine_path(onnx_path, config, cache_dir=cache_dir, onnx_sha256=onnx_content_hash(onnx_path, cache_dir=cache_dir))
    return engine if engine.exists() else None


def onnx_content_hash(onnx_path: Path, *, cache_dir: Path | None = None) -> str:
    """Hex SHA-256 of an ONNX model, covering its external weight file if present.

    Args:
        onnx_path: ONNX model file (dynamo exports of large models keep weights
            in a sibling ``<name>.onnx.data`` file).
        cache_dir: Engine cache root that keeps the digest record; defaults to ``DEFAULT_TRT_CACHE_DIR``.

    Returns:
        Hex digest string over the proto and any external data.
    """
    paths: list[Path] = [path for path in (onnx_path.expanduser(), onnx_path.expanduser().with_suffix(".onnx.data")) if path.exists()]
    return files_content_hash(paths, cache_dir=cache_dir)


def files_content_hash(paths: Sequence[Path], *, cache_dir: Path | None = None) -> str:
    """Hex SHA-256 over the whole contents of ``paths`` in order, read once per file version.

    Args:
        paths: Files to hash (e.g. a model snapshot's code, config and weights).
        cache_dir: Engine cache root that keeps the digest record; defaults to ``DEFAULT_TRT_CACHE_DIR``.

    Returns:
        Hex digest string; a new process finds it in the record while every file keeps its (inode, size, mtime).
    """
    versions: list[tuple[str, int, int, int]] = []
    for path in paths:
        stat = path.expanduser().stat()
        versions.append((str(path.expanduser().resolve()), stat.st_ino, stat.st_size, stat.st_mtime_ns))
    return _hash_files(tuple(versions), cache_dir or DEFAULT_TRT_CACHE_DIR)


@lru_cache(maxsize=64)
def _hash_files(versions: tuple[tuple[str, int, int, int], ...], cache_dir: Path) -> str:
    """SHA-256 over the files in order, keyed by (path, inode, size, mtime) in memory and in ``cache_dir``.

    The on-disk record lets a new process find its cached engine without rereading a multi-GB ONNX. It is a best-effort
    cache: an unreadable or stale record means hashing again, and a failed write only costs the next process a reread.
    """
    key: str = json.dumps(versions)
    record: Path = cache_dir / "onnx-sha256" / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.json"
    try:
        saved = json.loads(record.read_text())
        if saved["versions"] == key:
            return str(saved["sha256"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    digest = hashlib.sha256()
    for path, *_ in versions:
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
    try:
        record.parent.mkdir(parents=True, exist_ok=True)
        staged: Path = record.with_suffix(f".{os.getpid()}.tmp")
        staged.write_text(json.dumps({"versions": key, "sha256": digest.hexdigest()}))
        staged.replace(record)
    except OSError:
        pass
    return digest.hexdigest()
