"""Immutable sharded safetensors snapshots for quantized DiT / Video VAE decoder."""

import errno
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from serde import serde
from serde.json import from_json, to_json
from torch import nn

from viewnext_rerun.kernels.quant_blackwell import Mxfp8Linear
from viewnext_rerun.runtime.adaln import LowRankLinear

CODE_VERSION, MAX_SHARD_BYTES = "1", 4 << 30
_QUANT: tuple[type[nn.Module], ...] = (Mxfp8Linear, LowRankLinear)


def cache_key(route: str, adapter: Path | None, quant_config: dict[str, Any], adaln_rank: int | None, code_version: str = CODE_VERSION) -> str:
    id_info = (str(p := Path(adapter).resolve()), (st := p.stat()).st_mtime_ns, st.st_size) if adapter is not None else None
    return hashlib.sha256(json.dumps([route, id_info, quant_config, adaln_rank, code_version], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class _Manifest:
    """Serialized snapshot manifest written alongside sharded safetensors files."""

    key: str
    """SHA-256 cache key identifying this snapshot."""
    version: str
    """Schema/code version tag."""
    layers: dict[str, str]
    """Mapping of module path to quantized layer class name."""
    shards: int
    """Number of safetensors shards in this snapshot."""
    meta: dict[str, Any]
    """Caller-provided metadata for debugging and provenance."""

    def __post_init__(self) -> None:
        if isinstance(self.shards, bool) or self.shards <= 0:
            raise ValueError(f"shards must be a positive integer, got {self.shards!r}")


def _entry(cache_dir: Path, key: str) -> Path:
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("Invalid cache key")
    return Path(cache_dir) / key


def save_quantized_dit(dit: nn.Module, cache_dir: Path, key: str, meta: dict[str, Any]) -> None:
    entry = _entry(cache_dir, key)
    if (entry / "COMPLETE").is_file():
        return
    entry.parent.mkdir(parents=True, exist_ok=True)
    layers = {n: type(layer).__name__ for n, layer in dit.named_modules() if isinstance(layer, _QUANT)}
    with TemporaryDirectory(dir=entry.parent) as temp:
        root, shard, size, count = Path(temp), {}, 8, 0

        def flush() -> None:
            nonlocal count
            count += 1
            save_file(shard, p := root / f"{count:05}.safetensors")
            if p.stat().st_size > MAX_SHARD_BYTES:
                raise ValueError("Shard exceeds size limit")
            shard.clear()

        for name, tensor in dit.state_dict().items():
            cost = tensor.nbytes + len(json.dumps(name)) + 128 + 24 * tensor.ndim
            if cost + 8 > MAX_SHARD_BYTES:
                raise ValueError(f"Tensor too large for one shard: {name}")
            if size + cost > MAX_SHARD_BYTES:
                flush()
                size = 8
            size += cost
            shard[name] = tensor.to("cpu", copy=True, memory_format=torch.contiguous_format)
        if shard:
            flush()
        (root / "meta.json").write_text(to_json(_Manifest(key=key, version=CODE_VERSION, layers=layers, shards=count, meta=meta)))
        (root / "COMPLETE").touch()
        try:
            root.rename(entry)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not (entry / "COMPLETE").is_file():
                raise


def _replacement(linear: nn.Linear, kind: str, state: dict[str, torch.Tensor], name: str) -> nn.Module:
    i, o = linear.in_features, linear.out_features
    if kind == "LowRankLinear":
        r = state[name + ".basis"].size(1)
        return LowRankLinear(torch.empty(i, r, dtype=torch.float32), torch.empty(o, r, dtype=torch.float32), torch.empty(o, dtype=torch.float32))
    if kind != "Mxfp8Linear":
        raise ValueError(f"Unsupported cached layer kind: {kind}")
    return Mxfp8Linear.empty(i, o, bias=linear.bias is not None)


def load_quantized_dit(dit: nn.Module, cache_dir: Path, key: str, device: torch.device | str) -> bool:
    root = _entry(cache_dir, key)
    if not (root / "COMPLETE").is_file():
        return False
    manifest: _Manifest = from_json(_Manifest, (root / "meta.json").read_text())
    if manifest.key != key or manifest.version != CODE_VERSION:
        return False
    state: dict[str, torch.Tensor] = {}
    for index in range(1, manifest.shards + 1):
        shard = load_file(root / f"{index:05}.safetensors", device=str(device))
        if state.keys() & shard.keys():
            raise ValueError("Duplicate tensor")
        state.update(shard)
    expected, replacements = dict(dit.state_dict()), {}
    for name, kind in manifest.layers.items():
        if not isinstance((orig := dit.get_submodule(name)), nn.Linear):
            raise ValueError(f"Expected linear at {name}")
        with torch.device("meta"):
            rep = _replacement(orig, kind, state, name).train(orig.training)
        replacements[name] = rep
        for f in orig.state_dict():
            del expected[f"{name}.{f}"]
        expected.update(rep.state_dict(prefix=name + "."))
    if expected.keys() != state.keys():
        raise ValueError("Cache tensor names do not match model")
    for n, t in expected.items():
        if t.shape != state[n].shape or (n.rpartition(".")[0] in replacements and t.dtype != state[n].dtype):
            raise ValueError(f"Incompatible tensor: {n}")
    for n, rep in replacements.items():
        dit.set_submodule(n, rep)
    dit.load_state_dict(state, strict=True, assign=True)
    return True
