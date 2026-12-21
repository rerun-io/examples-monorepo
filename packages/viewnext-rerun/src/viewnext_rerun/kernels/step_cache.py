"""Bit-exact render-scoped H3 invariant caches (zero accuracy loss)."""

from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps
from inspect import signature
from typing import Any
from unittest.mock import patch

import torch
from diffsynth.nvs import camera_branch
from diffsynth.pipelines import minimax_h3_nvs as nvs
from torch import Tensor, nn


class StepCacheController:
    def __init__(self) -> None:
        self.values: dict[tuple[Any, ...], Any] = {}
        self._owners: dict[int, Any] = {}

    def reset(self) -> None:
        self.values.clear()
        self._owners.clear()

    def key(self, value: Any) -> Any:
        if isinstance(value, (tuple, list)):
            return tuple(self.key(item) for item in value)
        self._owners.setdefault(id(value), value)
        return (value.data_ptr(), value.shape, value.stride(), value.device, value.dtype, None if value.is_inference() else value._version) if isinstance(value, Tensor) else id(value)

    def memo(self, key: tuple[Any, ...], compute: Callable[[], Any]) -> Any:
        if key not in self.values:
            self.values[key] = compute()
        return self.values[key]


@contextmanager
def install_step_cache(dit: nn.Module) -> Generator[StepCacheController, None, None]:
    cache: StepCacheController = StepCacheController()
    active: ContextVar[Any] = ContextVar("camera_key", default=None)
    model, params, prepare, apply, time_apply = nvs.model_fn_minimax_h3_nvs, signature(nvs.model_fn_minimax_h3_nvs), camera_branch.camera_branch_inputs, camera_branch._apply_rope, camera_branch._time_rope

    @wraps(model)
    def predict(*args: Any, **kwargs: Any) -> Any:
        inputs = params.bind(*args, **kwargs).arguments
        if inputs["dit"] is not dit or inputs.get("prope_matrices") is None:
            return model(*args, **kwargs)
        token = active.set((cache.key(inputs["prope_matrices"]), cache.key(inputs["packed"]), inputs.get("prope_strength", 1.0)))
        try:
            return model(*args, **kwargs)
        finally:
            active.reset(token)

    def camera(prope: dict, pos: Tensor, ids: Tensor, *args: Any, **kwargs: Any) -> dict:
        if active.get() is None:
            return prepare(prope, pos, ids, *args, **kwargs)
        return cache.memo(("camera", active.get(), cache.key(ids)), lambda: prepare(prope, pos, ids, *args, **kwargs)).copy()

    def rotate(x: Tensor, freqs: Tensor, *, temporal: bool = False) -> Tensor:
        if active.get() is None:
            return (time_apply if temporal else apply)(x, freqs)
        angles = freqs if temporal else freqs.unsqueeze(1)
        cos, sin = cache.memo(("angles", cache.key(freqs), x.dtype, temporal), lambda: (torch.cos(angles).to(x.dtype), torch.sin(angles).to(x.dtype)))
        return x * cos + camera_branch._rotate_half(x) * sin

    dit_any: Any = dit
    with ExitStack() as stack:
        if hasattr(dit_any, "token_refiner"):
            # Keyed on the first argument only: in one render the other arguments (sequence lengths, positions) follow from
            # the same packed layout. Inference tensors have no version counter, so a cached input must not be written in place.
            for mod in (dit_any.condition_proj, dit_any.token_refiner, dit_any.rope):
                stack.enter_context(patch.object(mod, "forward", lambda x, *a, _m=mod, _f=mod.forward, **kw: cache.memo((_m, cache.key(x)), lambda: _f(x, *a, **kw))))
            stack.enter_context(patch.object(nvs, "model_fn_minimax_h3_nvs", predict))
            stack.enter_context(patch.object(camera_branch, "camera_branch_inputs", camera))
            stack.enter_context(patch.object(camera_branch, "_apply_rope", rotate))
            stack.enter_context(patch.object(camera_branch, "_time_rope", lambda x, f: rotate(x, f, temporal=True)))
        try:
            yield cache
        finally:
            cache.reset()
