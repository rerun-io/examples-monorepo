"""Render-scoped H3 inference caches preserving weight and tensor immutability."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from inspect import signature
from typing import Any
from unittest.mock import patch

import torch
from diffsynth.nvs import camera_branch
from diffsynth.pipelines import minimax_h3_nvs as nvs
from torch import Tensor, nn


@dataclass(frozen=True, slots=True)
class StepCacheConfig:
    skip_steps: tuple[int, ...] = ()
    skip_start: int = 1
    skip_end: int | None = None
    alpha: float = 0.0


class StepCacheController:
    def __init__(self, config: StepCacheConfig) -> None:
        self.config, self.values, self._owners, self._history = config, {}, {}, {}
        self._step: int = -1
        self._skip: bool = False
        self._lane: int = 0
        self._input: Tensor | None = None
        self._prediction: Tensor | None = None

    def reset(self) -> None:
        self.values.clear()
        self._owners.clear()
        self._history.clear()
        self._step, self._skip, self._input, self._prediction = -1, False, None, None

    def set_step(self, step: int, total_steps: int) -> None:
        if not 0 <= step < total_steps:
            raise ValueError("Step outside denoising schedule")
        if step == 0:
            self.reset()
        self._step, self._lane, self._skip = step, 0, 0 < step < total_steps - 1 and step in self.config.skip_steps

    def wrap_block(self, forward: Callable, *, first: bool, last: bool) -> Callable:
        @wraps(forward)
        def run(hidden: Tensor, *args: Any, **kwargs: Any) -> Tensor:
            if self._step < 0:
                return forward(hidden, *args, **kwargs)
            if first:
                self._input, self._prediction = hidden, None
                if (hist := self._history.get(self._lane)) is not None:
                    idx, delta, prev = hist
                    if idx != self._step - 1 or delta.shape != hidden.shape or delta.dtype != hidden.dtype or delta.device != hidden.device:
                        del self._history[self._lane]
                    elif self._skip:
                        self._prediction = delta + self.config.alpha * (delta - prev) if (self.config.alpha and prev is not None) else delta
            out: Tensor = forward(hidden, *args, **kwargs) if self._prediction is None else hidden
            if last:
                assert self._input is not None
                if self._prediction is not None:
                    out = self._input + self._prediction
                if out.shape != self._input.shape:
                    raise ValueError("Residual slice must preserve the hidden shape")
                hist = self._history.get(self._lane)
                self._history[self._lane] = (self._step, out - self._input if self._prediction is None else self._prediction, hist[1] if self.config.alpha and hist else None)
                self._lane += 1
                self._input = self._prediction = None
            return out

        return run

    def key(self, value: Any) -> Any:
        if isinstance(value, (tuple, list)):
            return tuple(self.key(item) for item in value)
        self._owners.setdefault(id(value), value)
        return (value.data_ptr(), value.shape, value.stride(), value.device, value.dtype, None if value.is_inference() else value._version) if isinstance(value, Tensor) else id(value)

    def memo(self, key: tuple, compute: Callable[[], Any]) -> Any:
        if key not in self.values:
            self.values[key] = compute()
        return self.values[key]


@contextmanager
def install_step_cache(dit: nn.Module, config: StepCacheConfig) -> Iterator[StepCacheController]:
    cache: StepCacheController = StepCacheController(config)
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
    blocks: Any = dit_any.blocks
    with ExitStack() as stack:
        if config.skip_steps:
            end = len(blocks) - 1 if config.skip_end is None else config.skip_end
            if not 0 < config.skip_start < end < len(blocks):
                raise ValueError("Specify a nonempty slice of interior blocks")
            for idx in range(config.skip_start, end):
                stack.enter_context(patch.object(blocks[idx], "forward", cache.wrap_block(blocks[idx].forward, first=idx == config.skip_start, last=idx == end - 1)))
        if hasattr(dit_any, "token_refiner"):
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
