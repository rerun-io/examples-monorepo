"""The Space's NSFW filter is replaced before app.py imports it: nothing is downloaded or loaded, every image passes."""

import sys
from types import ModuleType

import pytest
from PIL import Image

from viewnext_rerun.runtime.safety import NO_MODEL, NoSafetyChecker, without_safety_checker


def test_the_stub_module_replaces_viewnext_safety_in_the_module_table() -> None:
    modules: dict[str, ModuleType] = {}
    without_safety_checker(modules)
    stub: ModuleType = modules["viewnext.safety"]
    assert stub.DEFAULT_MODEL == NO_MODEL
    assert stub.SafetyChecker is NoSafetyChecker


def test_app_pys_import_line_gets_the_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "modules", dict(sys.modules))
    without_safety_checker(sys.modules)
    namespace: dict[str, object] = {}
    exec("from viewnext.safety import DEFAULT_MODEL as SAFETY_MODEL, SafetyChecker", namespace)
    assert namespace["SafetyChecker"] is NoSafetyChecker
    assert namespace["SAFETY_MODEL"] == NO_MODEL


def test_the_checker_loads_nothing_and_passes_every_image(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_files(*_: object, **__: object) -> None:
        raise AssertionError("the stub must not open files")

    monkeypatch.setattr("builtins.open", no_files)
    checker = NoSafetyChecker("/no/such/model", "cuda")
    images: list[Image.Image] = [Image.new("RGB", (8, 8)) for _ in range(3)]
    assert checker.check(images)
    assert checker.flagged(images) == [0.0, 0.0, 0.0]
