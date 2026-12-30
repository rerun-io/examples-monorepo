"""Stub `viewnext.safety` so local runs skip loading the NSFW classifier."""

from collections.abc import MutableMapping, Sequence
from types import ModuleType

from PIL import Image

NO_MODEL: str = "viewnext-local/no-safety-checker"


class NoSafetyChecker:
    def __init__(self, _model_path: str = "", device: str = "cuda", threshold: float = 0.5) -> None:
        self.threshold: float = threshold

    def flagged(self, images: Sequence[Image.Image]) -> list[float]:
        return [0.0] * len(images)

    def check(self, images: Sequence[Image.Image]) -> bool:
        return True


def without_safety_checker(modules: MutableMapping[str, ModuleType]) -> None:
    stub = ModuleType("viewnext.safety")
    stub.DEFAULT_MODEL = NO_MODEL  # type: ignore[attr-defined]
    stub.SafetyChecker = NoSafetyChecker  # type: ignore[attr-defined]
    modules["viewnext.safety"] = stub
