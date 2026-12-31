"""VaeExecutor encoder residency and encode-only device transfers (CPU unit tests)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


class _TrackedModule:
    def __init__(self, name: str, log: list[tuple[str, str]]) -> None:
        self.name: str = name
        self.log: list[tuple[str, str]] = log

    def to(self, device: str) -> _TrackedModule:
        self.log.append((self.name, device))
        return self


class _FakeInnerVae:
    def __init__(self, log: list[tuple[str, str]]) -> None:
        self.encoder = _TrackedModule("encoder", log)
        self.conv1 = _TrackedModule("conv1", log)
        self.decoder = _TrackedModule("decoder", log)
        self.conv2 = _TrackedModule("conv2", log)
        self.z_dim: int = 48


class _FakeVae:
    def __init__(self, log: list[tuple[str, str]]) -> None:
        self.model = _FakeInnerVae(log)
        self.upsampling_factor: int = 16
        self.log: list[tuple[str, str]] = log

    def to(self, device: str) -> _FakeVae:
        self.log.append(("whole", device))
        return self


def test_wan_encoder_on_moves_only_encoder_and_conv1() -> None:
    from fdanyone.model.vae import VaeExecutor

    moves: list[tuple[str, str]] = []
    executor = VaeExecutor(_FakeVae(moves), ("cuda:0",))  # type: ignore[arg-type]
    with executor._wan_encoder_on(0, "cuda:0"):
        assert moves == [("encoder", "cuda:0"), ("conv1", "cuda:0")]
    assert moves == [
        ("encoder", "cuda:0"),
        ("conv1", "cuda:0"),
        ("encoder", "cpu"),
        ("conv1", "cpu"),
    ]


def test_keep_encoders_on_device_avoids_repeat_transfers_and_cleans_up(monkeypatch: pytest.MonkeyPatch) -> None:
    from fdanyone.model.vae import VaeExecutor

    moves: list[tuple[str, str]] = []
    emptied: list[int] = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda _idx: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    executor = VaeExecutor(_FakeVae(moves), ("cuda:0",))  # type: ignore[arg-type]
    with executor.keep_encoders_on_device():
        with executor._wan_encoder_on(0, "cuda:0"):
            pass
        with executor._wan_encoder_on(0, "cuda:0"):
            pass
        assert moves == [("encoder", "cuda:0"), ("conv1", "cuda:0")]
        assert emptied == []
    assert moves == [
        ("encoder", "cuda:0"),
        ("conv1", "cuda:0"),
        ("encoder", "cpu"),
        ("conv1", "cpu"),
    ]
    assert emptied == [1]
