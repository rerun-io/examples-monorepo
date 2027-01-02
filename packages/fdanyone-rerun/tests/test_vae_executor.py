"""VaeExecutor encoding session and encode-only device transfers (CPU unit tests)."""

from __future__ import annotations

import contextlib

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


def _patch_cuda_stubs(monkeypatch: pytest.MonkeyPatch, emptied: list[int]) -> None:
    import fdanyone.model.vae as vae_mod

    monkeypatch.setattr(vae_mod, "_bf16_autocast", contextlib.nullcontext)
    monkeypatch.setattr(vae_mod.VaeExecutor, "_encode_view", staticmethod(lambda _m, video, _dev: video.unsqueeze(0)))
    monkeypatch.setattr(torch.cuda, "set_device", lambda _idx: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _idx: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _idx: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _idx: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _idx: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))


def test_encode_moves_only_encoder_and_conv1(monkeypatch: pytest.MonkeyPatch) -> None:
    from fdanyone.model.vae import VaeExecutor

    moves: list[tuple[str, str]] = []
    emptied: list[int] = []
    _patch_cuda_stubs(monkeypatch, emptied)
    executor = VaeExecutor(_FakeVae(moves), ("cuda:0",))  # type: ignore[arg-type]
    videos = torch.zeros((1, 3, 2, 4, 4), dtype=torch.bfloat16)
    out = executor.encode(videos)
    assert out.shape == videos.shape
    assert moves == [
        ("encoder", "cuda:0"),
        ("conv1", "cuda:0"),
        ("encoder", "cpu"),
        ("conv1", "cpu"),
    ]
    assert emptied == [1]


def test_encoding_session_avoids_repeat_transfers_and_cleans_up(monkeypatch: pytest.MonkeyPatch) -> None:
    from fdanyone.model.vae import VaeExecutor

    moves: list[tuple[str, str]] = []
    emptied: list[int] = []
    _patch_cuda_stubs(monkeypatch, emptied)
    executor = VaeExecutor(_FakeVae(moves), ("cuda:0",))  # type: ignore[arg-type]
    videos = torch.zeros((1, 3, 2, 4, 4), dtype=torch.bfloat16)
    with executor.encoding_session() as encode_vae:
        encode_vae(videos)
        encode_vae(videos)
        assert moves == [("encoder", "cuda:0"), ("conv1", "cuda:0")]
        assert emptied == []
    assert moves == [
        ("encoder", "cuda:0"),
        ("conv1", "cuda:0"),
        ("encoder", "cpu"),
        ("conv1", "cpu"),
    ]
    assert emptied == [1]


def test_partial_encoder_transfer_failure_still_returns_encoder_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from fdanyone.model.vae import VaeExecutor

    moves: list[tuple[str, str]] = []
    emptied: list[int] = []
    _patch_cuda_stubs(monkeypatch, emptied)
    fake = _FakeVae(moves)

    def fail_conv1_to_cuda(device: str) -> _TrackedModule:
        moves.append(("conv1", device))
        if device.startswith("cuda"):
            raise RuntimeError("simulated OOM on conv1")
        return fake.model.conv1

    fake.model.conv1.to = fail_conv1_to_cuda  # type: ignore[method-assign]
    executor = VaeExecutor(fake, ("cuda:0",))  # type: ignore[arg-type]
    videos = torch.zeros((1, 3, 2, 4, 4), dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="simulated OOM"), executor.encoding_session() as encode_vae:
        encode_vae(videos)
    assert ("encoder", "cpu") in moves

    moves.clear()
    with pytest.raises(RuntimeError, match="simulated OOM"):
        executor.encode(videos)
    assert ("encoder", "cpu") in moves
