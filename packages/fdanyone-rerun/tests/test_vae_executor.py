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


def test_each_view_is_handed_over_as_soon_as_its_video_is_written(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The second view fails to encode: the first one was reported before that, and its frames went where ``keep_frames`` put them."""
    from fractions import Fraction

    from fdanyone.model import vae as vae_module
    from fdanyone.model.denoise import VIEW_HOOKS

    events: list[tuple[str, int]] = []

    def encode_h264(_frames, _fps, path, **_settings):
        if path.stem == "01":
            raise RuntimeError("no encoder left")
        path.write_bytes(b"video")
        return path

    def decode(_self, latents, sink, **_settings):
        return tuple(sink(index, torch.zeros((1, 2, 2, 3), dtype=torch.uint8)) for index in range(len(latents)))

    monkeypatch.setattr(vae_module, "encode_h264", encode_h264)
    monkeypatch.setattr(vae_module.VaeExecutor, "_decode_and_publish", decode)
    VIEW_HOOKS.append(lambda view, video: events.append((video.read_bytes().decode(), view)))
    executor = vae_module.VaeExecutor.__new__(vae_module.VaeExecutor)
    try:
        ((path, kept),) = executor.publish_targets(torch.zeros(1), tmp_path / "ok", Fraction(25), keep_frames=lambda frames: frames + 1)
        assert path.is_file() and kept is not None and int(kept.sum()) == 12
        with pytest.raises(RuntimeError, match="no encoder left"):
            executor.publish_targets(torch.zeros(2), tmp_path / "bad", Fraction(25), keep_frames=lambda _frames: None)
    finally:
        VIEW_HOOKS.clear()
    assert events == [("video", 0), ("video", 0)]
