from unittest.mock import Mock

import httpx
import numpy as np
import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError, RepositoryNotFoundError
from jaxtyping import UInt8
from numpy import ndarray
from torch import Tensor

pytest.importorskip("loopmap", reason="LoopMap requires the monoprior environment")

from loopmap import LoopMapper  # noqa: E402
from loopmap.models.loopmap import LatentReplayInputs  # noqa: E402

from monopriors.models.multiview.loopmap_live import LiveFrameResult, LoopMapLiveConfig, LoopMapLiveStreamer  # noqa: E402
from monopriors.models.multiview.multiview_predictor import LOOPMAP_REPO_ID, CheckpointUnavailableError  # noqa: E402


def frame(index: int) -> UInt8[ndarray, "32 32 3"]:
    return np.full((32, 32, 3), index, dtype=np.uint8)


class FakeLoopMap(torch.nn.Module):
    accelerated_inference = None
    memory_efficient_inference = None

    def __init__(self) -> None:
        super().__init__()
        self.encoded: list[int] = []
        self._accelerated_session: Mock = Mock()
        self.retained: list[str] = []

    def initialize_latent_state(self, images: Tensor) -> LatentReplayInputs:
        self._accelerated_session.reset.reset_mock()
        tokens: Tensor = torch.cat([self.special_tokens(1, 1), self.image_encoder(images)], dim=1)
        return LatentReplayInputs(original_tokens=tokens.unsqueeze(0).bfloat16())

    def image_encoder(self, images: Tensor) -> Tensor:
        assert images.shape[:3] == (1, 1, 3)
        index: int = round(images[0, 0, 0, 0, 0].item() * 255)
        self.encoded.append(index)
        return torch.full((1, 4, 2), float(index))

    def special_tokens(self, batch: int, views: int) -> Tensor:
        tokens: Tensor = torch.zeros(batch * views, 1, 2)
        tokens[0] = -1.0
        return tokens

    def refine_latent_once(
        self, images: Tensor, replay: LatentReplayInputs, latent: Tensor | None, *, retained_outputs: str
    ) -> tuple[list[Tensor], int, Tensor]:
        tokens: Tensor = replay.original_tokens
        self.retained.append(retained_outputs)
        if self.accelerated_inference is not None:
            self._accelerated_session.reset.assert_called_once_with()
        if self.accelerated_inference is not None or self.memory_efficient_inference is not None:
            assert tokens.dtype == torch.bfloat16
        assert torch.equal(tokens[0, :, :1], self.special_tokens(1, images.size(1)))
        assert tokens.size(2) == 5
        return [tokens], 1, tokens

    def decode_refinement(self, images: Tensor, outputs: list[Tensor], start: int) -> tuple[Tensor, Tensor]:
        ids: Tensor = outputs[0][0, :, start, 0].float()
        return ids, ((ids + 2.0) / (ids[-1] + 1.0))[None, :, None, None].expand(1, -1, *images.shape[-2:])


class FakeLoopMapper(LoopMapper):
    def __init__(self) -> None:
        self.model = FakeLoopMap()


def trajectory(ids: Tensor) -> Tensor:
    poses: Tensor = torch.eye(4).repeat(len(ids), 1, 1)
    angles: Tensor = ids * 0.2
    poses[:, 0, 0] = poses[:, 1, 1] = angles.cos()
    poses[:, 1, 0] = angles.sin()
    poses[:, 0, 1] = -angles.sin()
    poses[:, 0, 3] = ids
    return poses


@pytest.fixture(autouse=True)
def cameras(monkeypatch: pytest.MonkeyPatch, stationary: bool) -> None:
    def decode(ids: Tensor, depth: Tensor, *, relative_to_first_view: bool) -> tuple[Tensor, Tensor, Tensor]:
        assert relative_to_first_view
        poses: Tensor = trajectory(torch.zeros_like(ids) if stationary else ids)
        change: Tensor = trajectory(-ids[-1:])[0]
        change[:3, 3] *= 0.3
        poses[:, :3, 3] /= ids[-1] + 1.0
        return (change @ poses)[None], torch.eye(3).repeat(1, len(ids), 1, 1), depth

    monkeypatch.setattr("loopmap.inference.decode_cameras_and_points", decode)


@pytest.fixture
def stationary() -> bool:
    return False


def stream(size: int = 4) -> LoopMapLiveStreamer:
    return LoopMapLiveStreamer(LoopMapLiveConfig(device="cpu", input_size=32, window_size=size), mapper=FakeLoopMapper())


@pytest.mark.parametrize("size", [2, 4])
@pytest.mark.parametrize("stationary", [True, False])
def test_alignment(size: int, stationary: bool) -> None:
    live: LoopMapLiveStreamer = stream(size)
    for index in range(9):
        result: LiveFrameResult = live.step(frame(index))
        torch.testing.assert_close(result.world_T_cam_cv, trajectory(torch.tensor([0 if stationary else index]))[0])
        torch.testing.assert_close(result.depth, torch.full((32, 32), float(index + 2)))
        assert result.sim3_scale == pytest.approx(index + 1)
        assert result.intrinsics[:2, 2].tolist() == [0.5, 0.5]
        assert result.window_size_used == min(index + 1, size)
        assert result.loops_executed == 4


def test_causal_prefix() -> None:
    long, short = stream(), stream()
    results: list[LiveFrameResult] = [long.step(frame(i)) for i in range(5)]
    for i in range(3):
        actual: LiveFrameResult = short.step(frame(i))
        expected: LiveFrameResult = results[i]
        assert torch.equal(actual.depth, expected.depth)
        assert torch.equal(actual.world_T_cam_cv, expected.world_T_cam_cv)
        assert torch.equal(actual.intrinsics, expected.intrinsics)
        assert (actual.frame_index, actual.sim3_scale) == (expected.frame_index, expected.sim3_scale)


def test_cache_and_reset() -> None:
    mapper: FakeLoopMapper = FakeLoopMapper()
    live: LoopMapLiveStreamer = LoopMapLiveStreamer(LoopMapLiveConfig(device="cpu", input_size=32, window_size=4), mapper=mapper)
    for i in range(6):
        live.step(frame(i))
    assert mapper.model.encoded == list(range(6))
    for i in range(6, 9):
        live.step(frame(i))
    assert len(live.window) == len(live.overlap) == 4
    with pytest.raises(ValueError, match="resolution"):
        live.step(np.zeros((16, 32, 3), dtype=np.uint8))
    live.reset()
    assert not live.window and not live.overlap
    assert live.step(frame(0)).frame_index == 0
    live.close()
    assert not live.window and not live.overlap


@pytest.mark.parametrize("error", [LocalEntryNotFoundError, RepositoryNotFoundError])
def test_missing_checkpoint(monkeypatch: pytest.MonkeyPatch, error: type[Exception]) -> None:
    def missing(*args: object, **kwargs: object) -> None:
        if error is RepositoryNotFoundError:
            raise RepositoryNotFoundError("missing", response=httpx.Response(404, request=httpx.Request("GET", "https://example.org")))
        raise error("missing")

    monkeypatch.setattr(LoopMapper, "from_pretrained", missing)
    with pytest.raises(CheckpointUnavailableError, match=LOOPMAP_REPO_ID):
        LoopMapLiveStreamer(LoopMapLiveConfig(device="cpu"))


def test_adaptive_stopping_on_unchanged_tokens() -> None:
    live: LoopMapLiveStreamer = LoopMapLiveStreamer(LoopMapLiveConfig(device="cpu", input_size=32, adaptive_stopping=True), mapper=FakeLoopMapper())
    assert live.step(frame(0)).loops_executed == 2


@pytest.mark.parametrize("field", ["window_size", "loops", "patch_size", "input_size"])
def test_config_bounds(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        LoopMapLiveConfig(**{field: 0})
    with pytest.raises(ValueError, match="input_size"):
        LoopMapLiveConfig(input_size=31)


@pytest.mark.parametrize("mode", ["accelerated_inference", "memory_efficient_inference"])
@pytest.mark.parametrize("adaptive", [False, True])
def test_window_replay(monkeypatch: pytest.MonkeyPatch, mode: str, adaptive: bool) -> None:
    mapper: FakeLoopMapper = FakeLoopMapper()
    monkeypatch.setattr(mapper.model, mode, object())
    config: LoopMapLiveConfig = LoopMapLiveConfig(device="cpu", input_size=32, window_size=2, adaptive_stopping=adaptive)
    live: LoopMapLiveStreamer = LoopMapLiveStreamer(config, mapper=mapper)
    for index in range(3):
        result: LiveFrameResult = live.step(frame(index))
        assert isinstance(result.sim3_scale, float)
    assert mapper.model.encoded == [0, 1, 2]
    assert mapper.model.retained == (["none", "dense"] if adaptive else ["none", "none", "none", "dense"]) * 3


def test_zero_determinant_does_not_collapse_rotation(monkeypatch: pytest.MonkeyPatch) -> None:
    live: LoopMapLiveStreamer = stream()
    live.step(frame(0))
    monkeypatch.setattr(torch.linalg, "det", lambda matrix: matrix.new_zeros(()))
    result: LiveFrameResult = live.step(frame(1))
    torch.testing.assert_close(result.world_T_cam_cv, trajectory(torch.tensor([1]))[0])
