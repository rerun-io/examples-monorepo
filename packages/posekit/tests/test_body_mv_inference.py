"""Unit tests for per-camera SAM3 video sessions in ``posekit.body_mv_inference``."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from posekit.body_mv_inference import Sam3MVBodyModelConfig, Sam3VideoSegmenter


class _FakeSession:
    """Minimal session stub recording prompts and received frames."""

    def __init__(self, session_id: int) -> None:
        self.session_id: int = session_id
        self.prompts: list[str] = []
        self.frames: list[int] = []


class _FakeProcessor:
    """Minimal Sam3VideoProcessor stand-in."""

    def __init__(self) -> None:
        self.created_sessions: list[_FakeSession] = []

    def init_video_session(self, **_kwargs: object) -> _FakeSession:
        session = _FakeSession(len(self.created_sessions))
        self.created_sessions.append(session)
        return session

    def add_text_prompt(self, *, inference_session: _FakeSession, text: str) -> None:
        inference_session.prompts.append(text)

    def __call__(self, *, images: np.ndarray, device: torch.device, return_tensors: str) -> SimpleNamespace:
        assert return_tensors == "pt"
        marker: int = int(images[0, 0, 0])
        pixel_values = torch.full((1, 3, images.shape[0], images.shape[1]), float(marker), device=device)
        return SimpleNamespace(pixel_values=pixel_values, original_sizes=[(images.shape[0], images.shape[1])])

    def postprocess_outputs(
        self,
        inference_session: _FakeSession,
        model_outputs: dict[str, object],
        *,
        original_sizes: list[tuple[int, int]],
    ) -> dict[str, object]:
        assert model_outputs.get("ok") is True
        h, w = original_sizes[0]
        mask = np.ones((1, h, w), dtype=np.float32)
        box = np.array([[0.0, 0.0, float(w), float(h)]], dtype=np.float32)
        score = np.array([float(inference_session.session_id + 1)], dtype=np.float32)
        return {"masks": mask, "boxes": box, "scores": score}


class _FakeModel:
    """Minimal Sam3VideoModel stand-in."""

    def __call__(self, *, inference_session: _FakeSession, frame: torch.Tensor, reverse: bool) -> dict[str, object]:
        assert reverse is False
        inference_session.frames.append(int(frame[0, 0, 0].item()))
        return {"ok": True}


def _make_segmenter(monkeypatch: pytest.MonkeyPatch) -> tuple[Sam3VideoSegmenter, _FakeProcessor]:
    import posekit.body_mv_inference as mod

    processor = _FakeProcessor()
    model = _FakeModel()

    class _FakeModelCls:
        @staticmethod
        def from_pretrained(*_args: object, **_kwargs: object) -> "_FakeModelCls":
            return _FakeModelCls()

        def to(self, **_kwargs: object) -> _FakeModel:
            return model

    monkeypatch.setattr(mod, "Sam3VideoConfig", SimpleNamespace(from_pretrained=lambda *_a, **_k: SimpleNamespace()))
    monkeypatch.setattr(mod, "Sam3VideoModel", _FakeModelCls)
    monkeypatch.setattr(mod, "Sam3VideoProcessor", SimpleNamespace(from_pretrained=lambda *_a, **_k: processor))

    segmenter = Sam3VideoSegmenter(
        Sam3MVBodyModelConfig(),
        prompt="person",
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    return segmenter, processor


def test_sam3_video_segmenter_isolates_sessions_per_camera(monkeypatch: pytest.MonkeyPatch) -> None:
    segmenter, processor = _make_segmenter(monkeypatch)
    front_0 = np.full((8, 8, 3), 10, dtype=np.uint8)
    left_0 = np.full((8, 8, 3), 20, dtype=np.uint8)
    front_1 = np.full((8, 8, 3), 11, dtype=np.uint8)
    left_1 = np.full((8, 8, 3), 21, dtype=np.uint8)

    seg_f0 = segmenter.segment(front_0, camera_id="FRONT")
    seg_l0 = segmenter.segment(left_0, camera_id="LEFT")
    seg_f1 = segmenter.segment(front_1, camera_id="FRONT")
    seg_l1 = segmenter.segment(left_1, camera_id="LEFT")

    assert len(processor.created_sessions) == 2
    assert processor.created_sessions[0].prompts == ["person"]
    assert processor.created_sessions[1].prompts == ["person"]
    assert processor.created_sessions[0].frames == [10, 11]
    assert processor.created_sessions[1].frames == [20, 21]
    assert seg_f0.scores is not None and seg_f1.scores is not None
    assert seg_l0.scores is not None and seg_l1.scores is not None
    assert float(seg_f0.scores[0]) == float(seg_f1.scores[0]) == 1.0
    assert float(seg_l0.scores[0]) == float(seg_l1.scores[0]) == 2.0


def test_sam3_video_segmenter_release_session_only_drops_target_camera(monkeypatch: pytest.MonkeyPatch) -> None:
    segmenter, processor = _make_segmenter(monkeypatch)
    frame = np.full((8, 8, 3), 5, dtype=np.uint8)

    segmenter.segment(frame, camera_id="FRONT")
    segmenter.segment(frame, camera_id="LEFT")
    segmenter.release_session("FRONT")
    segmenter.segment(frame, camera_id="LEFT")
    segmenter.segment(frame, camera_id="FRONT")

    assert len(processor.created_sessions) == 3
    assert processor.created_sessions[1].frames == [5, 5]
    assert processor.created_sessions[2].frames == [5]
