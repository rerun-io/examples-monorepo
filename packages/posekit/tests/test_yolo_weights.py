"""Where the YOLO detector takes its checkpoint from."""

from pathlib import Path

import pytest

from posekit.models.yolo import YoloDetectorConfig, resolve_weights


def test_only_the_default_checkpoint_comes_from_our_repository(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Any other name is Ultralytics' to resolve, and a file is taken as it is."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda _repo, name, **_: f"/cache/{name}")
    assert resolve_weights(YoloDetectorConfig().weights) == "/cache/weights/yolo/yolo12x.pt"
    assert resolve_weights("yolo11n.pt") == "yolo11n.pt"
    assert resolve_weights(Path("data/weights/yolo/yolo12x.pt")) == "data/weights/yolo/yolo12x.pt"
    (tmp_path / "yolo12x.pt").touch()
    assert resolve_weights("yolo12x.pt") == "yolo12x.pt"
