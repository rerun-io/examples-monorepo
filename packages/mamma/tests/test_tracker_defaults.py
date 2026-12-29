"""The tracker configuration MAMMA runs."""

from pathlib import Path

from posekit.models import YoloDetectorConfig

from mamma.engine.presets import mamma_tracker


def test_default_detector_is_yolov12x() -> None:
    """MAMMA's default person detector is YOLOv12-X from the package's weights (RT-DETR at 0.5 scrambled multi-person bootstraps)."""
    detector = mamma_tracker().detector
    assert isinstance(detector, YoloDetectorConfig) and Path(detector.weights) == Path("data/weights/yolo/yolo12x.pt")
