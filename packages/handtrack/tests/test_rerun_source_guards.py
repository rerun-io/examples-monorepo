import numpy as np
import pyarrow as pa
import pytest
from simplecv.catalog_video_reader import VideoSource

from handtrack.data.rerun_source import curated_segments, curation_spans, productive_pass


def test_an_endless_pass_that_yields_nothing_raises_with_the_dataset_and_its_segments() -> None:
    with pytest.raises(ValueError, match=r"gsi: .*no training sample.*\['a', 'b'\]"):
        list(productive_pass(iter(()), "gsi", ["a", "b"], endless=True))


def test_a_pass_that_yields_passes_its_outputs_through() -> None:
    assert list(productive_pass(iter([[{"index": 4}]]), "gsi", ["a"], endless=True)) == [[{"index": 4}]]


def test_a_finite_pass_may_be_empty() -> None:
    assert list(productive_pass(iter(()), "gsi", ["a"], endless=False)) == []


def _ranges(rows: list[tuple[str, int, int]]) -> pa.Table:
    return pa.table({"segment_id": [r[0] for r in rows], "start": pa.array([r[1] for r in rows], pa.int64()), "end": pa.array([r[2] for r in rows], pa.int64())})


def test_a_requested_segment_without_frames_fails_instead_of_dropping_out() -> None:
    # A segment with no base layer has no frame_index range, so Curation.from_source leaves it out.
    with pytest.raises(ValueError, match=r"no frame_index range.*\['gone'\]"):
        curation_spans(_ranges([("a", 0, 599)]), ["a", "gone"], np.random.default_rng(0), reach=0)


def test_curation_spans_keep_the_reach_free_and_skip_only_short_segments() -> None:
    spans = curation_spans(_ranges([("a", 0, 599), ("short", 0, 10)]), ["a", "short"], np.random.default_rng(0), reach=20)
    assert set(spans["segment_id"].to_pylist()) == {"a"}, "a segment shorter than the reach keeps no frame"
    assert min(spans["start"].to_pylist()) >= 20
    # Without an rng (window_curation: a KeyNet stream without a sampled curation) each segment is one span from the reach on.
    whole = curation_spans(_ranges([("a", 0, 599), ("short", 0, 10)]), ["a", "short"], None, reach=20)
    assert list(zip(whole["segment_id"].to_pylist(), whole["start"].to_pylist(), whole["end"].to_pylist(), strict=True)) == [("a", 20, 599)]


def test_a_producer_without_any_segment_left_fails_with_the_dataset_and_the_requested_segments() -> None:
    # Every requested segment shorter than the reach leaves an empty curation; the producers read listed[0] for the mesh faces.
    # (No curation and no segments stands in for it here: building a Curation needs a catalog.)
    with pytest.raises(ValueError, match=r"gsi: no segment to read"):
        curated_segments("gsi", None, [])


def test_training_finish_drops_extreme_circle_targets_but_keeps_presence() -> None:
    import torch

    from handtrack.data.augment import DetNetAugment
    from handtrack.data.rerun_source import training_finish
    from handtrack.data.stream import empty_detnet_samples

    samples = empty_detnet_samples(4, torch.device("cpu"))
    # Present hands (cx, cy, r): a normal circle; one 0.6 image widths wide (a hand at a fisheye lens); centres 0.7 widths off either side.
    samples.circle[:, 1] = torch.tensor([[0.5, 0.5, 0.1], [0.5, 0.5, 0.6], [-0.7, 0.5, 0.1], [1.7, 0.5, 0.1]])
    samples.presence[:, 1] = 1.0
    samples.circle_mask[:, 1] = True
    samples.presence_mask[:] = True
    batch = training_finish(DetNetAugment(enabled=False))(samples, torch.Generator().manual_seed(0))
    assert batch.circle_mask.tolist() == [[False, True]] + [[False, False]] * 3
    assert batch.presence.tolist() == [[0.0, 1.0]] * 4 and bool(batch.presence_mask.all())


class _Stream:
    """The dataloader's samples, every pass the same ``samples``; a pass beyond the third fails (the guard did not fire)."""

    samples: list[dict] = []
    passes: int = 0

    def __init__(self, *args: object, **kwargs: object) -> None:
        type(self).passes = 0

    def set_epoch(self, seed: int) -> None:
        type(self).passes += 1
        assert type(self).passes <= 3, "the endless producer kept passing over a segment that yields nothing"

    def __iter__(self):
        return iter(self.samples)


def _frames(cameras: int, frame: int, shape: tuple[int, int]) -> dict:
    import torch
    from simplecv.rerun_dataloader import KeyedFrame

    return {f"cam{c}": KeyedFrame("s", frame, torch.zeros(shape, dtype=torch.uint8)) for c in range(cameras)}


def test_an_endless_detnet_producer_whose_every_frame_loses_its_labels_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """HO-Cap frames without keypoints in any camera: every image is invalid, so the first pass yields nothing and the producer raises."""
    import torch
    from rerun.catalog import DatasetEntry

    import handtrack.data.rerun_source as rerun_source
    from handtrack.data.label_fields import LabelColumns

    spec = rerun_source.source_spec("dataforge.full.hocap", 0)
    cameras = spec.cameras
    columns = LabelColumns(uv=tuple(f"{c}/pinhole/coco133_uv:Points2D:positions" for c in cameras),
                           uv_weight=tuple(f"{c}/pinhole/coco133_uv:simplecv.KeypointConfidence2D:confidences" for c in cameras), confidence=None, score=None,
                           mano=("/world/gt/hands/left/mano:translation", "/world/gt/hands/right/mano:translation"), xyz=None, xyz_weight=None,
                           rig_translation=None, rig_rotation=None, meshes=None)
    statics = pa.table({f"{c}/pinhole:Pinhole:resolution": [[[640.0, 480.0]]] for c in cameras})
    setup = rerun_source.FieldLabels(["s"], columns, {}, {}, {"s": statics}, None)
    _Stream.samples = [_frames(len(cameras), f, (480, 640)) | dict.fromkeys(columns.all(), (np.zeros(0, dtype=np.float32),)) for f in range(3)]
    monkeypatch.setattr(rerun_source, "field_labels", lambda *args, **kwargs: setup)
    monkeypatch.setattr(rerun_source, "RerunIterableDataset", _Stream)
    monkeypatch.setattr(rerun_source, "DataSource", lambda *args, **kwargs: None)
    monkeypatch.setattr(rerun_source, "video_source", lambda dataset, path: VideoSource(path, {}))  # the fake dataset has no schema
    monkeypatch.setattr(rerun_source, "dataset_clock", lambda dataset, clock: clock)
    producer = rerun_source.nvdec_producer(spec, ["s"], dataset=object.__new__(DatasetEntry), device=torch.device("cpu"), endless=True)
    with pytest.raises(ValueError, match=r"dataforge.full.hocap: .*no training sample.*\['s'\]"):
        next(producer(0))


def test_an_endless_keynet_producer_whose_every_crop_is_rejected_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """UmeTrack frames with both hands posed in view: every image carries labels and is cut, but the cut keeps no crop (the crop rules
    reject them all), so the first pass yields nothing and the producer raises."""
    import rerun.experimental.dataloader as dataloader
    import torch
    from rerun.catalog import DatasetEntry

    import handtrack.data.keynet_rerun as keynet_rerun
    import handtrack.data.rerun_source as rerun_source
    from handtrack.data.catalog import UMETRACK_LAYOUT, hand_columns
    from handtrack.data.label_fields import HandStatics
    from handtrack.data.stream import KeyNetAugment, empty_keynet_samples
    from handtrack.geometry.camera import CameraRig
    from handtrack.geometry.letterbox import letterbox_for
    from handtrack.hand.pose import generic_hand_model

    columns = hand_columns(UMETRACK_LAYOUT)
    cameras: int = len(UMETRACK_LAYOUT.cameras)
    rig = CameraRig(names=UMETRACK_LAYOUT.cameras, image_size=torch.tensor([[640.0, 480.0]] * cameras), cam_from_rig=torch.eye(4).expand(cameras, 4, 4).clone(),
                    focal=torch.tensor([[300.0, 300.0]] * cameras), principal=torch.tensor([[320.0, 240.0]] * cameras), fisheye62=None)
    hands = {"s": HandStatics(rig, (letterbox_for(640, 480),) * cameras, (0.0,) * cameras, generic_hand_model())}
    setup = rerun_source.FieldLabels(["s"], columns, {}, hands, {}, None)
    pose: dict[str, np.ndarray] = {columns.rig_rotation: np.array([0.0, 0.0, 0.0, 1.0]), columns.rig_translation: np.zeros(3), str(columns.untracked): np.zeros(1)}
    for side, x in ((0, -0.05), (1, 0.05)):  # both hands 0.4 m in front of every camera, confidence 1: UmeTrack labels the image
        pose |= {columns.confidence[side]: np.ones(1), columns.joint_angles[side]: np.zeros(22), columns.wrist_rotation[side]: np.array([0.0, 0.0, 0.0, 1.0]),
                 columns.wrist_translation[side]: np.array([x, 0.0, 0.4])}
    windowed = set(columns.keynet_windowed())
    values = {c: (v.astype(np.float32),) * (4 if c in windowed else 1) for c, v in pose.items()}
    _Stream.samples = [_frames(cameras, f, (480, 640)) | values for f in range(20, 23)]
    cut: list[int] = []

    def no_crops(*args: object, **kwargs: object):
        cut.append(1)
        return empty_keynet_samples(0, torch.device("cpu"))

    monkeypatch.setattr(keynet_rerun, "field_labels", lambda *args, **kwargs: setup)
    monkeypatch.setattr(keynet_rerun, "window_curation", lambda *args, **kwargs: None)
    monkeypatch.setattr(keynet_rerun, "perspective_keynet_samples", no_crops)
    monkeypatch.setattr("handtrack.data.rerun_source.video_source", lambda dataset, path: VideoSource(path, {}))  # the fake dataset has no schema
    monkeypatch.setattr("handtrack.data.rerun_source.dataset_clock", lambda dataset, clock: clock)
    monkeypatch.setattr(dataloader, "RerunIterableDataset", _Stream)
    monkeypatch.setattr(dataloader, "DataSource", lambda *args, **kwargs: None)
    cuts = keynet_rerun.stream_cuts("dataforge.full.umetrack", 0, ["s"], dataset=object.__new__(DatasetEntry), device=torch.device("cpu"), augments=[KeyNetAugment()],
                                    seed=0, endless=True)
    with pytest.raises(ValueError, match=r"dataforge.full.umetrack: .*no training sample.*\['s'\]"):
        next(cuts(0))
    assert len(cut) == cameras  # one pass: every camera of the one group reached the cut


def _passes(failures: list[str | None], yields_before_failing: int = 0):
    """Pass ``seed`` yields ``seed`` once; while ``failures`` holds a message it first yields ``yields_before_failing`` items, then raises
    it (``None`` in ``failures``: that pass completes)."""
    def one_pass(seed: int):
        message: str | None = failures.pop(0) if failures else None
        if message is None:
            yield seed
            return
        for _ in range(yields_before_failing):
            yield -1
        raise RuntimeError(message)
    return one_pass


DROPPED: str = "DataFusion error: h2 protocol error: error reading a body from connection"


def test_retrying_passes_survives_a_dropped_stream_and_starts_the_next_pass() -> None:
    from handtrack.data.rerun_source import retrying_passes

    assert list(retrying_passes(_passes([DROPPED]), range(3), "d", backoff=(0.0, 0.0))) == [1, 2]


def test_retrying_passes_raises_other_errors_and_one_failure_past_the_backoff() -> None:
    from handtrack.data.rerun_source import retrying_passes

    with pytest.raises(RuntimeError, match="no such dataset"):
        list(retrying_passes(_passes(["no such dataset"]), range(3), "d", backoff=(0.0,)))
    with pytest.raises(RuntimeError, match="transport error"):  # two retries, then the third failure in a row raises
        list(retrying_passes(_passes(["transport error"] * 3), range(5), "d", backoff=(0.0, 0.0)))
    assert list(retrying_passes(_passes(["transport error"] * 2), range(3), "d", backoff=(0.0, 0.0))) == [2]


def test_only_a_complete_pass_resets_the_retry_count() -> None:
    from handtrack.data.rerun_source import retrying_passes

    # Passes that yield and then fail still count: a block that always fails after one good chunk cannot retry forever.
    with pytest.raises(RuntimeError, match="transport error"):
        list(retrying_passes(_passes(["transport error"] * 3, yields_before_failing=1), range(9), "d", backoff=(0.0, 0.0)))
    # A complete pass between failures starts the count again.
    out = list(retrying_passes(_passes(["transport error", "transport error", None, "transport error", "transport error"]), range(6), "d",
                               backoff=(0.0, 0.0)))
    assert out == [2, 5]


def test_closing_the_stream_ends_a_retry_wait() -> None:
    import threading
    import time

    from handtrack.data.rerun_source import retrying_passes

    stop = threading.Event()
    threading.Timer(0.2, stop.set).start()
    start = time.monotonic()
    assert list(retrying_passes(_passes([DROPPED]), range(3), "d", backoff=(60.0,), stop=stop)) == []
    assert time.monotonic() - start < 5.0, "the 60 s wait ended when the stream closed"
