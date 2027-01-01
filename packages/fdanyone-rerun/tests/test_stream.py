"""The streamer's phase logic and its layouts (motion, body, diffusion, result, training, person), without a GPU."""

import math
import time
import weakref
from collections.abc import Callable
from pathlib import Path

import pytest
import rerun as rr
import torch

from fdanyone.errors import RunCancelled
from fdanyone_rerun.core import RunConfig, StageRecord, ViewLayout, ViewsRun
from fdanyone_rerun.outputs import CameraRecord, CameraRig
from fdanyone_rerun.person4d import PersonSummary, TrainedPerson
from fdanyone_rerun.previews import preview_latent_index
from fdanyone_rerun.rerun_log import (
    body_blueprint,
    diffusion_blueprint,
    grid_columns,
    motion_blueprint,
    person_blueprint,
    person_eye,
    result_blueprint,
    training_blueprint,
)
from fdanyone_rerun.stream import GENERATION_STAGE, RunStreamer


def _streamer(tmp_path: Path, video: Path | None = None, segment: str | None = None, *, started: bool = False) -> RunStreamer:
    """A streamer whose layers go to ``tmp_path/layers`` (no viewer, no catalog); ``started``: its base layer open, as
    :meth:`RunStreamer.run` leaves it when upstream's stages begin."""
    from simplecv.run_record import start_run

    from fdanyone_rerun.layers import BASE, LayerTarget, RunLayers
    from fdanyone_rerun.rerun_log import DETECT_LAYOUT

    (tmp_path / "clip.mp4").write_bytes(b"not a video: the stubbed runs only hash it")
    config = RunConfig(video=video or tmp_path / "clip.mp4", layout=ViewLayout(views_per_layer=12), run_id="0a1b2c", scratch_dir=tmp_path)
    target = LayerTarget(output_dir=tmp_path / "layers", dataset="fdanyone-rerun-test", catalog_url=None)
    layers = RunLayers(segment or config.segment, target, lambda _stream: [], start_run(config, source=Path(__file__)))
    streamer = RunStreamer(config, layers, previews=False)
    if started:
        streamer._begin(BASE, DETECT_LAYOUT)
    return streamer


def _layer_chunks(tmp_path: Path) -> dict[str, list]:
    """Every layer file's chunks, by layer."""
    from rerun.chunk import RrdReader

    return {path.stem: RrdReader(path).stream().to_chunks() for path in sorted((tmp_path / "layers").glob("*/*.rrd"))}


def _ring_poses(count: int, pitches: tuple[int, ...] = (15,), start_yaw: float = 0.0, span: float = 360.0) -> list[tuple[int, float, int]]:
    """``(layer, yaw, pitch)`` of every view, in upstream's order: ring by ring."""
    return [(layer, start_yaw + span * index / count, pitch) for layer, pitch in enumerate(pitches) for index in range(count)]


def _rig(poses: list[tuple[int, float, int]]) -> CameraRig:
    cameras: list[CameraRecord] = [
        CameraRecord(
            camera_id=view,
            layer_index=layer,
            pitch=pitch,
            yaw=yaw,
            K=[[900.0, 0.0, 352.0], [0.0, 900.0, 640.0], [0.0, 0.0, 1.0]],
            camera_to_world=[
                [1.0, 0.0, 0.0, 2.5 * math.sin(math.radians(yaw))],
                [0.0, 1.0, 0.0, 0.9 + 2.5 * math.tan(math.radians(pitch))],
                [0.0, 0.0, 1.0, 2.5 * math.cos(math.radians(yaw))],
                [0.0, 0.0, 0.0, 1.0],
            ],
            image_width=704,
            image_height=1280,
            video=f"videos/{view:02d}.mp4",
            skeleton_video=f"skeletons/{view:02d}.mp4",
        )
        for view, (layer, yaw, pitch) in enumerate(poses)
    ]
    return CameraRig(camera_model="OPENCV", cameras=cameras, front_camera_ids=[0])


@pytest.mark.parametrize("num_views", [6, 12, 24])
def test_layouts_build_for_every_rig(num_views: int) -> None:
    rig: CameraRig = _rig(_ring_poses(num_views))
    layouts = (
        motion_blueprint(),
        body_blueprint(),
        diffusion_blueprint(num_views),
        result_blueprint(num_views),
        training_blueprint(),
        person_blueprint(rig),
    )
    for blueprint in layouts:
        assert isinstance(blueprint, rr.blueprint.Blueprint)


THREE_RINGS: list[tuple[int, float, int]] = _ring_poses(16, (-10, 15, 35))
FRONT_HALF: list[tuple[int, float, int]] = _ring_poses(12, (0, 30), start_yaw=-90.0, span=180.0)


@pytest.mark.parametrize(
    ("poses", "front", "side"),
    [
        (_ring_poses(6), (0.0, 15), (60.0, 15)),
        (_ring_poses(24), (0.0, 15), (90.0, 15)),
        (THREE_RINGS, (0.0, 15), (90.0, 15)),
        (FRONT_HALF, (0.0, 0), (75.0, 0)),
    ],
)
def test_the_front_and_side_views_are_found_by_direction(poses: list[tuple[int, float, int]], front: tuple[float, int], side: tuple[float, int]) -> None:
    """View 0 faces the person on a full circle only: on the front half it stands at the person's side."""
    rig: CameraRig = _rig(poses)
    for wanted, yaw in ((front, 0.0), (side, 90.0)):
        view = rig.cameras[rig.nearest_view(yaw)]
        assert (view.yaw, view.pitch) == wanted


@pytest.mark.parametrize("poses", [_ring_poses(6), THREE_RINGS, FRONT_HALF])
def test_the_person_is_seen_from_the_front(poses: list[tuple[int, float, int]]) -> None:
    eye: tuple[float, float, float] = person_eye(_rig(poses))
    assert eye[2] > 1.5 and abs(eye[0]) <= eye[2], "within 45 degrees of the front, which is +Z here"
    assert eye[1] >= 0.9, "not below the person's middle"


@pytest.mark.parametrize(("num_views", "columns"), [(6, 6), (12, 6), (24, 12), (48, 16)])
def test_the_view_grid_has_a_ring_per_row(num_views: int, columns: int) -> None:
    assert grid_columns(num_views) == columns


def test_generation_stage_closes_the_base_layer_and_opens_denoise(tmp_path: Path) -> None:
    streamer = _streamer(tmp_path, started=True)
    streamer.on_stage(GENERATION_STAGE, 0.45, StageRecord())
    streamer.on_step(0, None, torch.zeros(6, 48, 31, 2, 2))  # RCP proposals: nothing to preview
    streamer.on_step(0, (0, 1), torch.zeros(2, 48, 31, 2, 2))  # previews off: nothing decoded
    streamer.layers.close("denoise")
    layers = _layer_chunks(tmp_path)
    assert set(layers) == {"base", "denoise"}
    assert any(str(chunk.entity_path) == "/__properties/run_base" for chunk in layers["base"]), "a closed layer carries its run record"


def test_stop_cancels_at_the_next_callback(tmp_path: Path) -> None:
    streamer = _streamer(tmp_path)
    streamer.stop.set()
    with pytest.raises(RunCancelled):
        streamer.on_stage("Generating target-view videos", 0.45, StageRecord())
    with pytest.raises(RunCancelled):
        streamer.on_step(1, (0,), torch.zeros(1, 48, 31, 2, 2))


def test_previews_show_the_middle_latent_frame() -> None:
    # 121 frames -> 31 latent frames; frame 15 decodes to pixel frame 60, the middle of the clip.
    assert preview_latent_index(31) == 15


def _summary() -> TrainedPerson:
    summary = PersonSummary(steps=10, it_per_s=5.0, rows=100, asog_rows=90, asog_bytes=1000, peak_gpu_bytes=1, seconds={"train": 2.0})
    return TrainedPerson(summary=summary, asog=b"", fps=25.0)


def _fake_run(monkeypatch: pytest.MonkeyPatch, log_cameras: Callable[..., None], train_person: Callable[..., TrainedPerson | None]) -> list[Path]:
    """``RunStreamer.run`` with the views, the camera logging and the training replaced."""
    from fdanyone_rerun import stream
    from fdanyone_rerun.outputs import GenerationRecord, InputRecord, MotionRecord, RunMetadata

    metadata = RunMetadata(
        input=InputRecord(filename="clip.mp4", fps="25/1", start_time_seconds=0.0, num_frames=121, width=704, height=1280),
        motion=MotionRecord(method="GVHMR"),
        generation=GenerationRecord(
            seed=0,
            attention_backend="sdpa",
            inference_steps=4,
            elapsed_seconds={"target_denoise": 0.5},
            total_elapsed_seconds=1.0,
            peak_vram_allocated_bytes=0,
            peak_vram_reserved_bytes=0,
        ),
    )
    run_dirs: list[Path] = []

    def run_views(config: RunConfig, output_dir: Path, *, on_stage: Callable[..., None], **_: object) -> ViewsRun:
        on_stage("Recovering human motion with GVHMR", 0.15, StageRecord())
        on_stage(GENERATION_STAGE, 0.45, StageRecord())
        output_dir.mkdir()  # upstream publishes its run directory there
        run_dirs.append(output_dir)
        return ViewsRun(metadata=metadata, views=[])

    monkeypatch.setattr(stream, "run_views", run_views)
    monkeypatch.setattr(stream, "read_camera_rig", lambda output_dir: _rig(_ring_poses(12)))
    monkeypatch.setattr(stream, "log_cameras", log_cameras)
    monkeypatch.setattr(stream, "train_person", train_person)
    monkeypatch.setattr(stream, "require_fused_ssim", lambda: None)
    monkeypatch.setattr(stream, "log_person", lambda person, recording: None)
    return run_dirs


def test_cameras_log_while_the_person_trains(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    from fdanyone_rerun.person4d import PersonConfig

    training = threading.Event()
    logged = threading.Event()

    def log_cameras(rig: object, output_dir: Path, recording: rr.RecordingStream) -> None:
        assert training.wait(timeout=10), "the cameras were logged before training started, not beside it"
        logged.set()

    def train_person(output_dir: Path, config: PersonConfig, recording: rr.RecordingStream, **_: object) -> TrainedPerson:
        training.set()
        return _summary()

    _fake_run(monkeypatch, log_cameras, train_person)
    streamer = _streamer(tmp_path)
    streamer.person = PersonConfig()
    streamer.run()
    assert logged.is_set()  # run() returns only once the cameras are in the recording


def test_a_failed_training_keeps_the_views(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Too little memory for the person: the run still ends well, with the views in the recording and on screen."""
    from fdanyone_rerun import stream
    from fdanyone_rerun.person4d import PersonConfig, PersonObserver
    from fdanyone_rerun.rerun_log import VIEWS_LAYOUT

    logged: list[str] = []
    shown: list[str] = []

    def train_person(*_: object, observer: PersonObserver, **__: object) -> TrainedPerson:
        observer.on_stage("read_and_masks")
        observer.on_stage("init")
        observer.on_stage("prior")
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 5.18 GiB.\nmore")

    _fake_run(monkeypatch, lambda rig, output_dir, recording: logged.append("views"), train_person)
    streamer = _streamer(tmp_path)
    streamer.person = PersonConfig()
    show = streamer._show
    monkeypatch.setattr(streamer, "_show", lambda layout, rig=None: (shown.append(layout), show(layout, rig))[1])
    streamer.run()
    assert logged == ["views"]
    assert streamer.person_error == "CUDA out of memory. Tried to allocate 5.18 GiB."
    assert streamer.person_summary is None
    assert any("the views are kept" in line for line in streamer.messages)
    assert shown[-1] == VIEWS_LAYOUT
    assert {"base", "views", "train"} <= {path.stem for path in (tmp_path / "layers").glob("*/*.rrd")}
    assert streamer.final_layout is not None and stream.stage_layouts(12, None)[-1][0] == VIEWS_LAYOUT


def test_a_run_that_fails_late_keeps_the_views_it_had_finished(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Three of twelve views are finished when the run fails: their videos are in a closed views layer, and it shows them."""
    from fdanyone_rerun import stream

    logged: list[tuple[int, bytes]] = []

    def run_views(config: RunConfig, output_dir: Path, *, on_stage: Callable[..., None], on_view: Callable[[int, Path], None], **_: object) -> ViewsRun:
        on_stage("Recovering human motion with GVHMR", 0.15, StageRecord())
        on_stage(GENERATION_STAGE, 0.45, StageRecord())
        for view in range(3):
            video: Path = tmp_path / f"made-{view}.mp4"
            video.write_bytes(b"%d" % view)
            on_view(view, video)
            video.unlink()  # upstream deletes its scratch directory
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(stream, "run_views", run_views)
    monkeypatch.setattr(stream, "log_view_video", lambda view, video, recording: logged.append((view, video.read_bytes())))
    streamer = _streamer(tmp_path)
    with pytest.raises(torch.OutOfMemoryError):
        streamer.run()
    assert logged == [(0, b"0"), (1, b"1"), (2, b"2")]
    assert streamer.views_kept == 3 and streamer.final_layout is not None
    assert not streamer.layers.is_open("views") and streamer.layers.path("views").is_file()
    assert "3 of 12 views" in streamer.messages[-1]


def test_a_run_that_fails_before_any_view_keeps_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fdanyone_rerun import stream

    def run_views(*_: object, **__: object) -> ViewsRun:
        raise RuntimeError("no person found")

    monkeypatch.setattr(stream, "run_views", run_views)
    streamer = _streamer(tmp_path)
    with pytest.raises(RuntimeError, match="no person found"):
        streamer.run()
    assert streamer.views_kept == 0 and streamer.final_layout is None


def test_a_stop_during_training_still_stops_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fdanyone_rerun.person4d import PersonConfig

    def train_person(*_: object, **__: object) -> TrainedPerson:
        raise RunCancelled("stopped")

    _fake_run(monkeypatch, lambda *args: None, train_person)
    streamer = _streamer(tmp_path)
    streamer.person = PersonConfig()
    with pytest.raises(RunCancelled):
        streamer.run()


def test_a_camera_logging_error_fails_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def log_cameras(rig: object, output_dir: Path, recording: rr.RecordingStream) -> None:
        raise RuntimeError("Mp4Reader failed")

    _fake_run(monkeypatch, log_cameras, lambda *args, **kwargs: None)
    streamer = _streamer(tmp_path)
    with pytest.raises(RuntimeError, match="Mp4Reader failed"):
        streamer.run()


def test_the_source_clip_logs_beside_gvhmr_and_is_in_before_denoising(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    from fractions import Fraction

    import torch

    from fdanyone.video import CanonicalClip
    from fdanyone_rerun import stream

    release = threading.Event()
    logged: list[CanonicalClip] = []

    def log_canonical_clip(clip: CanonicalClip, recording: rr.RecordingStream) -> None:
        assert release.wait(timeout=10)
        logged.append(clip)

    monkeypatch.setattr(stream, "log_canonical_clip", log_canonical_clip)
    streamer = _streamer(tmp_path, started=True)
    clip = CanonicalClip(
        source_path=tmp_path / "input.mp4", source_size_bytes=1, source_mtime_ns=1, fps=Fraction(25), input_rate=Fraction(25),
        start_time=Fraction(0), frames=(), pixels=torch.zeros((1, 3, 4, 4), dtype=torch.uint8),
    )
    streamer.on_stage("Recovering human motion with GVHMR", 0.15, StageRecord(canonical_clip=clip))  # returns while the clip is still being logged
    assert logged == []
    release.set()
    streamer.on_stage(GENERATION_STAGE, 0.45, StageRecord())  # waits for it: the clip's GPU frames are freed before the DiT
    assert logged == [clip]


def test_a_training_run_without_the_ssim_kernel_fails_before_the_views(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fdanyone_rerun import stream
    from fdanyone_rerun.person4d import PersonConfig

    views: list[RunConfig] = []

    def missing_kernel() -> None:
        raise RuntimeError("hexels_mojo.fused_ssim does not import")

    monkeypatch.setattr(stream, "require_fused_ssim", missing_kernel)
    monkeypatch.setattr(stream, "run_views", lambda config, output_dir, **_: views.append(config))
    streamer = _streamer(tmp_path)
    streamer.person = PersonConfig()
    with pytest.raises(RuntimeError, match="fused_ssim"):
        streamer.run()
    assert not views


def test_the_run_refuses_layers_of_another_segment(tmp_path: Path) -> None:
    """The layers are the catalog segment: their id must be the run's segment id."""
    streamer = _streamer(tmp_path, segment="some-other-id")
    with pytest.raises(ValueError, match="segment"):
        streamer.run()


def test_each_stage_leaves_its_layer_with_its_properties_and_no_run_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No JSON outlives the run: upstream's run directory goes; each stage's layer holds its data, its properties and
    its run record, and the final timing sits in the last layer only."""
    from fdanyone_rerun.person4d import PersonConfig

    def train_person(*args: object, observer: object, **kwargs: object) -> TrainedPerson:
        """The person's stages as train_person reports them, with one view's mattes and its prior."""
        observer.on_stage("read_and_masks")  # type: ignore[attr-defined]
        observer.on_matte(0, torch.zeros((5, 64, 32), dtype=torch.uint8))  # type: ignore[attr-defined]
        observer.on_stage("init")  # type: ignore[attr-defined]
        observer.on_stage("prior")  # type: ignore[attr-defined]
        observer.on_prior_view(0, torch.ones(5, 64, 32).half(), torch.zeros(5, 64, 32, 3, dtype=torch.uint8))  # type: ignore[attr-defined]
        observer.on_stage("train")  # type: ignore[attr-defined]
        return _summary()

    run_dirs: list[Path] = _fake_run(monkeypatch, lambda *args: None, train_person)
    monkeypatch.setenv("HOME", str(tmp_path))
    streamer = _streamer(tmp_path, Path("~/clip.mp4"))  # the run reads the path upstream reads: ~ expanded
    streamer.person = PersonConfig()
    streamer.run()

    assert run_dirs and not run_dirs[0].exists() and not run_dirs[0].parent.exists()
    layers = _layer_chunks(tmp_path)
    assert set(layers) == {"base", "denoise", "views", "mattes", "prior", "train", "asog"}
    groups = {layer: {str(chunk.entity_path).removeprefix("/__properties/") for chunk in chunks if str(chunk.entity_path).startswith("/__properties/")}
              for layer, chunks in layers.items()}  # fmt: skip
    assert {"input", "run_base"} <= groups["base"] and {"capture", "episode", "generation", "run_views"} <= groups["views"]
    assert {"person", "timing", "run_asog"} <= groups["asog"] and not any("timing" in found for layer, found in groups.items() if layer != "asog")
    timing: set[str] = {name.split(":")[-1] for chunk in layers["asog"] if str(chunk.entity_path) == "/__properties/timing" for name in chunk.to_record_batch().schema.names}
    assert {"motion_s", "views_target_denoise_s", "views_total_s", "person_s", "person_train_s"} <= timing, timing


def test_the_prior_maps_waiting_for_the_log_are_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each view's maps hold 0.5 GB of GPU memory until they are logged, and MoGe-2 is faster than the log."""
    from fdanyone_rerun import stream
    from fdanyone_rerun.person4d import PersonConfig

    alive: list[weakref.ref[torch.Tensor]] = []
    most: list[int] = []

    def train_person(*args: object, observer: object, **kwargs: object) -> TrainedPerson:
        observer.on_stage("prior")  # type: ignore[attr-defined]
        for view in range(12):
            depth = torch.ones(5, 64, 32).half()
            alive.append(weakref.ref(depth))
            observer.on_prior_view(view, depth, torch.zeros(5, 64, 32, 3, dtype=torch.uint8))  # type: ignore[attr-defined]
            del depth
            most.append(sum(ref() is not None for ref in alive))
        observer.on_stage("train")  # type: ignore[attr-defined]
        return _summary()

    _fake_run(monkeypatch, lambda *args: None, train_person)
    monkeypatch.setattr(stream, "log_prior_view", lambda *args: time.sleep(0.05))
    streamer = _streamer(tmp_path)
    streamer.person = PersonConfig()
    streamer.run()
    assert max(most) <= stream.PRIOR_VIEWS_IN_FLIGHT + 1, most


def test_a_layer_whose_logging_fails_is_never_registered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The matte encode fails on the logging thread: the run fails, and the mattes layer gets no run record (it would
    otherwise register as complete)."""
    from fdanyone_rerun import stream
    from fdanyone_rerun.person4d import PersonConfig

    def train_person(*args: object, observer: object, **kwargs: object) -> TrainedPerson:
        observer.on_stage("read_and_masks")  # type: ignore[attr-defined]
        observer.on_matte(0, torch.zeros((5, 64, 32), dtype=torch.uint8))  # type: ignore[attr-defined]
        observer.on_stage("init")  # type: ignore[attr-defined]
        observer.on_stage("train")  # type: ignore[attr-defined]
        return _summary()

    def broken(*args: object) -> None:
        raise RuntimeError("matte encode failed")

    _fake_run(monkeypatch, lambda *args: None, train_person)
    monkeypatch.setattr(stream, "log_matte", broken)
    streamer = _streamer(tmp_path)
    streamer.person = PersonConfig()
    with pytest.raises(RuntimeError, match="matte encode failed"):
        streamer.run()
    from rerun.chunk import RrdReader

    (mattes,) = (tmp_path / "layers").glob("*/mattes.rrd")
    try:
        entities: set[str] = {str(chunk.entity_path) for chunk in RrdReader(mattes).stream().to_chunks()}
    except ValueError:  # nothing reached the file before the layer was abandoned
        entities = set()
    assert "/__properties/run_mattes" not in entities
