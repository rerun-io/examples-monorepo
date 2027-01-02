"""The command: order, skipping, and the recording that it leaves for a person to open."""

import contextlib
import dataclasses
import os
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from scene_files import SEGMENT, write_benchmark, write_scene_folder
from synthetic_bodies import synthetic_bodies
from synthetic_models import write_models
from synthetic_scene import SyntheticScene, synthetic_scene

pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")

from studiorecon.apis import benchmark, run  # noqa: E402
from studiorecon.apis.run import Config, PeopleWay, Stage, StageName, check_people, check_stages, main, run_stages, scene_stages  # noqa: E402
from studiorecon.clip import Scene  # noqa: E402
from studiorecon.contract import checkpoint_file  # noqa: E402
from studiorecon.people_on_bodies import SkinnedClip  # noqa: E402
from studiorecon.skinned import SkinnedConfig, SkinnedPeople  # noqa: E402

SIZE: tuple[int, int] = (192, 144)


def test_stages_run_in_order_and_only_when_an_output_is_missing(tmp_path: Path) -> None:
    log: list[str] = []

    def write(name: str, *files: str) -> Callable[[], None]:
        def run() -> None:
            log.append(name)
            for file in files:
                (tmp_path / file).touch()

        return run

    stages = (
        Stage("clip", (tmp_path / "clip",), write("clip", "clip")),
        Stage("room", (tmp_path / "room", tmp_path / "room.pt"), write("room", "room", "room.pt")),
        Stage("scene", (tmp_path / "scene",), write("scene", "scene")),
    )
    assert run_stages(stages, ("room", "clip")) == ["clip", "room"] == log
    assert run_stages(stages, ("clip", "room", "scene")) == ["scene"]
    (tmp_path / "room.pt").unlink()  # a layer without its model is not done, and the scene was made from the old one
    assert run_stages(stages, ("clip", "room")) == ["room"]
    assert run_stages(stages, ("clip", "room", "scene")) == ["scene"]
    assert run_stages(stages, ("clip", "room", "scene")) == []


def test_the_views_come_before_the_room_and_can_be_left_out(tmp_path: Path) -> None:
    scene = Scene("take", tmp_path / "source.rrd", ("a", "b"), (0, 8), (0, 8))
    with_views, without = ([stage.name for stage in scene_stages(scene, 0, tmp_path, SEGMENT, generated_room=wanted)] for wanted in (True, False))
    assert with_views.index("masks") < with_views.index("views") < with_views.index("refine") < with_views.index("room")
    assert without == [name for name in with_views if name not in ("views", "refine")]
    unrefined = [stage.name for stage in scene_stages(scene, 0, tmp_path, SEGMENT, generated_room=True, refine=False)]
    assert unrefined == [name for name in with_views if name != "refine"]


def test_people_on_bodies_need_the_bodies_which_make_no_room_old(tmp_path: Path) -> None:
    scene = Scene("take", tmp_path / "source.rrd", ("a", "b"), (0, 8), (0, 8))
    free, body = ([stage.name for stage in scene_stages(scene, 0, tmp_path, SEGMENT, generated_room=True, people=way)] for way in ("free", "body"))
    assert "bodies" not in free and free[-1] == "scene"
    assert "joints" in free and "joints" not in body  # only the free people start from them
    assert body.index("room") < body.index("bodies") < body.index("people")
    assert "scene" not in body  # no viewer shows splats on a skeleton yet
    armed = [stage.name for stage in scene_stages(scene, 0, tmp_path, SEGMENT, generated_room=True, people="body", held=True)]
    assert armed.index("bodies") < armed.index("held") < armed.index("people") and [name for name in armed if name != "held"] == body


@pytest.mark.parametrize(
    ("asked", "way", "held", "message"),
    [
        (Config.__dataclass_fields__["stages"].default, "body", False, None),  # nobody asked for the scene
        (("bodies", "people"), "body", False, None),
        (("bodies", "held", "people"), "body", True, None),
        (("joints", "people", "scene"), "free", False, None),
        (("people", "scene"), "body", False, "scene.*--people body.*no viewer"),
        (("bodies",), "free", False, "bodies.*--people free"),
        (("held",), "body", False, "held.*without --held"),
    ],
)
def test_a_stage_that_the_people_do_not_have_is_refused_when_asked_for(
    tmp_path: Path, asked: tuple[StageName, ...], way: PeopleWay, held: bool, message: str | None
) -> None:
    scene = Scene("take", tmp_path / "source.rrd", ("a", "b"), (0, 8), (0, 8))
    stages = scene_stages(scene, 0, tmp_path, SEGMENT, generated_room=True, people=way, held=held)
    with pytest.raises(ValueError, match=message) if message else contextlib.nullcontext():
        check_stages(asked, stages, way)


def test_held_things_need_bodies(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--held needs --people body"):
        main(Config("take", tmp_path / "none.toml", tmp_path, tmp_path, held=True))


def test_people_made_the_other_way_are_refused(tmp_path: Path) -> None:
    scene = synthetic_scene(frames=4)

    def save(held: bool) -> None:
        people = SkinnedPeople(synthetic_bodies(scene), SkinnedConfig(splats=50, held=held), torch.device("cpu"))
        SkinnedClip.for_clip(people, scene.clip).save(checkpoint_file(tmp_path, "people_w000", SEGMENT))

    check_people(tmp_path, SEGMENT, "free", held=False)  # nothing there yet
    save(held=False)
    check_people(tmp_path, SEGMENT, "body", held=False)
    with pytest.raises(ValueError, match="--people body"):
        check_people(tmp_path, SEGMENT, "free", held=False)
    with pytest.raises(ValueError, match="without --held"):
        check_people(tmp_path, SEGMENT, "body", held=True)
    save(held=True)  # asked for, and nobody holds anything
    check_people(tmp_path, SEGMENT, "body", held=True)
    with pytest.raises(ValueError, match="with --held"):
        check_people(tmp_path, SEGMENT, "body", held=False)


def test_a_stage_that_fails_stops_the_run(tmp_path: Path) -> None:
    def fail() -> None:
        raise ValueError("no people")

    def unreachable() -> None:
        raise AssertionError

    stages = (Stage("people", (tmp_path / "people",), fail), Stage("scene", (tmp_path / "scene",), unreachable))
    with pytest.raises(ValueError, match="no people"):
        run_stages(stages, ("people", "scene"))


def write_take(root: Path, scene: SyntheticScene) -> Path:
    """The source of a scene whose third camera is held out, and an empty run folder for it."""
    write_scene_folder(root / "source", scene, doubtful=(1,))
    shutil.copy(root / "source" / "clip" / f"{SEGMENT}.rrd", root / "source.rrd")
    return root / "runs" / "take"


def cut(scene: SyntheticScene, cameras: slice = slice(None), frames: slice = slice(None)) -> SyntheticScene:
    """The scene in a part of its cameras and frames."""
    clip = scene.clip.select_cameras(range(len(scene.clip.camera_names))[cameras])
    clip = dataclasses.replace(clip, frames=tuple(video[frames] for video in clip.frames), frame_indices=clip.frame_indices[frames])
    people = dataclasses.replace(scene.people, ids=tuple(ids[frames] for ids in scene.people.ids[cameras]))
    return dataclasses.replace(scene, clip=clip, people=people, empty_rgb=scene.empty_rgb[cameras], empty_depth_m=scene.empty_depth_m[cameras])


@pytest.mark.integration
def test_the_command_writes_the_clip_and_one_recording_with_every_layer(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from posekit.multiview_people import layer
    from rerun.chunk import RrdReader

    scene = synthetic_scene(cameras=2, extra=(0.3,), size=SIZE)
    folder = write_take(tmp_path, scene)
    config = Config("take", write_benchmark(tmp_path), tmp_path, tmp_path / "runs", stages=("clip",))
    main(config)
    write_scene_folder(tmp_path / "inputs", cut(scene, cameras=slice(2)), doubtful=(1,))
    shutil.copytree(tmp_path / "inputs" / layer.LAYER, folder / layer.LAYER)
    write_models(folder, SEGMENT, cut(scene, cameras=slice(2)))
    (folder / "generated_room").mkdir()
    shutil.copy(tmp_path / "source.rrd", folder / "generated_room" / f"{SEGMENT}.rrd")  # with the third camera, which is in no other layer
    capsys.readouterr()
    main(config)
    out = capsys.readouterr().out
    assert "clip: done before" in out
    assert "person_01 is doubtful; seen in 4 frames" in out
    assert "people in the model: 0\n" in out and "person_01 is not in the model: no start points" in out

    reader = RrdReader(folder / f"{SEGMENT}.rrd")
    assert [store.recording_id for store in reader.recordings()] == [SEGMENT]
    assert len(reader.blueprints()) == 1
    entities = {chunk.entity_path for chunk in reader.stream().to_chunks()}
    assert "/world/rig_01/cam_00/pinhole/video" in entities and layer.camera_root("rig_00/cam_00") in entities
    assert not any(entity.startswith("/world/rig_02") for entity in entities)  # not an input, and the generated views stay out


@pytest.mark.integration
@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"cameras": (0, 2), "held_out": (1,)}, "clip of .*rig_01"),
        ({"cameras": (0, 2), "held_out": (), "authors_camera": 1}, "clip of .*rig_01"),
        ({"frames": "[0, 7]", "window": "[0, 7]"}, "clip of .*frames"),
        ({"max_side": 96}, "clip of .*192"),
        ({"window": "[0, 4]"}, "people_w000.* frames"),
        ({"seed": 1}, "room.* seed 0, not 1"),
    ],
)
def test_a_folder_of_another_scene_is_refused(tmp_path: Path, changed: dict, message: str) -> None:
    scene = synthetic_scene(cameras=2, extra=(0.3,), size=SIZE)
    folder = write_take(tmp_path, scene)
    inputs = cut(scene, cameras=slice(2))
    write_scene_folder(folder, inputs)
    write_models(folder, SEGMENT, inputs)
    # The scene it was made for; the order of the cameras does not matter.
    run.main(run.Config("take", write_benchmark(tmp_path, cameras=(1, 0)), tmp_path, tmp_path / "runs", stages=("masks",)))
    file = write_benchmark(tmp_path, **changed)
    with pytest.raises(ValueError, match=message):
        run.main(run.Config("take", file, tmp_path, tmp_path / "runs", stages=("masks",)))
    with pytest.raises(ValueError, match=message):
        benchmark.main(benchmark.BenchmarkConfig(file, tmp_path, tmp_path / "runs"))


@pytest.mark.integration
@pytest.mark.parametrize("layer", ["room", "people_w000"])
def test_a_model_that_saw_a_held_out_camera_is_refused(tmp_path: Path, layer: str) -> None:
    scene = synthetic_scene(cameras=2, extra=(0.3,), size=SIZE)
    folder = write_take(tmp_path, scene)
    write_scene_folder(folder, cut(scene, cameras=slice(2)))
    write_models(folder, SEGMENT, cut(scene, cameras=slice(2)))
    write_models(tmp_path / "leak", SEGMENT, cut(scene, cameras=slice(1, 3)))
    shutil.copy(tmp_path / "leak" / layer / f"{SEGMENT}.pt", folder / layer)
    with pytest.raises(ValueError, match=f"{layer}.*other cameras"):
        benchmark.main(benchmark.BenchmarkConfig(write_benchmark(tmp_path), tmp_path, tmp_path / "runs"))
    (folder / layer / f"{SEGMENT}.rrd").unlink()  # the scene stage reads the models only
    with pytest.raises(ValueError, match=f"{layer}.*other cameras"):
        run.main(run.Config("take", write_benchmark(tmp_path), tmp_path, tmp_path / "runs", stages=("scene",)))


@pytest.mark.integration
def test_layers_without_their_clip_are_refused(tmp_path: Path) -> None:
    """Nobody can say which cameras they saw."""
    scene = synthetic_scene(cameras=2, extra=(0.3,), size=SIZE)
    folder = write_take(tmp_path, scene)
    write_models(folder, SEGMENT, cut(scene, cameras=slice(2)))
    with pytest.raises(ValueError, match="must hold one clip"):
        main(Config("take", write_benchmark(tmp_path), tmp_path, tmp_path / "runs", stages=("clip",)))


@pytest.fixture
def second_window(tmp_path: Path) -> tuple[Path, Path]:
    """The folder of a window that has all but a room and a scene, and the older room that the first window of the recording left."""
    scene = synthetic_scene(cameras=2, extra=(0.3,), size=SIZE)
    write_take(tmp_path, scene)
    inputs = cut(scene, cameras=slice(2))
    first, folder = tmp_path / "runs" / "first", tmp_path / "runs" / "take"
    write_models(first, SEGMENT, cut(inputs, frames=slice(0, 4)))
    room = first / "room" / f"{SEGMENT}.pt"
    os.utime(room, (1.0, 1.0))
    write_scene_folder(folder, inputs)
    write_models(folder, SEGMENT, inputs)
    shutil.rmtree(folder / "room")
    for layer in ("clip", "people_masks", "people_w000"):  # in the order of the stages
        (folder / layer / f"{SEGMENT}.rrd").touch()
    (folder / "people_w000" / f"{SEGMENT}.pt").touch()
    return folder, room


@pytest.mark.integration
def test_a_second_window_takes_the_room_of_the_first(tmp_path: Path, second_window: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    from open4dgs.trigs_adapter import TrainedClip

    from studiorecon.apis.run import Config, main
    from studiorecon.scene import join_models

    folder, room = second_window
    before = room.read_bytes()
    config = Config("take", write_benchmark(tmp_path), tmp_path, tmp_path / "runs", stages=("views", "refine", "room", "people", "scene"), room=room)
    main(config)
    out = capsys.readouterr().out
    assert "people: done before" in out and "scene: done before" not in out, "the old room makes no stage old"
    assert (folder / "scene_w000" / f"{SEGMENT}.rrd").exists() and not (folder / "room").exists() and not (folder / "generated_room").exists()
    assert room.read_bytes() == before and room.stat().st_mtime == 1.0, "a given room is only read"
    people = TrainedClip.load(folder / "people_w000" / f"{SEGMENT}.pt", torch.device("cpu"))
    given = TrainedClip.load(room, torch.device("cpu"))
    assert f"{len(join_models(given, people).params['means']):,} Gaussians" in out

    main(config)
    assert "scene: done before" in capsys.readouterr().out
    os.utime(room)  # the room was built again
    main(config)
    assert "people: done before" in (out := capsys.readouterr().out) and "scene: done before" not in out


@pytest.mark.integration
def test_a_given_room_of_other_cameras_or_beside_an_own_room_is_refused(tmp_path: Path, second_window: tuple[Path, Path]) -> None:
    from studiorecon.apis.run import Config, main

    folder, room = second_window
    config = Config("take", write_benchmark(tmp_path), tmp_path, tmp_path / "runs", stages=("scene",), room=room)
    write_models(tmp_path / "other", SEGMENT, cut(synthetic_scene(cameras=2, extra=(0.3,), size=SIZE), cameras=slice(1, 3)))
    write_models(tmp_path / "small", SEGMENT, cut(synthetic_scene(cameras=2, size=(96, 72))))
    for name in ("other", "small"):
        with pytest.raises(ValueError, match="other cameras"):
            main(dataclasses.replace(config, room=tmp_path / name / "room" / f"{SEGMENT}.pt"))
    with pytest.raises(ValueError, match="give <scene folder>/room/<segment>.pt"):
        main(dataclasses.replace(config, room=room.parent))
    write_models(folder, SEGMENT, cut(synthetic_scene(cameras=2, extra=(0.3,), size=SIZE), cameras=slice(2)))
    with pytest.raises(ValueError, match="room of its own"):
        main(config)
    assert not (folder / "scene_w000").exists()
