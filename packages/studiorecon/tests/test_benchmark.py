"""The benchmark files and the table."""

import dataclasses
from pathlib import Path

import pytest

pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")

from studiorecon.apis.benchmark import made_layers, table  # noqa: E402
from studiorecon.apis.run import PeopleWay  # noqa: E402
from studiorecon.benchmark_file import read_benchmark, read_scene  # noqa: E402
from studiorecon.clip import Scene  # noqa: E402
from studiorecon.contract import Report, Score  # noqa: E402

BENCHMARKS: Path = Path(__file__).parents[1] / "benchmarks"


def test_the_benchmark_files_hold_out_what_they_say() -> None:
    harmony, form_hoi = (read_benchmark(BENCHMARKS / f"{name}.toml", Path("data")).scenes for name in ("public", "form_hoi"))
    assert [scene.name for scene in harmony] == ["sword", "karate", "grappling"]
    for scene in harmony + form_hoi:
        assert not set(scene.cameras) & set(scene.held_out)
        assert scene.window[1] - scene.window[0] == 121
    authors = {scene.name: scene.authors_camera.name for scene in harmony if scene.authors_camera is not None}
    assert authors == {"sword": "rig_11/cam_00", "karate": "rig_14/cam_00"}
    recordings = {scene.rrd for scene in form_hoi}
    assert len(recordings) == 3
    for rrd in recordings:
        assert sorted(scene.held_out[0] for scene in form_hoi if scene.rrd == rrd) == [f"rig_{rig:02d}/cam_00" for rig in range(4)]


def test_an_unknown_field_names_the_file(tmp_path: Path) -> None:
    (tmp_path / "bad.toml").write_text((BENCHMARKS / "public.toml").read_text() + 'heldout = ["rig_02/cam_00"]\n')
    with pytest.raises(ValueError, match="bad.toml"):
        read_benchmark(tmp_path / "bad.toml", tmp_path)


def test_a_field_of_view_wider_than_ours_is_refused(tmp_path: Path) -> None:
    (tmp_path / "wide.toml").write_text((BENCHMARKS / "public.toml").read_text().replace("0.882", "1.1"))
    with pytest.raises(ValueError, match="field of view"):
        read_benchmark(tmp_path / "wide.toml", tmp_path)


@pytest.mark.parametrize("hidden", ["rig_11/cam_00", "rig_03/cam_00"])
def test_a_scene_file_that_gives_a_hidden_camera_to_the_stages_is_refused(tmp_path: Path, hidden: str) -> None:
    (tmp_path / "leak.toml").write_text((BENCHMARKS / "public.toml").read_text().replace('"rig_09/cam_00"]', f'"rig_09/cam_00", "{hidden}"]', 1))
    with pytest.raises(ValueError, match=f"{hidden}.* are held out and input cameras"):
        read_scene(tmp_path / "leak.toml", tmp_path, "sword")


def test_a_stage_gets_a_scene_by_name_without_its_held_out_cameras() -> None:
    scene, seed = read_scene(BENCHMARKS / "public.toml", Path("data"), "karate")
    assert type(scene) is Scene and "rig_05" not in repr(scene) and seed == 0
    assert "rig_14" not in repr(scene) and "authors" not in repr(scene)
    assert scene.cameras[1] == "rig_03/cam_00" and scene.max_side == 1280
    assert scene.caption.startswith("The scene depicts the inside of a karate school,") and "\n" not in scene.caption
    assert scene.rrd == Path("data/harmony4d/base/harmony4d__train__09_karate__005_karate.rrd")
    with pytest.raises(ValueError, match="'judo'"):
        read_scene(BENCHMARKS / "public.toml", Path("data"), "judo")


def test_the_table_averages_the_turns_of_a_rig_and_marks_the_papers_numbers() -> None:
    def report(scene: str, psnr: float) -> Report:
        score = Score("rig_00/cam_00", "mean_colour", "full", psnr, 0.5, 0.25, 121, None, 0.0, "rig_01/cam_00", 2 * psnr, 1.0)
        return Report(scene, "abc", 0, 121, (960, 540), (0, 2), {1: "no start points"}, {"room": 29.4}, (score,))

    scenes = [Scene(name, Path(rrd), ("a", "b"), (0, 1), (0, 1)) for name, rrd in (("ball-front", "x"), ("ball-back", "x"), ("sword", "y"))]
    lines = table(scenes, [report("ball-front", 10.0), report("ball-back", 20.0), report("sword", 12.0)]).splitlines()
    assert lines[2] == "| ball | full | mean_colour | 15.00 | 0.500 | 0.250 | - | 0.000 | 20 to 40 deg | 2 | 242 |"
    assert lines[3].startswith("| sword | not stated | StudioRecon, as published | 20.14 | 0.648 | 0.206 |")
    assert lines[4].startswith("| sword | full | mean_colour | 12.00 |")
    assert lines[5].startswith("| sword | note | the room's defaults were first tuned on these held-out cameras |")
    assert "- sword: trained at abc, seed 0; people in the model 0, 2; not in it: 1 (no start points); room 29 s" in lines
    assert "tuned" not in "".join(lines[2:4])
    assert "not run by us" in "".join(lines) and "half-size re-encoded copy" in "".join(lines)
    assert "published" not in table(scenes[:2], [report("ball-front", 10.0), report("ball-back", 20.0)])


def test_the_authors_camera_has_rows_of_its_own_and_changes_no_other_row() -> None:
    def score(camera: str, psnr: float) -> Score:
        return Score(camera, "ours", "full", psnr, 0.5, 0.25, 121, None, 0.0, "rig_01/cam_00", psnr, 1.0)

    scenes = [Scene("sword", Path("y"), ("a", "b"), (0, 1), (0, 1))]
    without = Report("sword", "abc", 0, 121, (1280, 720), (0,), {}, {}, (score("rig_03/cam_00", 12.0), score("rig_05/cam_00", 14.0)))
    old = table(scenes, [without]).splitlines()
    new = table(scenes, [dataclasses.replace(without, authors_camera=(score("rig_11/cam_00", 16.0),))]).splitlines()
    assert [line for line in new if line and line in old] == [line for line in old if line]
    assert [line for line in new if "rig_11/cam_00" in line and line.startswith("|")] == [
        "| sword | full, authors' camera rig_11/cam_00 | StudioRecon, their web video | 18.81 | 0.658 | 0.283 | - | - | 16 deg | 1 | 31 |",
        "| sword | full, authors' camera rig_11/cam_00 | ours | 16.00 | 0.500 | 0.250 | - | 0.000 | 16 deg | 1 | 121 |",
    ]
    assert "AlexNet" in "".join(new) and "web video" not in "".join(old)


@pytest.mark.parametrize(
    ("way", "held", "made"),
    [
        ("free", False, ("people_masks", "joints", "room", "people_w000", "scene_w000")),
        ("body", False, ("people_masks", "room", "bodies", "people_w000")),
        ("body", True, ("people_masks", "room", "bodies", "held", "people_w000")),
    ],
)
def test_the_report_counts_only_the_stages_that_made_these_people(tmp_path: Path, way: PeopleWay, held: bool, made: tuple[str, ...]) -> None:
    """The folder still has the layers of every other way."""
    for layer in ("people_masks", "joints", "room", "bodies", "held", "people_w000", "scene_w000"):
        (tmp_path / layer).mkdir()
        (tmp_path / layer / "take.rrd").touch()
    assert made_layers(tmp_path, "take", way, held) == made
