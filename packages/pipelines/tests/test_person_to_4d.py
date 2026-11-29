"""person_to_4d from a person video: one step, the live CLI's own run (fdanyone-run --train), and what it is asked."""

from pathlib import Path

import pytest


def _option(arguments: tuple[str, ...], name: str) -> str:
    return arguments[arguments.index(name) + 1]


def test_a_video_becomes_the_clis_run_with_every_layer_on_one_segment(tmp_path: Path) -> None:
    """The flow runs what the CLI runs: each stage registers its layer on the run's segment, the last one ``asog``."""
    from pipelines.person_to_4d import flow_steps
    from pipelines.step import Step

    video: Path = tmp_path / "person.mp4"
    (step,) = flow_steps(video=video, clip="pexels-1", seed=7, run_id="0a1b2c", catalog_url="rerun+http://127.0.0.1:1", dataset="d", output_root=tmp_path / "out")
    assert isinstance(step, Step)
    assert (step.name, step.layer, step.dataset, step.segment, [(t.environment, t.task) for t in step.tasks]) == (
        "run", "asog", "d", "pexels-1__v06-seed7-0a1b2c", [("fdanyone-rerun", "fdanyone-run")],
    )  # fmt: skip
    (run,) = step.tasks
    assert "--train" in run.arguments, "the person trains in the same process: upstream's run directory does not outlive it"
    assert (_option(run.arguments, "--run.video"), _option(run.arguments, "--run.seed")) == (str(video), "7")
    assert (_option(run.arguments, "--run.clip"), _option(run.arguments, "--run.run-id")) == ("pexels-1", "0a1b2c"), "the segment id the step checks"
    assert (_option(run.arguments, "--catalog-url"), _option(run.arguments, "--dataset")) == ("rerun+http://127.0.0.1:1", "d")
    assert "--no-previews" not in run.arguments, "the same layers as the CLI, the denoising previews among them"


def test_the_person_trains_with_the_clis_settings_unless_the_flow_names_a_step_count(tmp_path: Path) -> None:
    """PersonConfig is the one place the app's 4D person is set; a short proof run only shortens the schedule."""
    from pipelines.person_to_4d import flow_steps

    (default,) = flow_steps(video=tmp_path / "v.mp4", clip="c", seed=42, run_id="abcdef", catalog_url="u", dataset="d", output_root=tmp_path)[0].tasks
    assert not any(argument.startswith("--person.") for argument in default.arguments)
    (quick,) = flow_steps(video=tmp_path / "v.mp4", clip="c", seed=42, run_id="abcdef", catalog_url="u", dataset="d", output_root=tmp_path, train_steps=500)[0].tasks
    assert (_option(quick.arguments, "--person.train.steps"), _option(quick.arguments, "--person.train.schedule-steps")) == ("500", "None"), (
        "the schedule spans the steps (PersonConfig.with_steps, the app's presets)"
    )


def test_every_output_lands_under_the_output_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pipelines.person_to_4d import flow_steps

    monkeypatch.chdir(tmp_path)
    (run,) = flow_steps(video=Path("v.mp4"), clip="c", seed=1, run_id="abcdef", catalog_url="u", dataset="d", output_root=Path("out"))[0].tasks
    assert _option(run.arguments, "--layers-dir") == str(tmp_path / "out" / "layers")


def test_the_views_are_generated_on_the_layout_the_segment_id_names(tmp_path: Path) -> None:
    from pipelines.person_to_4d import flow_steps

    (run,) = flow_steps(video=tmp_path / "v.mp4", clip="c", seed=1, run_id="abcdef", catalog_url="u", dataset="d", output_root=tmp_path)[0].tasks
    assert (_option(run.arguments, "--run.layout.views-per-layer"), _option(run.arguments, "--run.layout.layer-pitches")) == ("6", "15")


def test_a_clip_name_the_catalog_rejects_stops_the_flow_before_any_task(tmp_path: Path) -> None:
    """fdanyone_rerun.catalog.segment_id rejects it only at registration, after the views are generated."""
    from pipelines.person_to_4d import flow_steps

    for clip in ("MyClip", "my clip", "a/b", "-x", ""):
        with pytest.raises(ValueError, match="lower-case letters, digits and dashes"):
            flow_steps(video=tmp_path / "v.mp4", clip=clip, seed=1, run_id="abcdef", catalog_url="u", dataset="d", output_root=tmp_path)
    with pytest.raises(ValueError, match="6 lower-case hex digits"):
        flow_steps(video=tmp_path / "v.mp4", clip="c", seed=1, run_id="XYZ", catalog_url="u", dataset="d", output_root=tmp_path)
