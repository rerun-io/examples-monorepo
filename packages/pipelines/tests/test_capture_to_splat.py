"""The flow's steps per input profile, and the command each step runs as."""

from pathlib import Path


def test_a_robocap_base_gets_unmasked_slam_then_colsfm_on_its_fisheyes(tmp_path: Path) -> None:
    from pipelines.capture_to_splat import flow_steps

    slam_step, colsfm_step = flow_steps("robocap", segment="robocap__cap__s1", catalog_url="rerun+http://127.0.0.1:1", output_root=tmp_path)
    (slam,), (colsfm,) = slam_step.tasks, colsfm_step.tasks
    assert (slam.task, slam_step.layer, colsfm.task, colsfm_step.layer) == ("slam-rs-catalog-layer", "slam_rs", "colsfm-catalog", "colsfm")
    assert "--mask-entity" not in slam.arguments and "--source.mask-entity" not in colsfm.arguments
    cameras: tuple[str, ...] = colsfm.arguments[colsfm.arguments.index("--source.cameras") + 1 : colsfm.arguments.index("--source.stereo-pairs")]
    assert cameras == ("left_front", "right_front", "left", "right") and colsfm.arguments[colsfm.arguments.index("--source.frame-stride") + 1] == "4"


def test_a_relative_output_root_reaches_the_stages_absolute(tmp_path: Path, monkeypatch) -> None:
    """Each stage task runs in its own package directory, so a relative path would land in a different place per step."""
    from pipelines.capture_to_splat import flow_steps

    monkeypatch.chdir(tmp_path)
    (slam,), (colsfm,) = (step.tasks for step in flow_steps("robocap", segment="robocap__cap__s1", catalog_url="u", output_root=Path("out")))
    assert slam.arguments[slam.arguments.index("--output-dir") + 1] == str(tmp_path / "out" / "slam_rs")
    assert colsfm.arguments[colsfm.arguments.index("--layer-path") + 1] == str(tmp_path / "out" / "colsfm" / "robocap__cap__s1.rrd")


def test_a_step_runs_its_pixi_task_in_a_memory_scope_inside_the_gpu_lock(tmp_path: Path) -> None:
    from pipelines.runner import Launch, task_command
    from pipelines.step import Task

    task: Task = Task("slam-rs-cuda", "slam-rs-catalog-layer", ("--segment", "s"))
    assert task_command(task, Launch(manifest=tmp_path / "pixi.toml", gpu_lock=Path("/tmp/gpu.lock"), memory_max="48G")) == [
        "flock", "-x", "/tmp/gpu.lock", "systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryMax=48G",
        "pixi", "run", "--manifest-path", str(tmp_path / "pixi.toml"), "--frozen", "-e", "slam-rs-cuda", "slam-rs-catalog-layer", "--segment", "s",
    ]
    assert task_command(task, Launch(manifest=tmp_path / "pixi.toml", gpu_lock=None, memory_max=None))[:2] == ["pixi", "run"]
