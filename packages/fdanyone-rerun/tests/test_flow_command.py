"""pipelines' person_to_4d builds this CLI's command; parsed here as the pixi task runs it (the task's own
``--catalog-url $FDANYONE_CATALOG_URL`` first), so the flow and the CLI cannot drift apart."""

from pathlib import Path

import pytest

PIPELINES: Path = Path(__file__).resolve().parents[2] / "pipelines"


def _parse(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, train_steps: int | None):
    """The flow's one task, parsed by fdanyone-run's Config (no viewer starts), and the segment the flow checks."""
    import tyro
    from simplecv.rerun_log_utils import RerunTyroConfig

    from fdanyone_rerun.apis.run import Config

    monkeypatch.syspath_prepend(str(PIPELINES))  # the flow's planner is standard library only
    from pipelines.person_to_4d import flow_steps

    monkeypatch.setattr(RerunTyroConfig, "__post_init__", lambda _self: None)
    (step,) = flow_steps(video=tmp_path / "v.mp4", clip="c", seed=3, run_id="abcdef", catalog_url="rerun+http://flow:1", dataset="d", output_root=tmp_path, train_steps=train_steps)
    (task,) = step.tasks
    config = tyro.cli(Config, args=["--catalog-url", "rerun+http://task-default:2", *task.arguments])
    return config, step.segment


def test_the_flows_command_is_the_clis_full_run_on_the_flows_catalog(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from fdanyone_rerun.person4d import PersonConfig

    config, segment = _parse(monkeypatch, tmp_path, None)
    assert (config.catalog_url, config.dataset) == ("rerun+http://flow:1", "d"), "the flow's catalog wins over the task's default"
    assert config.run.segment == segment, "the layers land on the segment the flow checks"
    assert config.train and config.previews, "the CLI's layers, the person's and the denoising previews among them"
    assert config.person == PersonConfig(), "the app's 4D person"


def test_a_short_flow_run_trains_its_steps_on_a_schedule_that_spans_them(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from fdanyone_rerun.person4d import PersonConfig

    config, _ = _parse(monkeypatch, tmp_path, 500)
    assert config.person == PersonConfig().with_steps(500)
    assert config.person.train.horizon == 500
