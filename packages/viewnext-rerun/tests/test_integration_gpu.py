"""Integration and golden GPU verification tests for viewnext-rerun."""

from pathlib import Path

import pytest


@pytest.mark.integration
def test_weights_manifest_present_on_disk() -> None:
    from viewnext_rerun.download import REPOS, models_dir, problems

    models: Path = models_dir()
    if not models.is_dir():
        pytest.skip(f"models directory not populated at {models}")
    for repo in REPOS:
        assert problems(models / repo.folder, repo.required) == []


@pytest.mark.golden
def test_baseline_reference_artifacts_present() -> None:
    baseline_json = Path("/home/pablo/data/viewnext/runs/baseline/bench.json")
    if not baseline_json.is_file():
        pytest.skip(f"no 5090 baseline found at {baseline_json}")
    assert baseline_json.stat().st_size > 0
