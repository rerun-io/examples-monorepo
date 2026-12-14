"""Integration and golden GPU verification tests for viewnext-rerun."""

import os
from pathlib import Path

import pytest


@pytest.mark.integration
def test_weights_manifest_present_on_disk() -> None:
    from viewnext_rerun.download import REPOS, models_dir, problems

    models: Path = models_dir()
    if not models.is_dir():
        pytest.skip(f"needs the model weights in $VIEWNEXT_MODELS ({models}); fetch them with tools/download.py")
    for repo in REPOS:
        assert problems(models / repo.folder, repo.required) == []


@pytest.mark.golden
def test_baseline_reference_artifacts_present() -> None:
    baseline: str = os.environ.get("VIEWNEXT_BASELINE_BENCH", "")
    if not baseline or not Path(baseline).is_file():
        pytest.skip(f"needs the bf16-offload baseline bench.json named by $VIEWNEXT_BASELINE_BENCH (got {baseline!r})")
    assert Path(baseline).stat().st_size > 0
