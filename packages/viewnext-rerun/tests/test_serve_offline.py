"""The serve task starts Python with the Hugging Face Hub offline; the download task before it keeps the network."""

import tomllib
from pathlib import Path
from typing import Any

MANIFEST: Path = Path(__file__).resolve().parents[3] / "pixi.toml"


def test_only_the_serve_task_sets_hf_hub_offline() -> None:
    feature: dict[str, Any] = tomllib.loads(MANIFEST.read_text())["feature"]["viewnext-rerun"]
    tasks: dict[str, Any] = feature["tasks"]
    # huggingface_hub reads the variable at import, so `os.environ` in `serve.main` is too late.
    assert tasks["viewnext-serve"]["env"]["HF_HUB_OFFLINE"] == "1"
    assert "HF_HUB_OFFLINE" not in tasks["_viewnext-download"].get("env", {})
    assert "HF_HUB_OFFLINE" not in feature["activation"]["env"]
