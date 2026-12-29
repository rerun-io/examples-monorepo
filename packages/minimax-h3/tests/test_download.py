"""Which weights a tool needs, and where they are."""

from pathlib import Path

import pytest
from safetensors.torch import save_file
from torch import ones

from minimax_h3 import download as module
from minimax_h3.download import FL2V_TURBO, fetch, h3_files, lora_path
from minimax_h3.weights import FORMAT


@pytest.fixture
def fetched(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[tuple[str, str]]:
    """Repositories and patterns that were asked for, with no network."""
    monkeypatch.setenv("H3_MODELS", str(tmp_path / "models"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    calls: list[tuple[str, str]] = []


    def download(repo: str, *, allow_patterns: list[str], local_dir: Path, **_: object) -> None:
        for pattern in allow_patterns:
            calls.append((repo, pattern))
            path: Path = local_dir / pattern.replace("*", "some.file")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    monkeypatch.setattr(module, "snapshot_download", download)
    monkeypatch.setattr(module, "list_repo_files", lambda *_, **__: [pattern.replace("*", "some.file") for _, pattern in calls])
    return calls


def test_a_tool_gets_its_own_transformer_and_loras(fetched: list[tuple[str, str]]) -> None:
    fetch("fl2va", [FL2V_TURBO])
    asked: str = str(fetched)
    assert "FL2VA/transformer/*" in asked and "transformer_ref/*" not in asked
    assert "fl2v_turbo_4step" in asked and "qwen3vl_32b_minimax_h3_nvfp4_awq" in asked


def test_nothing_is_asked_for_twice(fetched: list[tuple[str, str]]) -> None:
    fetch("fl2va", [])
    fetched.clear()
    fetch("fl2va", [])
    assert fetched == []


def test_a_download_with_a_file_missing_is_not_ready(fetched: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Without a network ``snapshot_download`` returns the folder of a broken download, with only a warning."""
    monkeypatch.setattr(module, "snapshot_download", lambda *_, **__: None)
    monkeypatch.setattr(module, "list_repo_files", lambda *_, **__: ["README.md", "vae/model.safetensors"])
    with pytest.raises(FileNotFoundError, match="vae/model.safetensors"):
        fetch("fl2va", [])
    assert not list((tmp_path / "models").glob("*.ready"))


def test_a_prepared_transformer_needs_no_shards(fetched: list[tuple[str, str]]) -> None:
    prepared: Path = h3_files("ref2va").prepared
    prepared.parent.mkdir(parents=True)
    save_file({"a": ones(1)}, prepared, metadata={"made_by": f"{FORMAT} ref2va"})
    fetch("ref2va", [])
    assert "transformer_ref" not in str([pattern for _, pattern in fetched if pattern.endswith("/*")])


def test_loras_are_where_the_download_puts_them(fetched: list[tuple[str, str]], tmp_path: Path) -> None:
    assert lora_path(FL2V_TURBO) == tmp_path / "models" / "Minimax-h3-Turbo" / "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors"
