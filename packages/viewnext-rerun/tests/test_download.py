"""The download task: pinned repos into models/<folder>, skipped only when the stamp exists and the files check complete."""

import hashlib
import json
from pathlib import Path

import pytest

from viewnext_rerun.download import REPOS, Repo, fetch, fetch_geometry, problems, stamp_key, verify_sums
from viewnext_rerun.runtime.hub import FOLDERS
from viewnext_rerun.studio import GEOMETRY_MODELS

# The stamp keys existing model folders already carry (models/<folder>/.viewnext-download/<key>.done); a changed key re-downloads.
EXISTING_STAMPS: dict[str, str] = {
    "ViewNeXt": "388878e9cd5dcacc",
    "moge-2-vitl-normal": "dea4bdd0fb98fe32",
    "gemma-4-E4B-it": "74c1005c24f1e7c4",
    "MiniMax-H3": "7d766556913b6ab8",
}


def test_stamp_keys_match_the_stamps_on_disk() -> None:
    assert {repo.folder: stamp_key(repo) for repo in REPOS} == EXISTING_STAMPS


def test_the_nsfw_classifier_is_not_downloaded() -> None:
    assert not [repo for repo in REPOS if "nsfw" in repo.repo_id.lower() or "nsfw" in repo.folder.lower()]


def test_the_table_downloads_every_repo_the_app_reads() -> None:
    assert {repo.repo_id: repo.folder for repo in REPOS} == FOLDERS


def test_the_minimax_repo_takes_only_the_folders_the_app_uses() -> None:
    minimax: Repo = next(repo for repo in REPOS if repo.folder == "MiniMax-H3")
    assert minimax.revision == "42ed227ee7df40d41602854ae760620d6eb651fe"
    assert minimax.required == "FL2VA/transformer/model.safetensors.index.json"
    assert minimax.patterns == (
        "FL2VA/transformer/*",
        "FL2VA/video_vae/source/*",
        "FL2VA/processor/*",
        "FL2VA/tokenizer/*",
        "Ref2VA/text_encoder/*",
        "Ref2VA/processor/*",
        "Ref2VA/tokenizer/*",
        "LICENSE",
    )


def _sharded(folder: Path, shards: list[str], present: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {f"layer{i}": shard for i, shard in enumerate(shards)}
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    for shard in present:
        (folder / shard).write_bytes(b"w")


def test_a_folder_with_its_required_file_and_every_shard_is_complete(tmp_path: Path) -> None:
    _sharded(tmp_path / "sub", ["a.safetensors", "b.safetensors"], ["a.safetensors", "b.safetensors"])
    assert problems(tmp_path, "sub/model.safetensors.index.json") == []


def test_a_missing_required_file_is_a_problem(tmp_path: Path) -> None:
    assert problems(tmp_path, "model.pt") == [f"missing {tmp_path}/model.pt"]


def test_a_shard_named_in_an_index_but_absent_is_a_problem(tmp_path: Path) -> None:
    _sharded(tmp_path / "sub", ["a.safetensors", "b.safetensors"], ["a.safetensors"])
    assert problems(tmp_path, "sub/model.safetensors.index.json") == [f"missing shards in {tmp_path}: sub/b.safetensors"]


def test_index_files_inside_the_hf_cache_are_ignored(tmp_path: Path) -> None:
    (tmp_path / "model.pt").write_bytes(b"m")
    _sharded(tmp_path / ".cache" / "huggingface", ["gone.safetensors"], [])
    assert problems(tmp_path, "model.pt") == []


def test_a_partial_download_left_in_the_hf_cache_is_a_problem(tmp_path: Path) -> None:
    (tmp_path / "model.pt").write_bytes(b"m")
    partial: Path = tmp_path / ".cache" / "huggingface" / "download" / "x" / "abc.incomplete"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"")
    assert problems(tmp_path, "model.pt") == [f"partial downloads left in {tmp_path}/.cache/huggingface/download"]


def test_sha256sums_are_checked_where_the_repo_publishes_them(tmp_path: Path) -> None:
    (tmp_path / "a.bin").write_bytes(b"hello")
    (tmp_path / "SHA256SUMS").write_text(
        # sha256("hello"), as `sha256sum` prints it
        "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824  a.bin\n"
    )
    assert verify_sums(tmp_path) == []
    (tmp_path / "a.bin").write_bytes(b"hellO")
    assert verify_sums(tmp_path) == ["a.bin: FAILED"]


def test_a_folder_without_sha256sums_passes(tmp_path: Path) -> None:
    assert verify_sums(tmp_path) == []


class FakeHub:
    """snapshot_download that writes `files` into local_dir and records each call."""

    def __init__(self, files: dict[str, bytes], fail: bool = False) -> None:
        self.files: dict[str, bytes] = files
        self.fail: bool = fail
        self.calls: list[dict[str, object]] = []

    def __call__(self, repo_id: str, *, revision: str, local_dir: Path, allow_patterns: list[str] | None) -> str:
        self.calls.append({"repo_id": repo_id, "revision": revision, "local_dir": local_dir, "allow_patterns": allow_patterns})
        if self.fail:
            raise ConnectionError("network down")
        for name, data in self.files.items():
            (Path(local_dir) / name).parent.mkdir(parents=True, exist_ok=True)
            (Path(local_dir) / name).write_bytes(data)
        return str(local_dir)


REPO: Repo = Repo("demo", "model.pt", "org/demo", "0123456789abcdef", ("model.pt", "*.md"))


def test_fetch_downloads_the_pinned_revision_and_writes_the_stamp_afterwards(tmp_path: Path) -> None:
    hub = FakeHub({"model.pt": b"m"})
    line: str = fetch(REPO, tmp_path, hub)
    assert hub.calls == [
        {"repo_id": "org/demo", "revision": "0123456789abcdef", "local_dir": tmp_path / "demo", "allow_patterns": ["model.pt", "*.md"]}
    ]
    stamp: Path = tmp_path / "demo" / ".viewnext-download" / f"{stamp_key(REPO)}.done"
    assert stamp.read_text() == "org/demo@0123456789abcdef model.pt *.md\n"
    assert line == f"done org/demo@0123456 -> demo (stamp {stamp_key(REPO)})"


def test_a_repo_without_patterns_downloads_everything(tmp_path: Path) -> None:
    hub = FakeHub({"model.pt": b"m"})
    fetch(Repo("demo", "model.pt", "org/demo", "0123456789abcdef"), tmp_path, hub)
    assert hub.calls[0]["allow_patterns"] is None


def test_fetch_skips_a_stamped_complete_repo(tmp_path: Path) -> None:
    fetch(REPO, tmp_path, FakeHub({"model.pt": b"m"}))
    again = FakeHub({})
    assert fetch(REPO, tmp_path, again) == f"ok   org/demo@0123456 -> demo (stamp {stamp_key(REPO)})"
    assert again.calls == []


def test_fetch_downloads_again_when_a_stamped_repo_lost_a_file(tmp_path: Path) -> None:
    fetch(REPO, tmp_path, FakeHub({"model.pt": b"m"}))
    (tmp_path / "demo" / "model.pt").unlink()
    again = FakeHub({"model.pt": b"m"})
    assert fetch(REPO, tmp_path, again).startswith("done ")
    assert len(again.calls) == 1


def test_an_interrupted_download_leaves_no_stamp(tmp_path: Path) -> None:
    with pytest.raises(ConnectionError):
        fetch(REPO, tmp_path, FakeHub({}, fail=True))
    assert not (tmp_path / "demo" / ".viewnext-download" / f"{stamp_key(REPO)}.done").exists()


def test_an_incomplete_result_fails_and_leaves_no_stamp(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="incomplete after download: org/demo"):
        fetch(REPO, tmp_path, FakeHub({"README.md": b"card"}))
    assert not (tmp_path / "demo" / ".viewnext-download").exists()


def test_a_sha256sums_mismatch_fails_and_leaves_no_stamp(tmp_path: Path) -> None:
    bad_sums: bytes = f"{hashlib.sha256(b'other').hexdigest()}  model.pt\n".encode()
    with pytest.raises(RuntimeError, match="sha256 check failed"):
        fetch(REPO, tmp_path, FakeHub({"model.pt": b"m", "SHA256SUMS": bad_sums}))
    assert not (tmp_path / "demo" / ".viewnext-download").exists()


@pytest.mark.parametrize("name", GEOMETRY_MODELS)
def test_a_multi_view_model_without_weights_does_not_stop_the_download_task(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    from monopriors.models.multiview.multiview_predictor import BACKENDS, CheckpointUnavailableError, is_multiview_model_name

    assert is_multiview_model_name(name)
    asked: list[bool] = []

    def refuse(*, local_files_only: bool = False) -> None:
        asked.append(local_files_only)
        raise CheckpointUnavailableError("It is gated: run `hf auth login`.", "--some-cli-flag")

    monkeypatch.setattr(BACKENDS[name], "fetch_weights", refuse)
    line = fetch_geometry(name)
    assert asked == [False]
    assert line.startswith(f"skip {BACKENDS[name].label}") and "hf auth login" in line and "--some-cli-flag" not in line
