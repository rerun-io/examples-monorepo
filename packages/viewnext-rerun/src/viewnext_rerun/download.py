"""Download every pinned model weight into $VIEWNEXT_MODELS (default ./data/models)."""

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class Repo:
    folder: str
    required: str
    repo_id: str
    revision: str
    patterns: tuple[str, ...] = ()


REPOS: tuple[Repo, ...] = (
    Repo(
        "ViewNeXt", "viewnext-6step.safetensors", "Journey9ni/ViewNeXt", "69d1526038127d394c117e144a4e578c9c10754f",
        ("viewnext-6step.safetensors", "viewnext.safetensors", "SHA256SUMS", "*.md", "LICENSE", "NOTICE"),
    ),
    Repo("moge-2-vitl-normal", "model.pt", "Ruicheng/moge-2-vitl-normal", "cb0e8bbd6b1e243589717c78e750b1ba4c093acf"),
    Repo("gemma-4-E4B-it", "config.json", "google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"),
    Repo(
        "MiniMax-H3", "FL2VA/transformer/model.safetensors.index.json", "MiniMaxAI/MiniMax-H3", "42ed227ee7df40d41602854ae760620d6eb651fe",
        (
            "FL2VA/transformer/*", "FL2VA/video_vae/source/*", "FL2VA/processor/*", "FL2VA/tokenizer/*",
            "Ref2VA/text_encoder/*", "Ref2VA/processor/*", "Ref2VA/tokenizer/*", "LICENSE",
        ),
    ),
)


@runtime_checkable
class Downloader(Protocol):
    def __call__(self, repo_id: str, *, revision: str, local_dir: Path, allow_patterns: list[str] | None) -> str: ...


def stamp_key(repo: Repo) -> str:
    return hashlib.sha256("".join(f"{line}\n" for line in (repo.repo_id, repo.revision, *repo.patterns)).encode()).hexdigest()[:16]


def problems(folder: Path, required: str) -> list[str]:
    if not (folder / required).is_file():
        return [f"missing {folder}/{required}"]
    partials: Path = folder / ".cache" / "huggingface" / "download"
    if partials.is_dir() and any(partials.rglob("*.incomplete")):
        return [f"partial downloads left in {partials}"]
    missing: list[str] = []
    for index in folder.rglob("*.index.json"):
        if ".cache" not in index.parts:
            shards: set[str] = set(json.loads(index.read_text())["weight_map"].values())
            missing += [str((index.parent / s).relative_to(folder)) for s in sorted(shards) if not (index.parent / s).is_file()]
    return [f"missing shards in {folder}: {', '.join(missing)}"] if missing else []


def verify_sums(folder: Path) -> list[str]:
    sums: Path = folder / "SHA256SUMS"
    if not sums.is_file():
        return []
    failures: list[str] = []
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        expected, name = line.split(maxsplit=1)
        path: Path = folder / name.removeprefix("*")
        if not path.is_file():
            failures.append(f"{path.name}: FAILED open or read")
        else:
            with path.open("rb") as h:
                if hashlib.file_digest(h, "sha256").hexdigest() != expected.lower():
                    failures.append(f"{path.name}: FAILED")
    return failures


def fetch(repo: Repo, models: Path, download: Downloader) -> str:
    folder: Path = models / repo.folder
    key: str = stamp_key(repo)
    stamp: Path = folder / ".viewnext-download" / f"{key}.done"
    short: str = f"{repo.repo_id}@{repo.revision[:7]}"
    if stamp.is_file():
        if not (found := problems(folder, repo.required)):
            return f"ok   {short} -> {repo.folder} (stamp {key})"
        for problem in found:
            print(f"  {problem}", file=sys.stderr)
    print(f"get  {short} -> {folder}", flush=True)
    stamp.unlink(missing_ok=True)
    download(repo.repo_id, revision=repo.revision, local_dir=folder, allow_patterns=list(repo.patterns) or None)
    if found := problems(folder, repo.required):
        raise RuntimeError(f"incomplete after download: {repo.repo_id} -> {folder}: {'; '.join(found)}")
    if failures := verify_sums(folder):
        raise RuntimeError(f"sha256 check failed in {folder}: {', '.join(failures)}")
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(f"{repo.repo_id}@{repo.revision} {' '.join(repo.patterns)}\n")
    return f"done {short} -> {repo.folder} (stamp {key})"


def fetch_geometry(name: str) -> str:
    """Bring a multi-view model's checkpoints into the shared caches, where monopriors loads them from.

    Some are gated. Without access the studio still starts, and says which model is not available.
    """
    from monopriors.models.multiview.multiview_predictor import BACKENDS, BackendUnavailableError, is_multiview_model_name

    assert is_multiview_model_name(name)
    backend = BACKENDS[name]
    try:
        backend.fetch_weights()
    except BackendUnavailableError as error:
        return f"skip {backend.label}: {error.reason} Until the next start, use another model."
    return f"ok   {backend.label} -> the shared caches"


def models_dir() -> Path:
    return Path(os.environ.get("VIEWNEXT_MODELS") or Path.cwd() / "data" / "models")
