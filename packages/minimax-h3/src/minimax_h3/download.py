"""Where the weights are, and how they get there; each repository at a pinned commit."""

import os
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import list_repo_files, snapshot_download
from huggingface_hub.utils import filter_repo_objects

from minimax_h3.weights import H3Files, Task, is_prepared


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Part of one Hugging Face repository at one commit."""

    folder: str
    """Below the models folder; several snapshots of one repository share it."""
    repo_id: str
    revision: str
    patterns: tuple[str, ...]

    @property
    def marker(self) -> str:
        """Name of the file that says that this part is complete, so that later starts need no network."""
        return f".{self.folder}-{self.revision[:8]}-{self.patterns[0].replace('/', '-').replace('*', 'all')}.ready"


def _h3(*patterns: str) -> Snapshot:
    return Snapshot("MiniMax-H3", "MiniMaxAI/MiniMax-H3", "9bfb6693f2cf6de171db46d1aa586f67d773a1da", patterns)


SHARED: tuple[Snapshot, ...] = (
    _h3("vae/*", "processor/*", "tokenizer/*", "text_encoder/*.json", "transformer_ref/config.json"),
    Snapshot(
        "Comfy-MiniMax-H3",
        "Comfy-Org/MiniMax-H3",
        "0543966fbdce5ba05709a8f2031c94bdba629b4a",
        ("text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",),
    ),
)
"""What every tool needs: 26 GB."""
TRANSFORMERS: dict[Task, Snapshot] = {"fl2va": _h3("FL2VA/transformer/*"), "ref2va": _h3("transformer_ref/*")}
"""The two transformers: 66 GB each, needed once, to prepare the 21 GB file."""
FL2V_TURBO: Snapshot = Snapshot(
    "Minimax-h3-Turbo",
    "lightx2v/Minimax-h3-Turbo",
    "ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e",
    ("minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors",),
)
"""The LoRA with which FL2VA draws in 4 steps (1.4 GB)."""
PERSON_REMOVER: Snapshot = Snapshot(
    "H3-Person-Remover",
    "akatz-ai/MiniMax-H3-Person-Remover-LoRA",
    "fe136b3dc93aea993b9f194d48ea9859fdc2de14",
    ("H3-Person-Remover-V1.safetensors",),
)
"""The LoRA with which Ref2VA draws the scene behind a green person."""


def models_dir() -> Path:
    """``$H3_MODELS``, else ``data/models`` in this package."""
    return Path(os.environ.get("H3_MODELS") or Path(__file__).resolve().parents[2] / "data" / "models")


def h3_files(task: Task) -> H3Files:
    """The weights as :func:`fetch` lays them out; the prepared transformer goes to the local cache, which should be fast."""
    models: Path = models_dir()
    cache: Path = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "minimax-h3"
    return H3Files(
        task=task,
        h3=models / "MiniMax-H3",
        transformer=models / "MiniMax-H3" / TRANSFORMERS[task].patterns[0].removesuffix("/*"),
        transformer_config=models / "MiniMax-H3/transformer_ref/config.json",
        prompt_encoder=models / "Comfy-MiniMax-H3" / SHARED[1].patterns[0],
        prepared=cache / f"{task}-mxfp8.safetensors",
    )


def lora_path(snapshot: Snapshot) -> Path:
    """The file of a one-file snapshot."""
    return models_dir() / snapshot.folder / snapshot.patterns[0]


def fetch(task: Task, loras: list[Snapshot]) -> None:
    """Download what is missing for one transformer and its LoRAs.

    Raises:
        FileNotFoundError: If a file is still missing after the download.
    """
    models: Path = models_dir()
    wanted: list[Snapshot] = [*SHARED, *loras]
    if not is_prepared(h3_files(task)):
        wanted.append(TRANSFORMERS[task])
    for snapshot in wanted:
        marker: Path = models / snapshot.marker
        if marker.is_file():
            continue
        print(f"{snapshot.repo_id}: {', '.join(snapshot.patterns)} -> {models / snapshot.folder}", flush=True)
        needed: list[str] = list(filter_repo_objects(list_repo_files(snapshot.repo_id, revision=snapshot.revision), allow_patterns=list(snapshot.patterns)))
        snapshot_download(snapshot.repo_id, revision=snapshot.revision, allow_patterns=list(snapshot.patterns), local_dir=models / snapshot.folder)
        # Without a network it returns the folder of a broken download, with only a warning.
        if missing := [name for name in needed if not (models / snapshot.folder / name).is_file()]:
            raise FileNotFoundError(f"{snapshot.repo_id}: the download is not complete, for example {missing[0]} is missing")
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
