"""``dataforge-convert`` deletes a sequence's raw files once its layers are written, unless ``--keep-raw``."""

from __future__ import annotations

from pathlib import Path

import pytest
import rerun as rr

from dataforge import paths
from dataforge.apis import convert
from dataforge.datasets.robocap import RobocapConfig, RobocapDataset
from dataforge.identity import SequenceIdentity


def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, keep_raw: bool = False, failing: str | None = None, outside: bool = False) -> list[str]:
    """Convert sequences ``s0`` and ``s1``: each has its own raw file, both share ``shared.bin``. Returns what each convert saw."""
    raw: Path = tmp_path / "raw"
    for name in ("s0/own.bin", "s1/own.bin", "shared.bin"):
        (raw / name).parent.mkdir(parents=True, exist_ok=True)
        (raw / name).write_bytes(b"x")
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    identities = [SequenceIdentity("robocap", (f"s{index}",)) for index in range(2)]
    monkeypatch.setattr(RobocapDataset, "discover", lambda self: [(identity, identity.parts[0]) for identity in identities])

    def raw_files(self: RobocapDataset, identity: SequenceIdentity, source: str) -> tuple[Path, ...]:
        return (raw / source / "own.bin", (tmp_path / "elsewhere.bin") if outside else raw / "shared.bin")

    seen: list[str] = []

    def fake_convert(self: RobocapDataset, identity: SequenceIdentity, source: str, *, force: bool) -> Path:
        seen.append(f"{source}: shared {'present' if (raw / 'shared.bin').exists() else 'gone'}")
        if source == failing:
            raise RuntimeError("bad sequence")
        target = paths.rrd_path(tmp_path / "out", layer="base", identity=identity)
        with self.layer_recording(identity, "base", target) as recording:
            rr.send_columns("/value", indexes=[rr.TimeColumn("video_time", duration=[0.0])], columns=rr.Scalars.columns(scalars=[0.0]), recording=recording)
        return target

    monkeypatch.setattr(RobocapDataset, "raw_files", raw_files)
    monkeypatch.setattr(RobocapDataset, "convert", fake_convert)
    convert.main(convert.Config(dataset=RobocapConfig(root=raw), keep_raw=keep_raw))
    return seen


def test_a_converted_sequence_leaves_no_raw_file_and_shared_ones_go_after_their_last_user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert run(tmp_path, monkeypatch) == ["s0: shared present", "s1: shared present"]
    assert (tmp_path / "raw").is_dir()
    assert list((tmp_path / "raw").iterdir()) == []


def test_a_failed_sequence_keeps_its_raw_files_and_the_shared_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit, match="1 of 2"):
        run(tmp_path, monkeypatch, failing="s1")
    left: list[str] = sorted(path.relative_to(tmp_path / "raw").as_posix() for path in (tmp_path / "raw").rglob("*") if path.is_file())
    assert left == ["s1/own.bin", "shared.bin"]


def test_keep_raw_keeps_every_raw_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run(tmp_path, monkeypatch, keep_raw=True)
    assert sorted(path.name for path in (tmp_path / "raw").rglob("*.bin")) == ["own.bin", "own.bin", "shared.bin"]


def test_a_raw_file_outside_the_raw_root_is_refused_before_any_convert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "elsewhere.bin").write_bytes(b"x")
    with pytest.raises(ValueError, match="outside"):
        run(tmp_path, monkeypatch, outside=True)
    assert (tmp_path / "elsewhere.bin").is_file()


def test_a_dataset_keeps_its_raw_files_unless_it_names_them() -> None:
    dataset = RobocapConfig().setup()
    assert dataset.raw_files(SequenceIdentity("robocap", ("s0",)), object()) == ()
