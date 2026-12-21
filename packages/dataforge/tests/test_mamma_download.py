"""MAMMA download: verifying the release in place, and the fetch proof against a fake MPI server (no network, no credentials)."""

from pathlib import Path

import numpy as np
import pytest

from dataforge.datasets import mamma_download
from dataforge.datasets.mamma_download import fetch_sequence, verify_release
from dataforge.datasets.mamma_source import Family, MammaSequence, discover_sequences
from dataforge.datasets.mamma_syn_source import SynFamily


def release(root: Path) -> Path:
    """Two markerless-dance sequences with every file in place, as small stand-ins."""
    for name in ("050825_Swing_A_1", "050825_Swing_B_1"):
        directory: Path = root / "mamma_markerless_dance" / name
        for sub in ("meta", "pred", "videos_crf16"):
            (directory / sub).mkdir(parents=True)
        np.savez(directory / "meta/global.npz", fps=np.array(30))
        for camera in ("IOI_01", "IOI_02"):
            np.savez(directory / f"meta/{camera}.npz", cam_name=np.array(camera))
            (directory / f"videos_crf16/{camera}.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + bytes(64))
        np.savez(directory / "pred/params_00.npz", betas=np.zeros(16))
    return root


def test_a_complete_release_verifies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(mamma_download.EXPECTED_SEQUENCES, "mamma_markerless_dance", 2)
    sequences, problems = verify_release(release(tmp_path), "markerless-dance")
    assert len(sequences) == 2 and problems == []


def test_verify_names_missing_empty_and_html_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(mamma_download.EXPECTED_SEQUENCES, "mamma_markerless_dance", 3)
    root: Path = release(tmp_path)
    (root / "mamma_markerless_dance/050825_Swing_A_1/videos_crf16/IOI_02.mp4").unlink()
    (root / "mamma_markerless_dance/050825_Swing_A_1/pred/params_00.npz").write_bytes(b"")
    (root / "mamma_markerless_dance/050825_Swing_B_1/videos_crf16/IOI_01.mp4").write_bytes(b"<!DOCTYPE html><html>login</html>")
    _, problems = verify_release(root, "markerless-dance")
    text: str = "\n".join(problems)
    assert "Swing_A_1: cameras without a video left out: ['IOI_02']" in text
    assert "Swing_A_1/pred/params_00.npz: empty" in text
    assert "Swing_B_1/videos_crf16/IOI_01.mp4: an HTML page" in text
    assert "mamma_markerless_dance: 2 sequences, the release has 3" in text


def test_the_fetch_proof_compares_every_file_with_the_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root: Path = release(tmp_path / "release")
    sequence = discover_sequences(root, "markerless-dance")[0][0]
    served: dict[str, bytes] = {}

    def post(url: str, data: dict[str, str], target: Path) -> None:
        assert data == {"username": "user", "password": "secret"}
        relative: str = url.split("sfile=datasets/", 1)[1]
        target.write_bytes(served.get(relative, (root / relative).read_bytes()))

    monkeypatch.setattr(mamma_download, "post_to_file", post)
    monkeypatch.setenv("MAMMA_USERNAME", "user")
    monkeypatch.setenv("MAMMA_PASSWORD", "secret")
    into: Path = tmp_path / "fetched"
    assert fetch_sequence(root, sequence, into) == []
    assert (into / "mamma_markerless_dance/050825_Swing_A_1/videos_crf16/IOI_01.mp4").is_file()

    served["mamma_markerless_dance/050825_Swing_A_1/meta/global.npz"] = b"something else"
    mismatches: list[str] = fetch_sequence(root, sequence, tmp_path / "again")
    assert mismatches == ["mamma_markerless_dance/050825_Swing_A_1/meta/global.npz: 14 bytes fetched differ from the release copy"]


def test_the_fetch_needs_the_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root: Path = release(tmp_path / "release")
    monkeypatch.delenv("MAMMA_USERNAME", raising=False)
    monkeypatch.delenv("MAMMA_PASSWORD", raising=False)
    with pytest.raises(RuntimeError, match="MAMMA_USERNAME and MAMMA_PASSWORD"):
        fetch_sequence(root, discover_sequences(root, "markerless-dance")[0][0], tmp_path / "fetched")


@pytest.mark.parametrize("existing", [False, True])
def test_failed_post_cleans_staging_and_keeps_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: bool) -> None:
    root = release(tmp_path / "release")
    sequence = discover_sequences(root, "markerless-dance")[0][0]
    source = mamma_download.sequence_files(sequence)[0]
    into = tmp_path / "fetched"
    target = into / source.relative_to(root)
    target.parent.mkdir(parents=True)
    if existing:
        target.write_bytes(b"previous complete file")

    def post(url: str, data: dict[str, str], target: Path) -> None:
        target.write_bytes(b"partial transfer")
        raise OSError("connection lost")

    monkeypatch.setattr(mamma_download, "post_to_file", post)
    monkeypatch.setenv("MAMMA_USERNAME", "user")
    monkeypatch.setenv("MAMMA_PASSWORD", "secret")
    with pytest.raises(OSError, match="connection lost"):
        fetch_sequence(root, sequence, into)
    assert list(target.parent.iterdir()) == ([target] if existing else [])
    if existing:
        assert target.read_bytes() == b"previous complete file"


# ── a selection at download: every family, spied, never a real fetch ─────────


def spy_fetches(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace every fetch the three MAMMA downloads can reach with a recorder; return what was fetched."""
    from dataforge.datasets import mamma, mamma_syn

    fetched: list[str] = []

    class TransportSpy:
        def __getattr__(self, name: str) -> object:
            raise AssertionError(f"transports.{name} reached")

    def models(model_root: Path) -> int:
        fetched.append("models")
        return 0

    def sequence(root: Path, sequence: MammaSequence, into: Path) -> list[str]:
        fetched.append(f"mpi {sequence.parts}")
        return []

    def proof(root: Path, directory: Path, shards: list[str], into: Path) -> list[str]:
        fetched.append(f"hub {directory.name}")
        return []

    monkeypatch.setattr(mamma, "fetch_models", models)
    monkeypatch.setattr(mamma, "fetch_sequence", sequence)
    monkeypatch.setattr(mamma_syn, "fetch_models", models)
    monkeypatch.setattr(mamma_syn, "fetch_proof", proof)
    monkeypatch.setattr(mamma_syn, "transports", TransportSpy())
    return fetched


@pytest.mark.parametrize("family", ["markerless-dance", "syn", "syn-bedlam"])
def test_a_selection_without_fetch_into_is_refused_before_any_fetch(family: Family | SynFamily, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataforge.datasets.mamma import MammaConfig

    fetched: list[str] = spy_fetches(monkeypatch)
    with pytest.raises(ValueError, match="--fetch-into"):
        MammaConfig(family=family, root=tmp_path, model_root=tmp_path / "models", sequences=("invented/key",)).setup().download()
    assert fetched == []


def test_an_mpi_fetch_proof_with_an_unknown_key_fetches_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataforge.datasets.mamma import MammaConfig

    monkeypatch.setitem(mamma_download.EXPECTED_SEQUENCES, "mamma_markerless_dance", 2)
    fetched: list[str] = spy_fetches(monkeypatch)
    root: Path = release(tmp_path / "release")
    known: str = "/".join(discover_sequences(root, "markerless-dance")[0][0].parts)
    config = MammaConfig(family="markerless-dance", root=root, model_root=tmp_path / "models", sequences=(known, "typo/key"), fetch_into=tmp_path / "proof")
    with pytest.raises(ValueError, match="typo/key"):
        config.setup().download()
    assert [entry for entry in fetched if entry.startswith("mpi")] == []


@pytest.mark.parametrize("family", ["syn", "syn-bedlam"])
def test_a_hub_fetch_proof_with_an_unknown_key_fetches_nothing(family: SynFamily, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataforge.datasets import mamma_syn
    from dataforge.datasets.mamma import MammaConfig
    from dataforge.datasets.mamma_syn_source import BedlamClip, SynSequence

    fetched: list[str] = spy_fetches(monkeypatch)
    monkeypatch.setattr(mamma_syn, "transports", type("Listing", (), {"hf_list_files": staticmethod(lambda repo, revision: [])}))
    monkeypatch.setattr(mamma_syn, "verify_syn", lambda root, family, listing: (0, []))
    monkeypatch.setattr(mamma_syn, "discover_renders", lambda root: ([SynSequence("Singles", "batch", tmp_path / "seq_a")], []))
    monkeypatch.setattr(mamma_syn, "discover_bedlam", lambda root, index_root, batches: ([BedlamClip(tmp_path / "batch", "seq_a", [])], []))
    config = MammaConfig(
        family=family, root=tmp_path / "release", model_root=tmp_path / "models", sequences=("batch/seq_a", "batch/typo"), fetch_into=tmp_path / "proof"
    )
    with pytest.raises(ValueError, match="batch/typo"):
        config.setup().download()
    assert [entry for entry in fetched if entry.startswith("hub")] == []


def test_streamed_rows_are_the_listed_valid_sequences_and_an_unknown_key_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The tier streams what ``remote_sequences`` lists: a directory without ``metadata.json`` or under 1 MB of shards (the
    release's broken ones, which discovery skips) is no row, and a selected key the listing lacks is an error."""
    from dataforge import transports
    from dataforge.datasets import mamma_syn
    from dataforge.datasets.mamma import MammaConfig

    def info(path: str, size: int) -> transports.HfFileInfo:
        return transports.HfFileInfo(path, size, "0" * 64, "0" * 40)

    listing: list[transports.HfFileInfo] = [
        info("Singles/batch/seq_a/metadata.json", 10), info("Singles/batch/seq_a/000.tar", 2_000_000),
        info("Singles/batch/broken/000.tar", 2_000_000),  # no metadata.json
        info("Singles/batch/tiny/metadata.json", 10), info("Singles/batch/tiny/000.tar", 10),  # under 1 MB of shards
    ]  # fmt: skip
    monkeypatch.setattr(mamma_syn.transports, "hf_list_files", lambda repo, revision: listing)
    monkeypatch.setattr(mamma_syn, "fetch_models", lambda model_root: None)
    config = MammaConfig(family="syn", root=tmp_path / "release", model_root=tmp_path / "models")
    assert list(config.setup().remote_files().rows) == ["batch/seq_a"]
    assert [row.key for row in config.setup().remote_sequences()] == ["batch/seq_a"]
    with pytest.raises(ValueError, match="batch/typo"):
        MammaConfig(family="syn", root=tmp_path / "release", model_root=tmp_path / "models", sequences=("batch/seq_a", "batch/typo")).setup().remote_files()
