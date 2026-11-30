"""``dataforge-convert --sequences``: which sequences a run converts, and in what order."""

from pathlib import Path

import pytest
import rerun as rr
import tyro

from dataforge import paths
from dataforge.apis import convert, register
from dataforge.datasets.msd import MsdConfig
from dataforge.datasets.robocap import RobocapConfig, RobocapDataset
from dataforge.datasets.show3d import Show3dConfig
from dataforge.identity import SequenceIdentity

DISCOVERED: list[tuple[SequenceIdentity, object]] = [
    (SequenceIdentity("msd", ("index", "MIO01")), "archive-1"),
    (SequenceIdentity("msd", ("index", "MIO02")), "archive-1"),
    (SequenceIdentity("msd", ("g2", "MIO01")), "archive-2"),
    (SequenceIdentity("msd", ("odyssey", "MIO03")), "archive-3"),
]


def keys(selected: list[tuple[SequenceIdentity, object]]) -> list[str]:
    return [identity.sequence_key for identity, _ in selected]


def test_no_entries_select_every_discovered_sequence() -> None:
    assert convert.select(DISCOVERED, ()) == DISCOVERED


def test_each_entry_matches_by_key_recording_id_or_part() -> None:
    selected = convert.select(DISCOVERED, ("index/MIO02", "msd__odyssey__MIO03"))
    assert keys(selected) == ["index/MIO02", "odyssey/MIO03"]


def test_an_entry_that_matches_several_sequences_selects_them_all() -> None:
    assert keys(convert.select(DISCOVERED, ("MIO01",))) == ["index/MIO01", "g2/MIO01"]
    assert keys(convert.select(DISCOVERED, ("index",))) == ["index/MIO01", "index/MIO02"]


def test_selection_keeps_discovery_order_and_converts_a_sequence_once() -> None:
    # Discovery order keeps sequences that share an archive together, so prefetch never fetches one archive twice.
    selected = convert.select(DISCOVERED, ("odyssey", "MIO01", "index/MIO01", "index"))
    assert keys(selected) == ["index/MIO01", "index/MIO02", "g2/MIO01", "odyssey/MIO03"]


def test_every_entry_that_matches_nothing_is_named() -> None:
    with pytest.raises(ValueError, match=r"'MIO99', 'quest'.*among 4 discovered"):
        convert.select(DISCOVERED, ("index", "MIO99", "quest"))


def test_cli_repeats_the_flag_before_the_dataset_and_keeps_the_datasets_own_field_apart() -> None:
    config = tyro.cli(convert.Config, args=["--sequences", "a/b", "--sequences", "c", "show3d", "--sequences", "SPI102"])
    assert config.sequences == ("a/b", "c")
    assert isinstance(config.dataset, Show3dConfig)
    assert config.dataset.sequences == ("SPI102",)


def test_cli_never_reads_the_dataset_subcommand_as_a_sequence() -> None:
    config = tyro.cli(convert.Config, args=["--sequences", "MIO01", "msd"])
    assert config.sequences == ("MIO01",)
    assert isinstance(config.dataset, MsdConfig)
    with pytest.raises(SystemExit):  # one value per flag: a second bare value is not taken for the dataset
        tyro.cli(convert.Config, args=["--sequences", "MIO01", "MIO02", "msd"])


def test_register_spells_the_flag_the_same_way() -> None:
    config = tyro.cli(register.Config, args=["--sequences", "msd__index__MIO01", "--sequences", "msd__g2__MIO01", "msd"])
    assert config.sequences == ("msd__index__MIO01", "msd__g2__MIO01")
    assert isinstance(config.dataset, MsdConfig)


def test_cli_no_longer_takes_the_single_sequence_flag() -> None:
    with pytest.raises(SystemExit):
        tyro.cli(convert.Config, args=["--sequence", "a", "robocap"])


def test_run_prefetches_each_next_selected_sequence_while_converting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    identities = [SequenceIdentity("robocap", (f"s{index}",)) for index in range(4)]
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(RobocapDataset, "discover", lambda self: [(identity, f"src-{identity.parts[0]}") for identity in identities])
    events: list[str] = []

    def fake_prefetch_next(self, identity, source, *, current_source, force) -> None:
        events.append(f"prefetch {source} during {current_source}")

    def fake_convert(self, identity, source, *, force) -> Path:
        events.append(f"convert {source}")
        target = paths.rrd_path(tmp_path, layer="base", identity=identity)
        with self.layer_recording(identity, "base", target) as recording:
            rr.send_columns("/value", indexes=[rr.TimeColumn("video_time", duration=[0.0])], columns=rr.Scalars.columns(scalars=[0.0]), recording=recording)
        return target

    monkeypatch.setattr(RobocapDataset, "prefetch_next", fake_prefetch_next)
    monkeypatch.setattr(RobocapDataset, "convert", fake_convert)
    convert.main(convert.Config(dataset=RobocapConfig(), sequences=("s3", "s0", "s2")))
    assert [event for event in events if event.startswith("convert")] == ["convert src-s0", "convert src-s2", "convert src-s3"]
    assert sorted(event for event in events if event.startswith("prefetch")) == ["prefetch src-s2 during src-s0", "prefetch src-s3 during src-s2"]
    # A sequence's prefetch has finished before that sequence converts.
    assert events.index("prefetch src-s2 during src-s0") < events.index("convert src-s2")
    assert events.index("prefetch src-s3 during src-s2") < events.index("convert src-s3")
