"""``<dataset> --sequences``: which sequences a dataset selects, and how every verb reads that selection."""

from dataclasses import replace
from pathlib import Path

import pytest
import rerun as rr
import tyro

from dataforge import paths
from dataforge.apis import convert, download
from dataforge.datasets.msd import MsdConfig
from dataforge.datasets.registry import dataset_defaults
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


def select(*sequences: str) -> list[tuple[SequenceIdentity, object]]:
    return MsdConfig(sequences=sequences or None).setup().select(DISCOVERED)


def test_no_selection_keeps_every_discovered_sequence() -> None:
    assert select() == DISCOVERED


def test_each_entry_matches_by_key_recording_id_or_part() -> None:
    assert keys(select("index/MIO02", "msd__odyssey__MIO03")) == ["index/MIO02", "odyssey/MIO03"]


def test_an_entry_that_matches_several_sequences_selects_them_all() -> None:
    assert keys(select("MIO01")) == ["index/MIO01", "g2/MIO01"]
    assert keys(select("index")) == ["index/MIO01", "index/MIO02"]


def test_selection_keeps_discovery_order_and_holds_a_sequence_once() -> None:
    # Discovery order keeps sequences that share an archive together, so prefetch never fetches one archive twice.
    assert keys(select("odyssey", "MIO01", "index/MIO01", "index")) == ["index/MIO01", "index/MIO02", "g2/MIO01", "odyssey/MIO03"]


def test_every_entry_that_matches_nothing_is_named_in_one_error() -> None:
    with pytest.raises(ValueError, match=r"'MIO99', 'quest'.*among 4 discovered"):
        select("index", "MIO99", "quest")


@pytest.mark.parametrize("command", sorted(dataset_defaults))
def test_an_empty_selection_is_refused_when_the_config_is_built(command: str) -> None:
    # ``<dataset> --sequences`` with no value parses to (); refusing it here keeps it from every discover and download,
    # including the datasets that select by their own rule.
    with pytest.raises(ValueError, match="names no sequence"):
        replace(dataset_defaults[command], sequences=())


def test_an_empty_selection_never_reaches_a_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``dataforge-download lamaria --sequences`` must not rewrite a populated manifest with zero records."""
    import serde.json
    from test_lamaria import manifest_fixture

    from dataforge.datasets import lamaria

    calls: list[str] = []

    class TransportSpy:
        def __getattr__(self, name: str) -> object:
            calls.append(name)
            raise AssertionError(f"transports.{name} reached")

    monkeypatch.setattr(lamaria, "transports", TransportSpy())
    manifest: Path = tmp_path / lamaria.MANIFEST_NAME
    manifest.write_text(serde.json.to_json(manifest_fixture()))
    before: str = manifest.read_text()
    with pytest.raises((ValueError, SystemExit)):
        download.main(tyro.cli(download.Config, args=["lamaria", "--root", str(tmp_path), "--sequences"], console_outputs=False))
    assert calls == []
    assert manifest.read_text() == before


def test_a_repeated_entry_is_selected_once_even_by_a_dataset_with_its_own_rule(tmp_path: Path) -> None:
    from dataforge.datasets.umetrack import UmetrackConfig

    key: str = "real/hand_hand/training/user_03/recording_05"
    (tmp_path / key).parent.mkdir(parents=True)
    for suffix in (".json", ".mp4"):
        (tmp_path / f"{key}{suffix}").touch()
    config = UmetrackConfig(root=tmp_path, sequences=(key, key))
    assert config.sequences == (key,)
    assert [identity.sequence_key for identity in config.setup().sequences()] == [key]


def test_sequences_lists_what_convert_selects(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataforge.datasets.msd import MsdDataset

    monkeypatch.setattr(MsdDataset, "discover", lambda self: DISCOVERED)
    dataset = MsdConfig(sequences=("g2/MIO01",)).setup()
    assert [identity.sequence_key for identity in dataset.sequences()] == ["g2/MIO01"]
    assert [identity.sequence_key for identity, _ in dataset.selected()] == ["g2/MIO01"]


def test_cli_takes_the_selection_after_the_dataset_as_one_list() -> None:
    config = tyro.cli(convert.Config, args=["msd", "--device", "g2", "--sequences", "MIO01", "index/MIO02"])
    assert isinstance(config.dataset, MsdConfig)
    assert config.dataset.sequences == ("MIO01", "index/MIO02")
    assert config.dataset.device == "g2"


def test_cli_spells_the_selection_the_same_for_a_dataset_with_its_own_rule() -> None:
    config = tyro.cli(convert.Config, args=["show3d", "--sequences", "SPI102", "LYA722/birdhousetoy_shaking_8eca"])
    assert isinstance(config.dataset, Show3dConfig)
    assert config.dataset.sequences == ("SPI102", "LYA722/birdhousetoy_shaking_8eca")


@pytest.mark.parametrize("args", [["--sequences", "MIO01", "msd"], ["--sequence", "MIO01", "msd"]], ids=["verb-sequences", "verb-sequence"])
def test_cli_refuses_the_old_verb_level_flags(args: list[str]) -> None:
    with pytest.raises(SystemExit):
        tyro.cli(convert.Config, args=args)


def run_convert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: convert.Config) -> list[str]:
    """Run ``dataforge-convert`` over four discovered robocap sequences ``s0``..``s3``; return its prefetch and convert events."""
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
    convert.main(config)
    return events


def test_convert_prefetches_each_next_selected_sequence_while_converting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events = run_convert(tmp_path, monkeypatch, convert.Config(dataset=RobocapConfig(sequences=("s3", "s0", "s2"))))
    assert [event for event in events if event.startswith("convert")] == ["convert src-s0", "convert src-s2", "convert src-s3"]
    assert sorted(event for event in events if event.startswith("prefetch")) == ["prefetch src-s2 during src-s0", "prefetch src-s3 during src-s2"]
    # A sequence's prefetch has finished before that sequence converts.
    assert events.index("prefetch src-s2 during src-s0") < events.index("convert src-s2")
    assert events.index("prefetch src-s3 during src-s2") < events.index("convert src-s3")


def test_convert_max_sequences_takes_the_first_of_the_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events = run_convert(tmp_path, monkeypatch, convert.Config(dataset=RobocapConfig(sequences=("s3", "s1", "s2")), max_sequences=2))
    assert [event for event in events if event.startswith("convert")] == ["convert src-s1", "convert src-s2"]


# Their download fetches or verifies the whole corpus (or, for the DAS-Ego releases, only the listing).
WHOLE_CORPUS_DOWNLOADS: tuple[str, ...] = ("msd", "robocap", "tum-vi", "tartanair", "vslam-lab", "insta360", "selfcap", "wildcap", "genrobot", "gen-humanego")


@pytest.mark.parametrize("command", WHOLE_CORPUS_DOWNLOADS)
def test_download_refuses_a_selection_it_cannot_honour(command: str, monkeypatch: pytest.MonkeyPatch) -> None:
    config = replace(dataset_defaults[command], sequences=("anything",))
    monkeypatch.setattr(type(config.setup()), "download", lambda self: pytest.fail("fetched despite the selection"))
    with pytest.raises(ValueError, match=f"dataforge-download {command} cannot fetch a selection"):
        download.main(download.Config(dataset=config))


def test_download_refuses_a_selection_beside_list_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    config = replace(dataset_defaults["umetrack"], sequences=("anything",))
    monkeypatch.setattr(type(config.setup()), "remote_sequences", lambda self: pytest.fail("listed despite the selection"))
    with pytest.raises(ValueError, match="--list-remote lists every sequence"):
        download.main(download.Config(dataset=config, list_remote=True))
