"""``dataforge-smoke``: each open dataset's smoke sample, and the verbs it runs on it."""

from __future__ import annotations

from pathlib import Path

import pytest

OPEN_DATASETS: tuple[str, ...] = (
    "arkitscenes", "epfl", "euroc", "gsi-robocap", "hocap", "lamaria", "msd", "robocap", "show3d", "tartanair", "tum-vi", "umetrack", "vslam-lab",
)
"""Datasets whose raw data needs no person (no licence form, signed link, sign-in or gated repository); RoboCap is read in place."""


def test_every_open_dataset_names_a_smoke_sample() -> None:
    from dataforge.datasets.registry import dataset_defaults

    empty: list[str] = [command for command in OPEN_DATASETS if not dataset_defaults[command].smoke_sequences]
    assert not empty


def test_a_config_narrows_to_its_smoke_sample() -> None:
    from dataforge.datasets.hocap import HocapConfig

    config = HocapConfig()
    assert config.sequences is None
    assert config.smoke().sequences == config.smoke_sequences


@pytest.mark.parametrize(("device", "sequence"), [("index", "MIO09_short_1_updown"), ("g2", "MGO09_short_1_updown"), ("odyssey", "MOO09_short_1_updown")])
def test_msd_smokes_one_sequence_of_the_chosen_headset(device: str, sequence: str) -> None:
    from dataforge.datasets.msd import MsdConfig

    assert MsdConfig(device=device).smoke().sequences == (sequence,)  # pyrefly: ignore[bad-argument-type]


def test_tartanair_smoke_fetches_one_trajectory_and_converts_it() -> None:
    from dataforge.datasets.tartanair import TartanAirConfig

    smoke = TartanAirConfig(camera_set="equirect").smoke()
    assert smoke.trajectories == ("ArchVizTinyHouseDay/hard/P000",)
    assert smoke.sequences == ("ArchVizTinyHouseDay_hard_P000",)
    assert smoke.camera_set == "equirect"


def test_smoke_refuses_a_dataset_without_a_sample() -> None:
    from dataforge.apis import smoke
    from dataforge.datasets.egoexo4d import Egoexo4dConfig

    with pytest.raises(ValueError, match="no smoke sample"):
        smoke.main(smoke.Config(catalog_url="rerun+http://127.0.0.1:1", dataset=Egoexo4dConfig()))


def test_smoke_runs_each_verb_on_the_sample_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataforge.apis import convert, download, register, smoke
    from dataforge.datasets.umetrack import UmetrackConfig

    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(download, "main", lambda config: calls.append(("download", config.dataset.sequences)))
    monkeypatch.setattr(convert, "main", lambda config: calls.append(("convert", config.dataset.sequences)))
    monkeypatch.setattr(register, "main", lambda config: calls.append(("register", config.catalog_url)))
    sample = UmetrackConfig().smoke_sequences
    smoke.main(smoke.Config(catalog_url="rerun+http://127.0.0.1:51240", dataset=UmetrackConfig()))
    assert calls == [("download", sample), ("convert", sample), ("register", "rerun+http://127.0.0.1:51240")]


def test_keep_raw_also_keeps_a_dataset_that_deletes_its_own_raw_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """SHOW3D deletes its raw files by its own ``keep_raw``: ``dataforge-smoke --keep-raw`` sets it too."""
    from dataforge.apis import convert, download, register, smoke
    from dataforge.datasets.show3d import Show3dConfig

    calls: list[tuple[object, bool]] = []
    monkeypatch.setattr(download, "main", lambda config: None)
    monkeypatch.setattr(convert, "main", lambda config: calls.append((config.dataset.keep_raw, config.keep_raw)))
    monkeypatch.setattr(register, "main", lambda config: None)
    smoke.main(smoke.Config(catalog_url="rerun+http://127.0.0.1:51240", dataset=Show3dConfig(), keep_raw=True))
    smoke.main(smoke.Config(catalog_url="rerun+http://127.0.0.1:51240", dataset=Show3dConfig()))
    assert calls == [(True, True), (False, False)]


def test_a_download_that_cannot_select_gets_the_sample_without_its_sequences(monkeypatch: pytest.MonkeyPatch) -> None:
    """TartanAir's download takes the smoke trajectory, not ``--sequences`` (it refuses a selection); convert takes both."""
    from dataforge.apis import convert, download, register, smoke
    from dataforge.datasets.tartanair import TartanAirConfig

    calls: list[tuple[str, object, object]] = []
    monkeypatch.setattr(download, "main", lambda config: calls.append(("download", config.dataset.sequences, config.dataset.trajectories)))
    monkeypatch.setattr(convert, "main", lambda config: calls.append(("convert", config.dataset.sequences, config.dataset.trajectories)))
    monkeypatch.setattr(register, "main", lambda config: None)
    smoke.main(smoke.Config(catalog_url="rerun+http://127.0.0.1:51240", dataset=TartanAirConfig()))
    trajectory = ("ArchVizTinyHouseDay/hard/P000",)
    assert calls == [("download", None, trajectory), ("convert", ("ArchVizTinyHouseDay_hard_P000",), trajectory)]


def test_smoke_runs_the_gpu_step_of_a_dataset_with_gpu_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataforge.apis import convert, download, register, smoke
    from dataforge.datasets.gsi_robocap import GsiRobocapConfig

    calls: list[object] = []
    monkeypatch.setattr(download, "main", lambda config: calls.append("download"))
    monkeypatch.setattr(convert, "main", lambda config: calls.append("convert"))
    monkeypatch.setattr(register, "main", lambda config: calls.append("register"))
    monkeypatch.setattr(smoke.subprocess, "run", lambda command, check: calls.append(command))
    config = GsiRobocapConfig()
    smoke.main(smoke.Config(catalog_url="rerun+http://127.0.0.1:51240", dataset=config))
    assert calls == [
        "download",
        "convert",
        ["pixi", "run", "--frozen", "-e", "dataforge-soma-x", "dataforge-soma-x", "--dataset", "gsi-robocap", "--sequences", *config.smoke_sequences],
        "register",
    ]


LISTED: tuple[str, ...] = ("assembly101", "epfl", "gsi-robocap", "harmony4d", "hocap", "umetrack")
"""Datasets whose source the code lists (``remote_sequences``); MSD lists its source in ``discover``."""


@pytest.mark.integration
@pytest.mark.parametrize("command", LISTED)
def test_the_source_still_lists_every_smoke_id(command: str, tmp_path: Path) -> None:
    """A smoke id names a listed key or a sequence inside one (HO-Cap lists subject archives, the ids name sequences in them)."""
    from dataclasses import replace

    from dataforge.datasets.registry import dataset_defaults

    config = replace(dataset_defaults[command], root=tmp_path)  # pyrefly: ignore[unexpected-keyword]  (every listed config has a root)
    keys: set[str] = {row.key for row in config.setup().remote_sequences()}
    missing: list[str] = [entry for entry in config.smoke_sequences if not any(entry == key or entry.startswith(f"{key}/") for key in keys)]
    assert not missing


@pytest.mark.integration
@pytest.mark.parametrize("device", ["index", "g2", "odyssey"])
def test_msd_still_lists_its_smoke_sequence(device: str, tmp_path: Path) -> None:
    from dataforge.datasets.msd import MsdConfig, MsdDataset

    config = MsdConfig(device=device, root=tmp_path)  # pyrefly: ignore[bad-argument-type]
    stems: set[str] = {source.sequence for source in MsdDataset(config).list_hub()}
    assert set(config.smoke_sequences) <= stems
