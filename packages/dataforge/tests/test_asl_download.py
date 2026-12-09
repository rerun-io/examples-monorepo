"""EuRoC and TUM-VI downloads: the archives holding the selected sequences, and only the members convert reads."""

from __future__ import annotations

import io
import tarfile
from collections.abc import Iterator
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

EUROC_MEMBERS: tuple[str, ...] = (
    "mav0/cam0/data.csv", "mav0/cam0/data/1.png", "mav0/cam0/sensor.yaml", "mav0/cam1/data.csv", "mav0/cam1/sensor.yaml",
    "mav0/imu0/data.csv", "mav0/imu0/sensor.yaml", "mav0/state_groundtruth_estimate0/data.csv",
)
"""What the EuRoC converter reads; ``vicon0``, ``pointcloud0``, ``body.yaml`` and Finder residue stay in the archive."""
TUMVI_MEMBERS: tuple[str, ...] = (
    "mav0/cam0/data.csv", "mav0/cam0/data/1.png", "mav0/cam1/data.csv", "mav0/imu0/data.csv", "mav0/mocap0/data.csv",
    "dso/camchain.yaml", "dso/imu_config.yaml",
)
"""What the TUM-VI converter reads; the rest of ``dso/`` stays in the archive."""


def write_room(path: Path, room: str, sequences: list[str]) -> None:
    """A room archive as ETH ships it: per sequence a ROS bag and a deflated ASL zip."""
    with ZipFile(path, "w", ZIP_DEFLATED) as outer:
        for name in sequences:
            asl: io.BytesIO = io.BytesIO()
            with ZipFile(asl, "w", ZIP_DEFLATED) as inner:
                for member in (*EUROC_MEMBERS, "mav0/vicon0/data.csv", "mav0/pointcloud0/data.ply", "mav0/body.yaml", "__MACOSX/mav0/._x"):
                    inner.writestr(member, member)
            outer.writestr(f"{room}/{name}/{name}.zip", asl.getvalue())
            outer.writestr(f"{room}/{name}/{name}.bag", b"bag")


def files_under(root: Path) -> list[str]:
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())


def test_euroc_download_fetches_the_sequences_room_and_extracts_what_convert_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataforge import transports
    from dataforge.datasets.asl_euroc import EUROC_SEQUENCES, EurocConfig

    fetched: list[str] = []

    def fetch_many(jobs: list[transports.FetchJob], **_: object) -> Iterator[transports.FetchResult]:
        for job in jobs:
            fetched.append(job.dest.name)
            write_room(job.dest, job.dest.stem, [name for name, room in EUROC_SEQUENCES.items() if room == job.dest.stem])
            yield transports.FetchResult(job, True, 0.0)

    monkeypatch.setattr(transports, "iter_verified_many", fetch_many)
    dataset = EurocConfig(root=tmp_path, sequences=("V1_02_medium",)).setup()
    assert dataset.download_selects
    dataset.download()
    assert fetched == ["vicon_room1.zip"]
    assert files_under(tmp_path / "V1_02_medium") == sorted(EUROC_MEMBERS)
    assert not (tmp_path / "V1_01_easy").exists()
    # Convert deletes the frames and the archive; the small files stay for the gt and sensor_metadata rebuild.
    [(identity, source)] = dataset.discover()
    assert sorted(path.relative_to(tmp_path).as_posix() for path in dataset.raw_files(identity, source)) == [
        "V1_02_medium/mav0/cam0/data/1.png", "vicon_room1.zip",
    ]
    with pytest.raises(ValueError, match="MH_99"):
        EurocConfig(root=tmp_path, sequences=("MH_99",)).setup().download()


def test_tumvi_download_fetches_each_sequences_tar_and_extracts_what_convert_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataforge import transports
    from dataforge.datasets.asl_tumvi import TumViConfig

    fetched: list[str] = []

    def fetch_many(jobs: list[transports.FetchJob], **_: object) -> Iterator[transports.FetchResult]:
        for job in jobs:
            fetched.append(job.dest.name)
            top: str = job.dest.name.removesuffix(".tar")
            with tarfile.open(job.dest, "w") as archive:
                for member in (*TUMVI_MEMBERS, "dso/gt_imu.csv", "dso/cam0/camera.txt"):
                    data: bytes = member.encode()
                    info: tarfile.TarInfo = tarfile.TarInfo(f"{top}/{member}")
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
            yield transports.FetchResult(job, True, 0.0)

    monkeypatch.setattr(transports, "iter_verified_many", fetch_many)
    dataset = TumViConfig(root=tmp_path, sequences=("corridor4",)).setup()
    assert dataset.download_selects
    dataset.download()
    assert fetched == ["dataset-corridor4_512_16.tar"]
    assert files_under(tmp_path / "dataset-corridor4_512_16") == sorted(TUMVI_MEMBERS)
    assert [identity.sequence_key for identity, _ in dataset.discover()] == ["corridor4"]
    with pytest.raises(ValueError, match="room99"):
        TumViConfig(root=tmp_path, sequences=("room99",)).setup().download()
