"""TUM-VI (the TUM Visual-Inertial benchmark, 512x512 16-bit release): an ASL-format dataset (``dataforge.datasets.asl``).

Each local ``dataset-<name>_512_16`` directory (``asl_tumvi_source`` describes the layout) becomes ``tum-vi__<name>``, with
the layers ``dataforge.datasets.asl`` describes. What TUM-VI adds to the shared path:

* the cameras are Kalibr's ``dso/camchain.yaml``: KB4 (equidistant) pinholes, ``rig_T_cam`` = ``T_cam_imu`` inverted.
  The 16-bit PNGs go to the encoder as they are. They carry ~12 significant bits (values in steps of 16); the 8-bit
  video keeps the top 8 (room1's median grey is ~29), while RootSLAM reads the 16-bit PNGs;
* the ground truth is mocap0. Outside the motion-capture room there is none, so the corridor, magistrale and slides
  runs have ground truth at their start and end only; the gt layer's spans show it (in-room occlusions split them too:
  room1 has 2 spans, room2 6, room3 5, so a span count is not a count of room visits);
* the noise model is ``dso/imu_config.yaml``, Kalibr's inflated values.
"""

from __future__ import annotations

import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from simplecv.imu_calibration import ImuCalibration

from dataforge import paths, transports
from dataforge.datasets.asl import AslConfig, AslDataset, AslLayout
from dataforge.datasets.asl_tumvi_source import read_camchain, read_imu_noise
from dataforge.datasets.base import RemoteSequence
from dataforge.kalibr import ImuNoise


def sequence_name(directory: Path) -> str:
    """``dataset-magistrale1_512_16`` → ``magistrale1``: the identity part and the segment id's suffix."""
    return directory.name.removeprefix("dataset-").removesuffix("_512_16")


def imu_calibration(sequence: Path) -> ImuCalibration:
    """``dso/imu_config.yaml``'s noise model, as the sensor_metadata layer carries it."""
    noise: ImuNoise = read_imu_noise(sequence / "dso/imu_config.yaml")
    return ImuCalibration(
        gyro_noise_density=noise.gyroscope_noise_density,
        accel_noise_density=noise.accelerometer_noise_density,
        gyro_bias_random_walk=noise.gyroscope_random_walk,
        accel_bias_random_walk=noise.accelerometer_random_walk,
        rate_hz=noise.update_rate,
        source="TUM-VI dso/imu_config.yaml (Kalibr; white noise x2 and bias random walk x10 over the Allan values, as the file states)",
    )


TARS_URL: str = "https://cdn3.vision.in.tum.de/tumvi/exported/euroc/512_16"
"""TUM's server for the ``512_16`` release: one ``dataset-<name>_512_16.tar`` per sequence, with a ``.md5`` beside it."""

TARS: dict[str, transports.FileIntegrity] = {
    "corridor1": transports.FileIntegrity(3_518_935_040, "md5", "05fb167d21b21fb68af6f674cd5afe9f"),
    "corridor2": transports.FileIntegrity(3_998_965_760, "md5", "0e4496fe05ebb13e66efdd0553b95785"),
    "corridor3": transports.FileIntegrity(3_402_803_200, "md5", "32a4533517ba9b8c334b9ebaf5c7491a"),
    "corridor4": transports.FileIntegrity(1_135_073_280, "md5", "2090088d7e636e095fdfd3da2a0c3274"),
    "corridor5": transports.FileIntegrity(3_472_885_760, "md5", "8dbb20f0bd5c434f460a0bb659f17a6a"),
    "magistrale1": transports.FileIntegrity(10_284_318_720, "md5", "ef6cfb4840308d4c0206c9334398aaf4"),
    "magistrale2": transports.FileIntegrity(7_205_877_760, "md5", "8858e9db09f418efe90c5fd0bad5e2c4"),
    "magistrale3": transports.FileIntegrity(6_348_554_240, "md5", "c84a0c01a8704e7ed96b27e8bab7cc78"),
    "magistrale4": transports.FileIntegrity(7_747_020_800, "md5", "e5a6f9a5f13b0fddef22817e1b025f37"),
    "magistrale5": transports.FileIntegrity(5_793_576_960, "md5", "0a1f37585c78a5b4bb1d31f97ebdb7d9"),
    "magistrale6": transports.FileIntegrity(7_117_148_160, "md5", "1a4df4d408c3c0a4b9cf36dfee00c96d"),
    "outdoors1": transports.FileIntegrity(17_645_230_080, "md5", "ff5b4221b93016b40a2c17f5b4c3ae3c"),
    "outdoors2": transports.FileIntegrity(12_085_012_480, "md5", "fa4218a762d3cc20bbea93e94613ae6c"),
    "outdoors3": transports.FileIntegrity(10_661_007_360, "md5", "1b7519a75897178a793749fe254dd0a6"),
    "outdoors4": transports.FileIntegrity(9_042_708_480, "md5", "c7b6d4c8113f8d4c9c9ab9c8475c2a5b"),
    "outdoors5": transports.FileIntegrity(10_718_085_120, "md5", "229ca01a18e19bc4b6aa45b66a58d3ba"),
    "outdoors6": transports.FileIntegrity(20_465_049_600, "md5", "b761930c37766fc8b911ccdfcdcc8a3e"),
    "outdoors7": transports.FileIntegrity(14_215_905_280, "md5", "c1c9db2a607f525147a24c61ad7ae6f9"),
    "outdoors8": transports.FileIntegrity(10_037_831_680, "md5", "455904dceddb9a11a7f0aeb9e3bb1743"),
    "room1": transports.FileIntegrity(1_707_110_400, "md5", "51d2b8d93ee4ada47ec0b2d10115dcf8"),
    "room2": transports.FileIntegrity(1_759_395_840, "md5", "412ec1596f2973a5cefac6a351a43486"),
    "room3": transports.FileIntegrity(1_742_612_480, "md5", "f38c8f3e30f06a1fb28e6b47e8702fc8"),
    "room4": transports.FileIntegrity(1_356_206_080, "md5", "8e2ec2c35ee40a54c9aaa5bc2b3c9d8c"),
    "room5": transports.FileIntegrity(1_696_430_080, "md5", "04d7d89ba18cc92a5fcd5eb4e57b0aaf"),
    "room6": transports.FileIntegrity(1_598_576_640, "md5", "92d51756530a5d0d8a742faa37b42bcf"),
    "slides1": transports.FileIntegrity(3_509_268_480, "md5", "2c66762137ca7e08e91963da8b8745af"),
    "slides2": transports.FileIntegrity(3_087_728_640, "md5", "1ba0d4a26cf002c1983af1dfec1bbf27"),
    "slides3": transports.FileIntegrity(4_523_458_560, "md5", "0c05dca729eecea2a7e58ffdffb4300f"),
}
"""Each sequence's tar: size and the MD5 TUM ships beside it (2026-11-30)."""

CONVERTED: tuple[str, ...] = ("mav0/cam0/", "mav0/cam1/", "mav0/imu0/", "mav0/mocap0/", "dso/camchain.yaml", "dso/imu_config.yaml")
"""What convert reads of a sequence, relative to its directory; the rest of ``dso/`` is not extracted."""


def sequence_names(sequences: tuple[str, ...] | None) -> list[str]:
    """``sequences`` (all 28 for None), each checked against TUM's tars.

    Raises:
        ValueError: A name TUM ships no tar for.
    """
    names: list[str] = list(TARS) if sequences is None else list(sequences)
    unknown: list[str] = [name for name in names if name not in TARS]
    if unknown:
        raise ValueError(f"tum-vi ships no sequence {', '.join(unknown)}; it has {', '.join(TARS)}")
    return names


def fetch_sequences(root: Path, sequences: tuple[str, ...] | None) -> None:
    """Fetch the tars of ``sequences`` (all 28 for None) and extract each one's ``CONVERTED`` members not yet on disk at their size."""
    names: list[str] = sequence_names(sequences)
    report: transports.FetchReport = transports.FetchReport()
    jobs: list[transports.FetchJob] = [tar_job(root, name) for name in names]
    list(transports.iter_verified_many(jobs, workers=STREAMS, report=report, config=transports.HEDGED))
    for name in names:
        extract(root, name)
    print(f"tum-vi download: {report.summary()}; extracted {len(names)} sequence(s)")


STREAMS: int = 16
"""TUM caps each connection near 14 MB/s: 16 ranged streams move ~100 MB/s (8: 104, 32: 100; 2026-12-08)."""


def tar_job(root: Path, name: str) -> transports.FetchJob:
    """The fetch of sequence ``name``'s tar into ``root``, checked against TUM's size and MD5."""
    return transports.FetchJob(f"{TARS_URL}/dataset-{name}_512_16.tar", root / f"dataset-{name}_512_16.tar", TARS[name])


def extract(root: Path, name: str) -> Path:
    """Extract the ``CONVERTED`` members of sequence ``name``'s tar not yet on disk at their size; returns the sequence directory."""
    with tarfile.open(root / f"dataset-{name}_512_16.tar") as archive:
        members: list[tarfile.TarInfo] = [
            member for member in archive
            if member.isfile() and member.name.partition("/")[2].startswith(CONVERTED)
            and not ((target := root / member.name).is_file() and target.stat().st_size == member.size)
        ]  # fmt: skip
        archive.extractall(root, members=members, filter="data")
    return root / f"dataset-{name}_512_16"


TUMVI: AslLayout = AslLayout(
    label="tum-vi",
    sequence_glob="dataset-*_512_16",
    sequence_name=sequence_name,
    required_files=(
        "mav0/cam0/data.csv",
        "mav0/cam1/data.csv",
        "mav0/imu0/data.csv",
        "mav0/mocap0/data.csv",
        "dso/camchain.yaml",
        "dso/imu_config.yaml",
    ),
    read_cameras=lambda sequence: read_camchain(sequence / "dso/camchain.yaml"),
    read_imu_calibration=imu_calibration,
    gt_csv="mav0/mocap0/data.csv",
    gt_source="mocap0 (motion capture, world_T_imu0; start and end only outside the room)",
    # Measured on room1: gravity read through the mocap0 rotation points +z at 0.997 of |g|.
    world_up="+z",
    chase_distance_m=3.0,
    # The stereo baseline is ~10 cm.
    image_plane_distance=0.1,
    fetch=fetch_sequences,
    archive=lambda name: f"dataset-{name}_512_16.tar",
)
"""TUM-VI's place in the ASL format."""


@dataclass
class TumViConfig(AslConfig):
    """TUM-VI: hardware-synchronized fisheye stereo, a 200 Hz IMU and motion-capture ground truth (raw ASL tree)."""

    command: ClassVar[str] = "tum-vi"
    """Registry key and CLI subcommand."""
    layout: ClassVar[AslLayout] = TUMVI
    """TUM-VI's calibration, ground truth and world."""
    _target: type = field(default_factory=lambda: TumViDataset)
    """Dataset class instantiated by ``setup()``."""
    root: Path = field(default_factory=lambda: paths.raw_root() / "tum-vi")
    """The raw tree holding the ``dataset-<name>_512_16`` directories; only read."""

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        """Two tars, 2.5 GB (sizes of TUM's server, 2026-11-30)."""
        return (
            "room4",  # 1.36 GB, all in the motion-capture room: ground truth throughout
            "corridor4",  # the smallest tar (1.14 GB): ground truth at the start and end only, gaps in the gt spans
        )


class TumViDataset(AslDataset):
    """TUM-VI: the shared ASL converter, plus the listing of TUM's per-sequence tars."""

    final_per_raw: ClassVar[float] = 0.0150
    """Measured 2026-12-07 on 20 of the 28 sequences, every one but outdoors (NAS ``dataforge-rrd/tum-vi``,
    timing/convert.jsonl of 2026-11-30): 1.22 GB of layers from 81.0 GB of tars."""

    def remote_files(self) -> transports.RemoteFiles:
        """One row per sequence: its tar, extracted as it lands."""
        root: Path = self.config.root
        return transports.RemoteFiles({name: [tar_job(root, name)] for name in sequence_names(self.config.sequences)}, streams=STREAMS, unpack=lambda name: [extract(root, name)])

    def remote_sequences(self) -> list[RemoteSequence]:
        """Every sequence's tar, grouped by environment (``corridor``, ``magistrale``, ``outdoors``, ``room``, ``slides``):
        where the run went decides its ground-truth coverage and its scene."""
        return [
            RemoteSequence(
                key=name, size_bytes=integrity.size_bytes, files=(f"dataset-{name}_512_16.tar", f"dataset-{name}_512_16"), group=name.rstrip("0123456789")
            )
            for name, integrity in TARS.items()
        ]
