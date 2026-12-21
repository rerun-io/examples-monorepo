"""Monado SLAM Datasets (MSD): VR headset captures → a base, a gt and a sensor_metadata rrd per sequence.

Upstream is the HuggingFace dataset ``collabora/monado-slam-datasets`` (CC-BY 4.0),
a tree of per-sequence zip archives::

    M_monado_datasets/<device_dir>/<collection>/<SEQ>.zip     (or .z01 .z02 … .zip)
    M_monado_datasets/<device_dir>/extras/calibration.json

Inside an archive: ``<SEQ>/mav0/cam<N>/data/<ts>.png`` grayscale frames plus a
``cam<N>/data.csv`` index, ``imu0/data.csv`` (~1 kHz), ``gt/data.csv`` (~1 kHz),
and on the Reverb G2 / Odyssey+ a 50 Hz ``mag0/data.csv``. Where a stream also
ships ``data.raw.csv`` / ``data.extra.csv`` siblings, the converter reads only
``data.csv``.

Five invariants hold across everything below, and every one of them is a thing
this converter would break silently rather than loudly:

* **Raw is not kept.** The corpus is ~350 GB of PNG sequences. ``download``
  fetches the selected sequences' archives and writes the device's listing, which
  ``discover`` reads offline; ``convert`` reads only those local files, streams
  each sequence's PNGs through the AV1 encoder, and names the archives as
  ``raw_files``, so ``dataforge-convert`` deletes them once the sequence converts.
* **One clock, no resampling.** Every csv timestamp is nanoseconds on one
  monotonic device clock (values around 1e13, not a Unix epoch). ``video_time``
  is that clock minus ``start_time_ns``, the earliest sample of any stream
  *including* ``gt``, because the two layers must share an origin.
* **The rig frame is the IMU frame.** ``rig_T_cam`` is basalt's ``T_imu_cam`` with
  no inversion, and the rig node states ``reference = "imu_00"``.
* **Frames are encoded upright.** Each camera is rotated by the quarter turn that
  aligns its image-up with the headset's up, both derived from the calibration,
  and its calibration is rotated with it; the turn is stored as
  ``image_rotation_cw_deg`` on the camera node. One uniform rule, so the Index's
  and the Odyssey+'s upright cameras answer zero turns and are untouched, while
  all four of the Reverb G2's rolled cameras stop showing the room sideways.
* **Two per-device claims are not in the corpus** — the world up axis and the
  follow frame. ``MSD_DEVICES`` holds both; ``convert`` re-checks each against
  the sequence in front of it and *warns*, because every rrd of a device must
  agree and one disagreeing is news rather than a reason to reorient it alone.

Each sequence becomes a ``base`` rrd (video, IMU, magnetometer), a ``gt`` rrd
(``world_T_rig`` at the full ~1 kHz rate, plus its path and trail) and a
``gt.csv`` sidecar, all under one recording id, following the rule in
``packages/dataforge/README.md#the-layer-rule``. ``--device`` picks the corpus
*and* the catalog dataset (``dataforge.<tier>.msd-index``, ``dataforge.<tier>.msd-g2``, ``dataforge.<tier>.msd-odyssey``).

What was measured, what it answered, and why each format decision went the way
it did is in ``packages/dataforge/docs/msd.md``. Three modules hold what is not
MSD-specific: ``dataforge.archives`` reads archive members,
``dataforge.basalt`` validates the calibration, and ``dataforge.euroc`` decodes
the csv streams. What is left here is the device table and the verbs that drive the two
layers; ``dataforge.world_up`` measures the axis its claims rest on.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np
import rerun.blueprint as rrb
import serde
import serde.json
from huggingface_hub import HfApi, RepoFile
from jaxtyping import Float64
from numpy import ndarray
from simplecv.imu_calibration import ImuCalibration

from dataforge import blueprints, paths, records, schema, transports, writing
from dataforge.archives import group_archives, open_member_reader, remove_tree, resolve_seven_zip
from dataforge.basalt import CalibratedCamera, FollowFrame, follow_frame, parse_calibration, parse_imu_noise
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig, RemoteSequence
from dataforge.datasets.msd_layers import (
    GT_SIDECAR_NAME,
    IMU,
    MAG,
    RIG,
    GtSummary,
    MeasuredUp,
    MsdDevice,
    MsdDeviceChoice,
    SequenceStreams,
    read_sequence,
    write_base_layer,
    write_gt_layer,
    write_sensor_metadata_layer,
)
from dataforge.identity import SequenceIdentity
from dataforge.video_encoding import require_av1_nvenc, resolve_ffmpeg
from dataforge.world_up import WorldUpAxis

REVISION: str = "74c07d42d980c55775dd0edc06e58c486b848be1"
REPO_ID: str = "collabora/monado-slam-datasets"
"""HuggingFace dataset repo holding every MSD device."""
REPO_ROOT: str = "M_monado_datasets"
"""Top-level directory inside the repo; every device tree hangs off it."""
FOLLOW_FRAME_TOLERANCE_DEG: float = 5.0
"""How far a declared ``FollowFrame`` axis may sit from the calibration's before ``convert`` warns."""


MSD_DEVICES: dict[MsdDeviceChoice, MsdDevice] = {
    "index": MsdDevice(
        hf_dir="MI_valve_index",
        collections=(
            "MIO_others",
            "MIP_playing/MIPB_beat_saber",
            "MIP_playing/MIPP_pistol_whip",
            "MIP_playing/MIPT_thrill_of_the_fight",
        ),
        num_cameras=2,
        has_magnetometer=False,
        label="valve-index",
        # Measured on MIO09_short_1_updown: +y at 0.96 of |g|. OpenVR worlds are
        # right-handed Y-up, so Lighthouse ground truth agreeing is expected. The
        # measurement is not a restatement of the raw samples: over that window the
        # accelerometer's own mean points along the headset's -x, and only the gt
        # rotation (123..142 deg from identity there) turns it into world +y.
        world_up="+y",
        # follow_frame(calibration.json) on 2026-09-06: the front pair looks along rig +z
        # and its 13.4 cm baseline runs along rig y, so up is rig -x — the axis MIO09's
        # raw accelerometer mean already picked out. The Index alone carries no camera
        # roll: image-up lands within 1.2 deg of this up.
        follow=FollowFrame(forward=(0.009, 0.0, 1.0), up=(-1.0, 0.001, 0.009)),
        gt_source="lighthouse",
    ),
    "g2": MsdDevice(
        hf_dir="MG_reverb_g2",
        collections=("MGO_others",),
        num_cameras=4,
        has_magnetometer=True,
        label="reverb-g2",
        # Measured on MGO09_short_1_updown: +y at 0.98 of |g|. The MoCap rig
        # documents no convention, and the sign comes entirely from the gt
        # rotation — the raw accelerometer mean points along the headset's -y.
        world_up="+y",
        # follow_frame(calibration.json) on 2026-09-06 over cam0/cam1, the front pair
        # (cam2 and cam3 look along rig -x and +x, i.e. sideways). Their 10.8 cm baseline
        # runs along rig x, so up is rig -y — again where MGO09's raw accelerometer mean
        # points, and it puts the front pair 15.6 deg below the horizon, where tracking
        # cameras are aimed. All four G2 cameras are mounted rolled: image-up is rig +x,
        # a full 90 deg off this up, which is why the baseline and not image-up fixes it.
        follow=FollowFrame(forward=(-0.001, 0.268, 0.963), up=(0.006, -0.963, 0.268)),
        gt_source="mocap",
    ),
    "odyssey": MsdDevice(
        hf_dir="MO_odyssey_plus",
        collections=("MOO_others",),
        num_cameras=2,
        has_magnetometer=True,
        label="odyssey-plus",
        # Measured on MOO09_short_1_updown: +y at 0.93 of |g|; same undocumented
        # MoCap rig as the G2, and the same Y-up answer.
        world_up="+y",
        # follow_frame(calibration.json) on 2026-09-06: a 10.6 cm baseline along rig x
        # and an optical axis pitched 21.3 deg down from it, so up is rig -y. Like the
        # Index and unlike the G2 these cameras are upright — image-up is 0.3 deg away.
        follow=FollowFrame(forward=(0.002, 0.364, 0.932), up=(0.0, -0.932, 0.364)),
        gt_source="mocap",
    ),
}
"""The three headsets MSD covers, keyed by the ``--device`` literal.

``world_up`` and ``follow`` are claims about data rather than facts read out of
the corpus, and this is where both are settled. Each device's comment above
records what its own answer came from; the evidence behind all three, and why the
baseline and not image-up fixes the follow frame, is in
``packages/dataforge/docs/msd.md``.

They are written down here rather than derived at use because ``register`` builds
a device's default blueprint from the registry alone — no sequence, no
calibration on disk — so the eye and the world axes have to be placeable without
either. ``warn_on_follow_frame`` and ``warn_on_world_up`` re-check them per
sequence and warn rather than re-aiming or reorienting a single rrd out of step
with the rest.
"""


CHASE_DISTANCE_M: float = 1.5
"""How far the chase eye sits from the trail: a headset played in place moves under a metre."""

FLOOR_M: float = -2.8
"""Estimated floor height on world +y, where the ground grid lies: the origin of every MSD world sits above the headset.
The headset's median height in the *09_short_1_updown smoke segments is -1.17 (G2), -1.21 (Index) and -1.19 m (Odyssey);
less a 1.6 m standing eye height, that is -2.8 m. An estimate: the release ships no floor."""


@serde.serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class MsdSource:
    """One sequence as the Hub listing names it; ``convert`` needs nothing else."""

    collection: str
    """Leaf name of the collection the archive sits in, e.g. ``MIO_others``; also the identity's first part."""
    sequence: str
    """Archive stem, which is also the top-level directory inside it (e.g. ``MIO09_short_1_updown``)."""
    archive_paths: tuple[str, ...]
    """Repo-relative archive files, ``.z01``… first and the closing ``.zip`` last."""
    archive_bytes: int
    """Total download size of ``archive_paths``, from the repo listing."""


@serde.serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class MsdListing:
    """``<root>/M_monado_datasets/<device_dir>/sequences.json``: the device's sequences at ``revision``, as ``download`` listed
    them on the Hub; ``discover`` reads it, so it needs no network."""

    revision: str
    """Hub commit the listing (and every archive fetched beside it) comes from."""
    sequences: list[MsdSource]
    """Every sequence of the device, in ``discover`` order, whether or not its archives were fetched."""


@dataclass
class MsdConfig(DataforgeDatasetConfig):
    """Monado SLAM Datasets: one VR headset's stereo/quad camera + IMU sequences."""

    command: ClassVar[str] = "msd"
    """Registry key and CLI subcommand; ``--device`` picks the catalog dataset."""

    _target: type = field(default_factory=lambda: MsdDataset)
    """Dataset class instantiated by ``setup()``."""
    device: MsdDeviceChoice = "index"
    """Headset to work on; also the catalog dataset (``dataforge.<tier>.msd-<device>``)."""
    root: Path = field(default_factory=lambda: paths.raw_root() / "msd")
    """Raw tree: the listing, the calibration and the selected sequences' archives that ``download`` fetched, plus each
    sequence's extractions and temp mp4s under ``work/`` while it converts. ``dataforge-convert`` deletes a converted
    sequence's archives unless ``--keep-raw``."""
    revision: str = REVISION
    """Pinned Hub commit; a deliberate override must be a full lowercase commit SHA."""

    def __post_init__(self) -> None:
        super().__post_init__()
        transports.require_commit_sha(self.revision)

    @property
    def name(self) -> str:
        """Identity ``dataset`` part, and the catalog dataset after the ``dataforge.<tier>.`` prefix: one per device layout."""
        return f"{self.command}-{self.device}"

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        """Per headset: its shortest sequence (``*09_short_1_updown``) and one that stresses tracking."""
        if self.device == "index":
            # MIO09 0.10 GB; MIPB07, the smallest game session (4.6 GB): fast Beat Saber motion
            return ("MIO_others/MIO09_short_1_updown", "MIPB_beat_saber/MIPB07_beatsaber_fitbeat_expertplus_2")
        if self.device == "g2":
            # MGO09 0.08 GB; MGO14 (2.0 GB): flickering light
            return ("MGO_others/MGO09_short_1_updown", "MGO_others/MGO14_flickering_light")
        # MOO09 0.05 GB; MOO14 (1.9 GB): flickering light
        return ("MOO_others/MOO09_short_1_updown", "MOO_others/MOO14_flickering_light")


def list_collection_files(repo_id: str, collection_path: str, revision: str) -> list[tuple[str, int]]:
    """List one remote collection directory as ``(repo-relative path, size in bytes)``.

    The whole HF listing surface of this dataset, isolated so tests can replace
    it with a literal tree.

    Args:
        repo_id: Hub dataset repo, normally ``REPO_ID``.
        collection_path: Repo-relative directory to list (not recursive).
        revision: Full pinned commit SHA.

    Returns:
        One entry per *file* directly inside the directory; subdirectories are dropped.
    """
    transports.require_commit_sha(revision)
    entries = HfApi().list_repo_tree(repo_id, path_in_repo=collection_path, repo_type="dataset", revision=revision)
    return [(entry.path, entry.size) for entry in entries if isinstance(entry, RepoFile)]


def camera_views(num_cameras: int) -> list[rrb.Spatial2DView]:
    """One 2D pane per camera, labelled the way the archives name them (``cam0``…)."""
    return [blueprints.camera_view(f"cam{index}", RIG, index) for index in range(num_cameras)]


def build_blueprint(num_cameras: int, *, has_magnetometer: bool, world_up: WorldUpAxis) -> rrb.Blueprint:
    """Default layout: the rig in 3D beside a camera grid, over the sensor plots.

    Args:
        num_cameras: Cameras the device carries; the grid holds one pane each.
        has_magnetometer: Whether to add the third plot pane.
        world_up: The device's declared world up axis; it orients the chase eye.

    Returns:
        The blueprint embedded in every base-layer rrd of this device and
        registered as the catalog dataset's default.
    """
    plots: list[rrb.TimeSeriesView] = blueprints.imu_plots(RIG, IMU)
    if has_magnetometer:
        plots.append(blueprints.sensor_plot("Magnetometer", schema.mag_path(RIG, MAG), schema.field_path(RIG, MAG)))
    return blueprints.rig_blueprint(
        camera_views(num_cameras),
        rig=RIG,
        run_source=schema.GT_RUN_SOURCE,
        chase=blueprints.ChaseEye(world_up, CHASE_DISTANCE_M, FLOOR_M),
        plots=plots,
    )


def build_table_blueprint(num_cameras: int, *, world_up: WorldUpAxis) -> rrb.Blueprint:
    """Segment-table preview card: the 3D rig with no video textures, plus ``cam0``.

    Args:
        num_cameras: Cameras the device carries; all but ``cam0``'s video are excluded.
        world_up: The device's declared world up axis; it orients the chase eye.
    """
    return blueprints.table_blueprint(
        num_cameras,
        rig=RIG,
        run_source=schema.GT_RUN_SOURCE,
        chase=blueprints.ChaseEye(world_up, CHASE_DISTANCE_M, FLOOR_M),
        front_pane=blueprints.camera_view("cam0", RIG, 0),
    )


@dataclass(frozen=True, slots=True)
class SequencePaths:
    """Where one sequence's conversion reads and writes; ``convert`` works these out once."""

    archives: tuple[Path, ...]
    """Local archive volume paths, parts first and the closing ``.zip`` last."""
    work_dir: Path
    """Scratch directory for the encoded mp4s and any extraction; deleted after the sequence, converted or not."""
    target: Path
    """Final base-layer rrd path."""
    gt_target: Path
    """Final gt-layer rrd path, a sibling of the same recording id."""
    metadata_target: Path
    """Final sensor_metadata-layer rrd path: the IMU noise model and time shift, from the calibration alone."""
    sidecar: Path
    """Final ``gt.csv`` sidecar path: the one archive member the gt layer still needs
    once the archive itself is gone."""


class MsdDataset(DataforgeDataset[MsdConfig, MsdSource]):
    """Converts one MSD headset's sequences into a base and a gt layer each."""

    def __init__(self, config: MsdConfig) -> None:
        super().__init__(config)
        self.device: MsdDevice = MSD_DEVICES[config.device]

    download_selects = True
    """``download()`` fetches the archives of the selected sequences, every sequence of the device when unset."""

    final_per_raw = 0.037
    """G2: 0.037 over 7 sequences (27.0 GB of archives -> 0.99 GB, ``dataforge-rrd/msd-g2-*/timing`` and the 2026-12-01 smoke);
    the smoke run's Index and Odyssey+ sequences wrote 0.032 and 0.046. The archives hold raw PNGs; the rrds AV1."""

    @property
    def listing_path(self) -> Path:
        """Where ``download`` writes the device's ``MsdListing``."""
        return self.config.root / REPO_ROOT / self.device.hf_dir / "sequences.json"

    def identity(self, source: MsdSource) -> SequenceIdentity:
        """The sequence's identity: ``<collection leaf>/<sequence>`` within the device's dataset."""
        return SequenceIdentity(dataset=self.config.name, parts=(source.collection, source.sequence))

    def list_hub(self) -> list[MsdSource]:
        """Enumerate the device's sequences on the Hub at the pinned revision.

        Collections are listed in the device's declared order and sequences
        sorted within each, so the same repo revision always yields the same list.
        """
        sources: list[MsdSource] = []
        for collection in self.device.collections:
            collection_path: str = f"{REPO_ROOT}/{self.device.hf_dir}/{collection}"
            entries: list[tuple[str, int]] = list_collection_files(REPO_ID, collection_path, revision=self.config.revision)
            leaf: str = collection.rsplit("/", 1)[-1]
            for stem, volumes in group_archives(entries).items():
                sources.append(
                    MsdSource(
                        collection=leaf,
                        sequence=stem,
                        archive_paths=tuple(path for path, _ in volumes),
                        archive_bytes=sum(size for _, size in volumes),
                    )
                )
        return sources

    def remote_sequences(self) -> list[RemoteSequence]:
        """The device's sequences from the Hub listing, keyed ``<collection>/<sequence>`` (the sequence key ``select`` matches),
        grouped by collection (``MIO_others``, ``MIO_tracking`` ...): the recording kind."""
        return [
            RemoteSequence(self.identity(source).sequence_key, source.archive_bytes, source.archive_paths, group=source.collection)
            for source in self.list_hub()
        ]

    def discover(self) -> list[tuple[SequenceIdentity, MsdSource]]:
        """Every sequence of the device, read from the listing ``download`` wrote: no network.

        A listing of another revision is refused: the archives beside it are that revision's, and the rrd would record
        the wrong tree.
        """
        path: Path = self.listing_path
        if not path.is_file():
            raise FileNotFoundError(f"no sequence listing at {path}: run `dataforge-download msd --device {self.config.device}` first")
        listing: MsdListing = records.read_json(path, MsdListing)
        if listing.revision != self.config.revision:
            raise ValueError(
                f"{path} lists revision {listing.revision}, not {self.config.revision}: "
                f"run `dataforge-download msd --device {self.config.device} --revision {self.config.revision}` again"
            )
        return [(self.identity(source), source) for source in listing.sequences]

    def default_blueprint(self) -> rrb.Blueprint:
        """Device-wide layout: every sequence of one headset has the same sensors."""
        return build_blueprint(self.device.num_cameras, has_magnetometer=self.device.has_magnetometer, world_up=self.device.world_up)

    def table_blueprint(self) -> rrb.Blueprint:
        """Cheap preview card for the device's segment table."""
        return build_table_blueprint(self.device.num_cameras, world_up=self.device.world_up)

    @property
    def calibration_path(self) -> str:
        """Repo-relative path of the device's basalt calibration."""
        return f"{REPO_ROOT}/{self.device.hf_dir}/extras/calibration.json"

    def calibration_file(self, identity: SequenceIdentity) -> Path:
        """The device's ``calibration.json`` under ``root``, which ``download`` fetched; refused, naming that download, if missing."""
        local_path: Path = self.config.root / self.calibration_path
        if not local_path.is_file():
            raise FileNotFoundError(f"no calibration at {local_path}: run {self.download_command(identity)} first")
        return local_path

    def download_command(self, identity: SequenceIdentity) -> str:
        """The ``dataforge-download`` call that fetches this sequence's raw files and the device's calibration."""
        return f"`dataforge-download msd --device {self.config.device} --sequences {identity.sequence_key}`"

    def imu_noise(self, path: Path, data: bytes) -> ImuCalibration:
        """The headset IMU's noise model from ``data``, the bytes of its ``calibration.json`` at ``path``."""
        return parse_imu_noise(data, origin=str(path), label=f"MSD {self.config.device}: basalt {self.calibration_path}")

    def download(self) -> None:
        """List the device on the Hub, write that listing, then fetch the calibration and the selected sequences' archives.

        No selection fetches every sequence of the device. The listing always names every sequence, so ``discover``
        (and with it ``convert``) runs offline from ``root``. A volume set already complete on disk (by the listed size)
        is not fetched again; the Hub fetch checks what it transfers.
        """
        selected: list[MsdSource] = self.fetch_listing()
        for source in selected:
            self.fetch_archives(source)
        print(f"  listing → {self.listing_path}, calibration → {self.config.root / self.calibration_path}")

    def fetch_listing(self) -> list[MsdSource]:
        """List the device on the Hub, write that listing and fetch the calibration; return the selected sequences."""
        listed: list[tuple[SequenceIdentity, MsdSource]] = [(self.identity(source), source) for source in self.list_hub()]
        selected: list[tuple[SequenceIdentity, MsdSource]] = self.select(listed)
        with writing.atomic_write(self.listing_path) as staged:
            staged.write_text(serde.json.to_json(MsdListing(revision=self.config.revision, sequences=[source for _, source in listed])))
        transports.hf_fetch(REPO_ID, allow_patterns=[self.calibration_path], local_dir=self.config.root, revision=self.config.revision)
        total_bytes: int = sum(source.archive_bytes for _, source in selected)
        print(f"{self.config.name}: {len(selected)} of {len(listed)} sequence(s), {total_bytes / 1e9:.1f} GB of archives → {self.config.root}")
        return [source for _, source in selected]

    def remote_files(self) -> transports.RemoteFiles:
        """One row per sequence: its archive volumes (sha256 from one Hub paths call); the listing and calibration come first."""
        sources: list[MsdSource] = self.fetch_listing()
        names: list[str] = [name for source in sources for name in source.archive_paths]
        files: dict[str, transports.HfFileInfo] = {file.path: file for file in transports.hf_lfs_files(REPO_ID, names, revision=self.config.revision)}
        return transports.RemoteFiles(
            {
                self.identity(source).sequence_key: transports.hf_jobs(
                    REPO_ID, [files[name] for name in source.archive_paths], local_dir=self.config.root, revision=self.config.revision
                )
                for source in sources
            }
        )

    def sequence_paths(self, identity: SequenceIdentity, source: MsdSource, *, force: bool = False) -> SequencePaths:
        """Everywhere this sequence's conversion touches disk, worked out in one place; layer files by ``self.targets``."""
        targets: dict[str, Path] = self.targets(identity, force=force)
        return SequencePaths(
            archives=self.archives(source),
            work_dir=self.config.root / "work" / source.sequence,
            target=targets[paths.BASE_LAYER],
            gt_target=targets[paths.GT_LAYER],
            metadata_target=targets[paths.SENSOR_METADATA_LAYER],
            sidecar=paths.sidecar_path(paths.output_root(), identity, GT_SIDECAR_NAME),
        )

    def archives(self, source: MsdSource) -> tuple[Path, ...]:
        """Local archive volume paths of one sequence, parts first and the closing ``.zip`` last."""
        return tuple(self.config.root / archive_path for archive_path in source.archive_paths)

    def raw_files(self, identity: SequenceIdentity, source: MsdSource) -> tuple[Path, ...]:
        """The sequence's archive volumes. The calibration stays: the sensor_metadata layer rebuilds from it."""
        return self.archives(source)

    def fetch_archives(self, source: MsdSource) -> None:
        """Fetch one sequence's volumes unless all are on disk at the listed size; the Hub resumes incomplete ones."""
        archives: tuple[Path, ...] = self.archives(source)
        if all(path.is_file() for path in archives) and sum(path.stat().st_size for path in archives) == source.archive_bytes:
            return
        transports.hf_fetch(REPO_ID, allow_patterns=list(source.archive_paths), local_dir=self.config.root, revision=self.config.revision)

    def convert(self, identity: SequenceIdentity, source: MsdSource, *, force: bool) -> Path:
        """Write whichever of the three layers is missing, reading the downloaded archive only if base needs it.

        Nothing is fetched here: every input is a local file ``download`` left in ``root``. Per README#the-layer-rule
        the **base** layer is the only step that needs the archive: it is a faithful conversion of the raw sequence,
        and once it is published ``dataforge-convert`` deletes the multi-gigabyte source (``raw_files``). What the
        **gt** layer needs then is a ~1 kHz csv, so that one member is kept verbatim as a sidecar and gt is rebuilt
        from it plus the base rrd — no archive, no encode, seconds instead of an hour. The **sensor_metadata** layer
        (the IMU noise model and its zero time shift) needs only the device's few-kilobyte ``calibration.json``.
        Three cases follow:

        * all three rrds exist → nothing to do.
        * base exists, and gt exists or its sidecar does → rebuild whichever of gt
          and sensor_metadata is missing, with no archive.
        * anything else → read the archive, encode, and stage all four files; a
          missing archive is refused with the ``dataforge-download`` to run.

        A full conversion stages base, gt, the sidecar and sensor_metadata in temp
        files and publishes them back to back, so a corpus never holds a base rrd
        whose gt pass died halfway; nothing is ever unlinked first, because a catalog
        server may hold the current file open. ``--force`` bypasses the skip
        checks and nothing else.

        The mp4s and any extraction directory are removed whether the base is
        written or not, so the next attempt starts from a clean scratch dir; the
        archive itself is never deleted here. Nothing outside ``root`` is ever
        deleted.

        Returns:
            The base rrd path, because that is the layer every dataforge verb keys on.
        """
        locations: SequencePaths = self.sequence_paths(identity, source, force=force)
        base_done: bool = writing.should_skip(locations.target, force=force)
        gt_done: bool = writing.should_skip(locations.gt_target, force=force)
        metadata_done: bool = writing.should_skip(locations.metadata_target, force=force)
        if base_done and gt_done and metadata_done:
            print(f"skip {identity.sequence_key} → {locations.target} + {locations.gt_target} + {locations.metadata_target}")
            return locations.target
        if base_done and (gt_done or locations.sidecar.is_file()):
            if not gt_done:
                with writing.atomic_write(locations.gt_target) as staged_gt:
                    rebuilt: GtSummary = write_gt_layer(
                        identity, staged_gt, base_rrd=locations.target, sidecar=locations.sidecar, profile=self.device
                    )
                self.warn_on_world_up(source, rebuilt.measured)
                print(
                    f"rebuilt gt {identity.sequence_key} → {locations.gt_target} "
                    f"({rebuilt.num_poses} gt poses from {locations.sidecar} and {locations.target}, no fetch)"
                )
            if not metadata_done:
                with writing.atomic_write(locations.metadata_target) as staged_metadata:
                    calibration: Path = self.calibration_file(identity)
                    write_sensor_metadata_layer(identity, staged_metadata, self.imu_noise(calibration, calibration.read_bytes()))
                print(f"rebuilt sensor_metadata {identity.sequence_key} → {locations.metadata_target} (from the calibration, no archive)")
            return locations.target
        if base_done:
            print(f"  {locations.target} exists but {locations.sidecar} does not, so gt cannot be rebuilt from it; reading the archive again")

        # A machine that cannot encode AV1, or cannot unpack a volume set, should
        # find out in a second rather than after an hour of extraction.
        require_av1_nvenc(resolve_ffmpeg())
        if len(locations.archives) > 1:
            resolve_seven_zip()
        missing: list[Path] = [archive for archive in locations.archives if not archive.is_file()]
        if missing:
            raise FileNotFoundError(f"{', '.join(map(str, missing))} not on disk: run {self.download_command(identity)} first")
        # One read of the calibration for the cameras and the IMU; an invalid block fails here, not after an hour of encode.
        calibration: Path = self.calibration_file(identity)
        calibration_bytes: bytes = calibration.read_bytes()
        cameras: tuple[CalibratedCamera, ...] = parse_calibration(calibration_bytes.decode(), origin=str(calibration), expected_cameras=self.device.num_cameras)
        noise: ImuCalibration = self.imu_noise(calibration, calibration_bytes)
        self.warn_on_follow_frame(cameras)

        locations.work_dir.mkdir(parents=True, exist_ok=True)
        try:
            # Every artifact is staged and the three publications happen as these
            # contexts unwind — base first, then gt, then the sidecar. The gt step
            # reads the *staged* base rrd and the *staged* sidecar, so it runs the
            # same code as a rebuild does against the published pair.
            with (
                writing.atomic_write(locations.metadata_target) as staged_metadata,
                writing.atomic_write(locations.sidecar) as staged_sidecar,
                writing.atomic_write(locations.gt_target) as staged_gt,
                writing.atomic_write(locations.target) as staged_base,
            ):
                with open_member_reader(locations.archives, locations.work_dir) as reader:
                    streams: SequenceStreams = read_sequence(
                        reader,
                        source.sequence,
                        cameras,
                        profile=self.device,
                        work_dir=locations.work_dir,
                        staged_sidecar=staged_sidecar,
                    )
                write_base_layer(
                    identity,
                    streams,
                    staged_base,
                    profile=self.device,
                    device=self.config.device,
                    collection=source.collection,
                    hf_revision=self.config.revision,
                    default_blueprint=self.default_blueprint(),
                )
                written: GtSummary = write_gt_layer(
                    identity, staged_gt, base_rrd=staged_base, sidecar=staged_sidecar, profile=self.device
                )
                write_sensor_metadata_layer(identity, staged_metadata, noise)
        except BaseException:
            remove_tree(locations.work_dir)
            print(f"  kept the archive volume(s) in {self.config.root} for a retry")
            raise
        self.warn_on_world_up(source, written.measured)
        remove_tree(locations.work_dir)
        print(
            f"done {identity.sequence_key} → {locations.target} + {locations.gt_target} + {locations.metadata_target} + {locations.sidecar} "
            f"({self.device.num_cameras} cameras, {streams.num_frames} frames, {written.num_poses} gt poses, "
            f"world up {written.measured.axis} at {written.measured.fraction:.2f} g)"
        )
        return locations.target

    def warn_on_follow_frame(self, cameras: Sequence[CalibratedCamera]) -> None:
        """Re-derive the declared follow frame from this calibration and say so on a disagreement.

        The claim is not re-applied: every rrd of a device must carry the same
        follow eye, so a calibration disagreeing is news rather than a reason to
        re-aim one rrd. Split from the world-up check because the two rest on
        different inputs — this one needs only the calibration, so it runs before
        the archive is read, while the measurement needs a written base layer.
        See ``MSD_DEVICES``.
        """
        # The declared axes are rounded to three decimals and so are a hair short of
        # unit length; dividing by the norms keeps that rounding out of the angles.
        derived: FollowFrame = follow_frame(cameras)
        declared_axes: Float64[ndarray, "2 3"] = np.array([self.device.follow.forward, self.device.follow.up], dtype=np.float64)
        derived_axes: Float64[ndarray, "2 3"] = np.array([derived.forward, derived.up], dtype=np.float64)
        cosines: Float64[ndarray, "2"] = np.einsum("ij,ij->i", declared_axes, derived_axes) / np.linalg.norm(declared_axes, axis=1)
        deviations_deg: Float64[ndarray, "2"] = np.degrees(np.arccos(np.clip(cosines, -1.0, 1.0)))
        if float(deviations_deg.max()) > FOLLOW_FRAME_TOLERANCE_DEG:
            print(
                f"  warning: {self.config.device} declares a follow frame its calibration disagrees with — "
                f"forward off by {deviations_deg[0]:.1f} deg, up off by {deviations_deg[1]:.1f} deg, over the "
                f"{FOLLOW_FRAME_TOLERANCE_DEG:g} deg tolerance; the blueprint still uses the declared frame"
            )

    def warn_on_world_up(self, source: MsdSource, measured: MeasuredUp) -> None:
        """Compare this sequence's own gravity measurement with the device's declared axis.

        Not re-applied either: every rrd of a device states the same root
        ``ViewCoordinates``, so one sequence measuring something else is news and
        not a silent per-sequence reorientation. See ``MSD_DEVICES``.
        """
        if measured.axis != self.device.world_up:
            print(
                f"  warning: {self.config.device} declares world_up {self.device.world_up} but {source.sequence} "
                f"measured {measured.axis} carrying {measured.fraction:.2f} of |g|; the rrd still states the declared axis"
            )

