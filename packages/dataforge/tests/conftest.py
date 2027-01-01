"""What the dataforge test modules share: the GPU-encoder gate, the SOMA-X asset gate, the raw-asset skip (and the Insta360 clip), the raw-root guard check, the projectaria reader oracle, rrd read-back, synthetic frames and archives, a loopback archive, and the published calibration reader.

Each piece is here because two or more modules need exactly it: the read-back
helpers go through the *public* reader (``RrdReader`` → ``ChunkStore`` → a
datafusion view over one index), so a test asserts what a consumer sees rather
than what the writer intended; the frame builders only have to make consecutive
frames differ, and the sizes stay with the modules, which each have their own
reason for theirs; ``test_transports.py`` and ``test_lamaria.py`` fetch from the
same loopback server. The published LaMAria calibration reader lives in ``aria_published.py``.

Package imports stay inside the helpers and fixtures (types under ``TYPE_CHECKING``): pytest-beartype
instruments dataforge only if this file has not imported it.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import subprocess
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from zipfile import ZipFile

import cv2
import numpy as np
import pyarrow as pa
import pytest
import rerun as rr
import rerun.blueprint as rrb
import rerun.chunk as rrc
from jaxtyping import Float64, UInt8
from numpy import ndarray
from scipy.spatial.transform import Rotation
from serde import from_dict

if TYPE_CHECKING:
    from dataforge.basalt import CalibratedCamera
    from dataforge.datasets.show3d_hands import HandFrame
    from dataforge.datasets.show3d_layers import Scene
    from dataforge.datasets.show3d_source import FrameClock, IndexRow
    from dataforge.identity import SequenceIdentity
    from dataforge.umetrack_hands import HandProfileDoc
    from dataforge.vrs import ImuRecords, VrsFile

NOISE_CEILING: int = 96
"""Upper bound of the per-pixel noise, low enough that gradient + noise cannot wrap."""

FIXTURES: Path = Path(__file__).parent / "fixtures"
"""Checked-in binaries and real upstream files; ``fixtures/README.md`` says where each came from."""


def vrs_tags(values: dict[str, str]) -> bytes:
    """A VRS tag map: count, then length-prefixed key/value strings."""
    return struct.pack("<I", len(values)) + b"".join(struct.pack("<I", len(text.encode())) + text.encode() for pair in values.items() for text in pair)


def vrs_record(payload: bytes, *, type_id: int, record_type: int = 3, compression: int = 0, timestamp: float = 0.0, format_version: int = 2) -> bytes:
    """One VRS record of instance 1; ``compression`` 1 or 2 really lz4- or zstd-compresses the payload."""
    size: int = len(payload)
    if compression in (1, 2):  # VRS writes lz4 or zstd frames of the whole payload.
        payload = pa.Codec({1: "lz4", 2: "zstd"}[compression]).compress(payload, asbytes=True)
    return struct.pack("<IIiIdHBBI", 32 + len(payload), 0, type_id, format_version, timestamp, 1, record_type, compression, size if compression else 0) + payload


def vrs_file(
    streams: dict[int, dict[str, str]], records: list[bytes], *, user_tags: dict[str, str] | None = None, file_tags: dict[str, str] | None = None
) -> bytes:
    """A ``cordVRS2`` file: header, one description record for ``streams`` (type id → record-format tags) and ``file_tags``, then ``records``."""
    description: bytes = struct.pack("<I", len(streams)) + b"".join(
        struct.pack("<iH", type_id, 1) + vrs_tags(user_tags or {}) + vrs_tags(tags) for type_id, tags in streams.items()
    )
    description_record: bytes = vrs_record(description + vrs_tags(file_tags or {}), type_id=2)
    header = bytearray(80)
    header[:8] = b"VisionRe"
    header[72:80] = b"cordVRS2"
    struct.pack_into("<II", header, 16, 80, 32)
    struct.pack_into("<qq", header, 32, 80, 80 + len(description_record))
    return bytes(header) + description_record + b"".join(records)


def calibration_fixture(device: str) -> Path:
    """One MSD device's **real** ``calibration.json``, copied verbatim from upstream.

    Shared because two modules need the same three files for opposite reasons:
    ``test_basalt`` asserts what the format holds, and ``test_msd`` builds its
    synthetic sequence's calibration out of the real one rather than out of the
    device constant it is checking.

    Args:
        device: ``"index"``, ``"g2"`` or ``"odyssey"``.

    Returns:
        The fixture path, or a skip naming the missing calibration.
    """
    path: Path = FIXTURES / "msd" / f"{device}-calibration.json"
    if not path.is_file():
        pytest.skip(f"MSD calibration fixture is absent: {path}; see tests/fixtures/README.md")
    return path


@pytest.fixture(scope="session")
def nvenc_ffmpeg() -> Path:
    """The resolved ffmpeg, or a skip when this machine cannot encode AV1 on the GPU.

    A listed encoder is not enough: one real frame is encoded, so a missing
    driver or AV1-capable device skips here instead of failing mid-test.
    """
    from dataforge.video_encoding import require_av1_nvenc, resolve_ffmpeg

    try:
        ffmpeg: Path = resolve_ffmpeg()
        require_av1_nvenc(ffmpeg)
    except (FileNotFoundError, RuntimeError) as error:
        pytest.skip(f"no av1_nvenc: {error}")
    probe: subprocess.CompletedProcess[str] = subprocess.run(
        [str(ffmpeg), "-v", "error", "-f", "lavfi", "-i", "color=size=256x256:rate=1", "-frames:v", "1", "-c:v", "av1_nvenc", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if probe.returncode:
        pytest.skip(f"AV1 NVENC unavailable: {probe.stderr.strip()}")
    return ffmpeg


@pytest.fixture(scope="session")
def soma_x_assets() -> None:
    """Skip without simplecv's MANO pickles or the pinned SOMA-X snapshot in the Hugging Face cache: never download in a test
    (the dataforge-soma-x task fetches them on its first fit)."""
    import simplecv
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from somafit.tables import TABLES_FILENAME, TABLES_REPO_ID, TABLES_REVISION

    from dataforge import soma_x
    from dataforge.soma_x_fit import SOMA_X_FILES

    data: Path = Path(simplecv.__file__).resolve().parent / "data"
    missing: list[str] = [f"simplecv data/MANO_{side}.pkl" for side in ("LEFT", "RIGHT") if not (data / f"MANO_{side}.pkl").is_file()]
    try:
        hf_hub_download(TABLES_REPO_ID, filename=TABLES_FILENAME, revision=TABLES_REVISION, local_files_only=True)
    except LocalEntryNotFoundError:
        missing.append(f"{TABLES_REPO_ID}@{TABLES_REVISION[:12]} in the Hugging Face cache")
    try:
        snapshot_download(soma_x.SOMA_X_REPO_ID, revision=soma_x.SOMA_X_REVISION, allow_patterns=list(SOMA_X_FILES), local_files_only=True)
    except LocalEntryNotFoundError:
        missing.append(f"{soma_x.SOMA_X_REPO_ID}@{soma_x.SOMA_X_REVISION[:12]} in the Hugging Face cache")
    if missing:
        pytest.skip(f"needs local assets: {', '.join(missing)}")


@pytest.fixture(scope="session")
def gpu_and_assets(soma_x_assets: None) -> None:
    """``soma_x_assets``, and a CUDA GPU (somafit's kernels and py-soma-x's reference fit run on it)."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")


def gray_frame(index: int, *, width: int, height: int, noisy: bool = False) -> UInt8[ndarray, "height width"]:
    """A horizontal gradient with a square that moves with ``index``, so no two frames match.

    Args:
        index: Frame number; it drives the square's position and its tint.
        width: Frame width in pixels.
        height: Frame height in pixels.
        noisy: Add sensor-like noise. A flat gradient compresses to a couple of
            kilobytes, and msd's split-archive fixture needs PNG frames that
            really do span volumes.

    Returns:
        One grayscale frame.
    """
    ceiling: int = 255 - NOISE_CEILING if noisy else 255
    frame: UInt8[ndarray, "height width"] = np.tile(np.linspace(0, ceiling, width, dtype=np.uint8), (height, 1))
    if noisy:
        frame = frame + np.random.default_rng(index).integers(0, NOISE_CEILING, (height, width), dtype=np.uint8)
    left: int = (index * 4) % (width - 16)
    frame[8:24, left : left + 16] = np.uint8(255 - (index * 7) % 256)
    return frame


def png_frame(index: int, *, width: int, height: int, noisy: bool = False) -> bytes:
    """One ``gray_frame`` as encoded PNG bytes — the ``image2pipe`` input form."""
    success, buffer = cv2.imencode(".png", gray_frame(index, width=width, height=height, noisy=noisy))
    assert success
    return buffer.tobytes()


def read_back(rrd: Path) -> rrc.ChunkStore:
    """Load a saved rrd the way a consumer does: reader → store → queryable views.

    The stream is materialized because ``from_chunks`` declares ``Sequence[Chunk]``;
    these recordings are a few dozen rows, so the list costs nothing.
    """
    return rrc.ChunkStore.from_chunks(read_chunks(rrd))


def recording_properties(store: rrc.ChunkStore, group: str) -> dict[str, object]:
    """One property group's values (``property:<group>:*``): a one-value cell unwrapped, a list-valued one kept whole.

    Properties live on the static ``/__properties`` entity, off every index, so
    they need their own content-filtered read.
    """
    table: pa.Table = store.reader(index=None, contents="/__properties/**").to_arrow_table()
    row: dict[str, list[object] | None] = table.to_pylist()[0]
    prefix: str = f"property:{group}:"
    return {name.removeprefix(prefix): values[0] if len(values) == 1 else values for name, values in row.items() if name.startswith(prefix) and values}


def static_values(store: rrc.ChunkStore, path: str) -> dict[str, object]:
    """The static component values logged at one entity, keyed by field name (``name``, ``source_width`` ...)."""
    row: dict[str, list[object] | None] = store.reader(index=None, contents=path).to_arrow_table().to_pylist()[0]
    return {column.split(":")[-1]: values[0] for column, values in row.items() if values}


def eye_vector(batch: rr.components.Position3DBatch | rr.components.Vector3DBatch | None) -> list[float]:
    """Read one three-component field back out of an ``EyeControls3D`` archetype.

    Every field of the archetype is optional, so an unset one is a wiring failure
    rather than a value worth asserting on.
    """
    assert batch is not None, "the follow eye sets every field it is read for"
    return [float(value) for value in batch.as_arrow_array().flatten().to_pylist()]


def zip_bytes(members: Mapping[str, bytes]) -> bytes:
    """A zip archive holding ``members`` (name → bytes), the shape the HOCap and HOT3D sources ship."""
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def assert_raw_root_guarded(command: str, source: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``convert`` refuses an output root beneath the raw root before it reads ``source``.

    Every dataset that guards its raw tree (``paths.require_outside``) calls this
    from its own test module with a source of the type its ``convert`` accepts;
    the guard runs first, so the source only has to have that type.
    """
    from dataforge.datasets.registry import dataset_defaults
    from dataforge.identity import SequenceIdentity

    raw: Path = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(raw / "converted"))
    dataset = replace(dataset_defaults[command], root=raw).setup()  # pyrefly: ignore[unexpected-keyword]
    with pytest.raises(ValueError, match="refusing to write beneath protected input"):
        dataset.convert(SequenceIdentity(dataset.config.name, ("subject", "sequence")), source, force=True)
    assert not list(raw.rglob("*.rrd"))


def assert_readers_match_projectaria(vrs: VrsFile, fixture: str) -> None:
    """``dataforge.vrs``'s readers on ``vrs`` against what projectaria-tools read from the same recording.

    ``fixtures/aria/<fixture>-readers.json`` holds, per stream, the SDK's frame clocks,
    IMU records (clock, valid flags, accel, gyro) and, where dumped, decoded-frame
    hashes, as sha256 digests; see ``fixtures/README.md``. Every JPEG and HEVC clock
    is checked twice, by the DataLayout-only walk and by the full image walk.
    """
    from dataforge import aria
    from dataforge.vrs import VrsImageReader
    from dataforge.vrs_hevc import VrsHevcReader

    def digest(values: ndarray) -> str:
        return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()

    def clock(times_ns: ndarray) -> dict[str, object]:
        return {"count": int(times_ns.size), "first_ns": int(times_ns[0]), "last_ns": int(times_ns[-1]), "sha256": digest(times_ns.astype(np.int64))}

    expected = json.loads((FIXTURES / "aria" / f"{fixture}-readers.json").read_text())
    readers: dict[str, type[VrsImageReader] | type[VrsHevcReader]] = {"jpeg_streams": VrsImageReader, "hevc_streams": VrsHevcReader}
    for kind, reader_type in readers.items():
        for stream_id, sdk_clock in expected.get(kind, {}).items():
            reader = reader_type(vrs, stream_id)
            assert clock(reader.capture_timestamps()) == sdk_clock, f"{stream_id} DataLayout walk"
            assert clock(np.array([record.capture_timestamp_ns for record in reader.images()], dtype=np.int64)) == sdk_clock, f"{stream_id} image walk"
    for stream_id, sdk_imu in expected["imu_streams"].items():
        records: ImuRecords = vrs.imu(stream_id)
        assert records.capture_timestamp_ns.size == sdk_imu["count"], stream_id
        assert {
            "capture_timestamp_ns": digest(records.capture_timestamp_ns),
            "accel_valid": digest(records.accel_valid.astype(np.uint8)),
            "gyro_valid": digest(records.gyro_valid.astype(np.uint8)),
            "accel_msec2": digest(records.accel_msec2),
            "gyro_radsec": digest(records.gyro_radsec),
        } == sdk_imu["sha256"], stream_id
    for stream_id, sdk_frames in expected.get("decoded_frames", {}).items():
        hashes = np.array(
            [
                int.from_bytes(hashlib.blake2b(image.tobytes() + str(image.shape).encode(), digest_size=8).digest(), "little", signed=True)
                for _, image in aria.iter_frames(vrs, stream_id)
            ],
            dtype=np.int64,
        )
        assert {"count": int(hashes.size), "sha256": digest(hashes)} == sdk_frames, f"{stream_id} decoded frames"


def rig_T_cam(camera: CalibratedCamera) -> Float64[ndarray, "4 4"]:
    """A camera's rig pose as a 4x4, built from the stored xyzw quaternion and translation."""
    pose = camera.rig_pose
    matrix: Float64[ndarray, "4 4"] = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat([pose.qx, pose.qy, pose.qz, pose.qw]).as_matrix()
    matrix[:3, 3] = [pose.px, pose.py, pose.pz]
    return matrix


def raw_asset(what: str, path: Path) -> Path:
    """Return ``path`` when it is a readable file; otherwise skip, naming ``what`` and the exact file.

    Opening the file, rather than checking that it exists, also catches a NAS file
    this user may not read.
    """
    try:
        with path.open("rb") as stream:
            stream.read(1)
    except OSError as error:
        pytest.skip(f"{what} absent or unreadable: {path} ({type(error).__name__})")
    return path


FORM_HOI_PROBE: Path = Path(
    os.environ.get("FORM_HOI_PROBE_EPISODE", "/mnt/nas/ssd-8tb/scratch/form-hoi-probe/episode/2026-04-07_13-27-49_big_fish_hook_rotate_01")
)
"""An extracted FORM-HOI episode (the smallest smoke sequence) for the form-hoi integration tests."""


INSV_CLIP: str = "VID_20261116_125200_00_003.insv"
"""The Insta360 X4 Air clip the Insta360 tests open (2.3 GB, 2026-11-16, 7724 framesets)."""


def insv_asset(what: str, name: str, *env_vars: str) -> Path:
    """``<raw root>/insta360/<name>``, or the file the first set of ``env_vars`` names; a skip without it."""
    from dataforge import paths

    override: str | None = next((os.environ[v] for v in env_vars if os.environ.get(v)), None)
    path: Path = Path(override) if override else paths.raw_root() / "insta360" / name
    return raw_asset(f"{what} {name} (set {env_vars[0]})", path)


@pytest.fixture(scope="session")
def insv_clip() -> Path:
    """The X4 Air clip at ``<raw root>/insta360/``, or where ``DATAFORGE_INSTA360_CLIP`` (else ``SLAM_RS_INSV``) names it; a skip without it."""
    return insv_asset("the Insta360 clip", INSV_CLIP, "DATAFORGE_INSTA360_CLIP", "SLAM_RS_INSV")


INSV_X5_CLIP: str = "VID_20261113_145021_00_003.insv"
"""The Insta360 X5 clip the reader's golden test opens (2.0 GB, 2026-11-13, office)."""


@pytest.fixture(scope="session")
def insv_x5_clip() -> Path:
    """The X5 clip at ``<raw root>/insta360/``, or where ``DATAFORGE_INSTA360_X5_CLIP`` names it; a skip without it."""
    return insv_asset("the Insta360 X5 clip", INSV_X5_CLIP, "DATAFORGE_INSTA360_X5_CLIP")


INSV_X3_CLIP: str = "samples/x3/VID_20231218_150323_00_022.insv"
"""An Insta360 X3 two-file clip (H.264, no device profile; Zenodo record 21611765, CC-BY-4.0), with its ``_10_`` partner."""


@pytest.fixture(scope="session")
def insv_x3_clip() -> Path:
    """The X3 clip's ``_00_`` file under ``<raw root>/insta360/``, or where ``DATAFORGE_INSTA360_X3_CLIP`` names it; a skip without it."""
    return insv_asset("the Insta360 X3 clip", INSV_X3_CLIP, "DATAFORGE_INSTA360_X3_CLIP")


def column_rows(store: rrc.ChunkStore, column: str) -> pa.Table:
    """Non-null rows of one component column, index-sorted."""
    from dataforge import schema

    table: pa.Table = store.reader(index=schema.TIMELINE).to_arrow_table().sort_by(schema.TIMELINE)
    return table.select([schema.TIMELINE, column]).drop_null()

# ── the loopback archive ──────────────────────────────────────────────────


class ServedRequest(NamedTuple):
    """One request the loopback server answered."""

    method: str
    """``"HEAD"`` or ``"GET"``."""
    path: str
    """URL path, exactly as the client asked for it."""
    range_header: str | None
    """Verbatim ``Range`` request header, or ``None`` when the client asked for the whole file."""


class LoopbackArchive(NamedTuple):
    """A running loopback HTTP server, and what it has answered so far."""

    base_url: str
    """``http://127.0.0.1:<port>``; the keys of ``bodies`` hang off it."""
    served: list[ServedRequest]
    """Every request in order, so a test can assert *how* a file was fetched."""


@contextmanager
def serve(
    bodies: dict[str, bytes], *, body_limit: int | None = None, honor_ranges: bool = True, stall_once: str | None = None
) -> Iterator[LoopbackArchive]:
    """Serve ``bodies`` on a loopback port for the duration of the block.

    Args:
        bodies: URL path → whole file, exactly as the server should hand it over;
            any other path answers 404.
        body_limit: Truncate every GET body to this many bytes while still
            advertising the full length in HEAD — a server that hangs up early.
        honor_ranges: When False, answer every GET with the whole file and a 200,
            the way a range-blind server (or a CDN in front of one) does.
        stall_once: Truncate the **first** GET of a path with this suffix to half
            its length, the way the real archive hangs up mid-transfer. The next
            GET (a ``Range`` resume) is answered in full.

    Yields:
        The server's base URL and its request log.
    """
    served: list[ServedRequest] = []
    stalled: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _body(self) -> bytes | None:
            served.append(ServedRequest(method=self.command, path=self.path, range_header=self.headers.get("Range")))
            return bodies.get(self.path)

        def _not_found(self) -> None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_HEAD(self) -> None:
            whole: bytes | None = self._body()
            if whole is None:
                self._not_found()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(whole)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self) -> None:
            whole: bytes | None = self._body()
            if whole is None:
                self._not_found()
                return
            requested: str | None = self.headers.get("Range")
            start: int = 0 if requested is None or not honor_ranges else int(requested.removeprefix("bytes=").split("-")[0])
            body: bytes = whole[start:]
            if stall_once is not None and self.path.endswith(stall_once) and not stalled:
                stalled.append(self.path)
                body = body[: len(body) // 2]
            if body_limit is not None:
                body = body[:body_limit]
            self.send_response(206 if start else 200)
            if start:
                self.send_header("Content-Range", f"bytes {start}-{len(whole) - 1}/{len(whole)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *_args: object) -> None:
            """Keep pytest's captured output about dataforge, not about HTTP."""

    server: ThreadingHTTPServer = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread: threading.Thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield LoopbackArchive(base_url=f"http://127.0.0.1:{server.server_port}", served=served)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


# ── the official aria_calibrations JSON ───────────────────────────────────
#
# Only the tests read this file: ``convert`` takes every calibration out of the
# VRS device calibration, and the published JSON exists to cross-check that
# chain (``test_aria_vrs``) and to give the synthetic fixtures real extrinsics
# (``test_lamaria``). It therefore lives here rather than in the package.


SHOW3D_RAW: Path = Path(__file__).parents[1] / "data/raw/show3d"
"""Local full-length SHOW3D assets shared by annotation tests."""


def read_chunks(rrd: Path) -> list[rrc.Chunk]:
    """Read every published chunk through the public RRD reader."""
    return list(rrc.RrdReader(rrd).stream())


def index_row(**overrides: str | int | bool) -> IndexRow:
    """Build a complete synthetic index row, overriding only the fields under test."""
    from dataforge.datasets.show3d_source import CAMERAS, IndexRow

    fields: dict[str, str | int | bool] = dict(
        subject_id="S", scene_id="keyboard_pick_up_abcd", num_frames=4, split="train",
        has_object_pose=True, has_hand_pose=True, has_caption=True,
        **{f"has_{camera.source_name}": True for camera in CAMERAS},
    )
    fields.update(overrides)
    return from_dict(IndexRow, fields)


class Show3dSceneInputs(NamedTuple):
    """Shared real scene, measured hands, and one decoded subject profile."""

    identity: SequenceIdentity
    scene: Scene
    hands: list[HandFrame]
    profile: HandProfileDoc


@pytest.fixture(scope="module", params=["SPI102/keyboard_toss-away_83ef", "LYA722/birdhousetoy_shaking_8eca"])
def show3d_scene_inputs(request: pytest.FixtureRequest) -> Show3dSceneInputs:
    """Skip absent local assets before reading the two reference scenes."""
    from dataforge.datasets.show3d_hands import read_hand_frames
    from dataforge.datasets.show3d_layers import read_scene
    from dataforge.datasets.show3d_source import hand_pose_file, hand_profile_file, read_frame_clock
    from dataforge.identity import SequenceIdentity
    from dataforge.umetrack_hands import read_hand_profile

    key: str = request.param
    identity: SequenceIdentity = SequenceIdentity("show3d", tuple(key.split("/")))
    scene_dir: Path = SHOW3D_RAW / "scenes" / key
    required: list[Path] = [
        SHOW3D_RAW / hand_pose_file(key),
        SHOW3D_RAW / hand_profile_file(identity.parts[0]),
        *(scene_dir / f"metadata/{name}.json" for name in ("recording_info", "frame_info")),
    ]
    for path in required:
        raw_asset("SHOW3D scene asset", path)
    clock: FrameClock = read_frame_clock(scene_dir, key)
    for camera in clock.info.resolution:
        for relative in (f"camera_calibration/{camera}.json", f"blur_info/{camera}.mp4.json"):
            raw_asset("SHOW3D scene asset", scene_dir / relative)
    scene: Scene = read_scene(scene_dir, scene_key=key)
    return Show3dSceneInputs(
        identity, scene,
        read_hand_frames(SHOW3D_RAW / hand_pose_file(key), scene),
        read_hand_profile(SHOW3D_RAW / hand_profile_file(identity.parts[0])),
    )


def content_rules(view: rrb.View) -> list[str]:
    """A view's contents as its list of query rules (a layout that passes one string gets a one-rule list)."""
    contents = view.contents
    if isinstance(contents, str):
        return [contents]
    assert isinstance(contents, list) and all(isinstance(rule, str) for rule in contents), f"{view.name}: contents {contents!r}"
    return [str(rule) for rule in contents]


class MemoryNpz(dict[str, object]):
    """In-memory stand-in for ``numpy.lib.npyio.NpzFile`` so unit tests never write ``.npz`` files."""

    @property
    def files(self) -> list[str]:
        return list(self)

    def __enter__(self) -> MemoryNpz:
        return self

    def __exit__(self, *args: object) -> None:
        return None


_SYNTHETIC_NUMPY: dict[Path, object] = {}


def register_synthetic_numpy(path: Path, value: object) -> Path:
    """Create a placeholder file at ``path`` and serve ``value`` from ``np.load`` without writing ``.npy``/``.npz``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    _SYNTHETIC_NUMPY[path.resolve()] = value
    return path


@pytest.fixture(autouse=True)
def fresh_hub_listings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Each test lists its own (fake) Hub: ``transports`` keeps a commit's listing for the process."""
    from dataforge import transports

    real_load = np.load

    def _load(file: object, *args: object, **kwargs: object) -> object:
        if isinstance(file, (str, os.PathLike)):
            key: Path = Path(file).resolve()
            if key in _SYNTHETIC_NUMPY:
                return _SYNTHETIC_NUMPY[key]
        return real_load(file, *args, **kwargs)  # pyrefly: ignore[bad-argument-type]

    monkeypatch.setattr(np, "load", _load)
    _SYNTHETIC_NUMPY.clear()
    transports._commit_listing.cache_clear()
    yield
    _SYNTHETIC_NUMPY.clear()
    transports._commit_listing.cache_clear()
