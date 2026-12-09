"""Harmony4D: zip discovery and key selection, the Hub download, and (integration) a synthetic take converted into four layers."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest
from conftest import column_rows, content_rules, raw_asset, read_back, read_chunks, recording_properties, serve, static_values
from harmony4d_synthetic import FRAMES, write_sequence
from hub_fake import HubStore

from dataforge import paths, schema, transports
from dataforge.datasets import harmony4d
from dataforge.datasets.harmony4d import SOURCE_REPO, SOURCE_REVISION, Harmony4dConfig, Harmony4dDataset
from dataforge.smpl import BODY_MODELS_REPO, BODY_MODELS_REVISION, SMPL_FILE

SMPL_ROOT: Path = paths.raw_root() / "harmony4d" / "body_models"


def write_release(root: Path, tmp_path: Path) -> None:
    """``test/01_hugging.zip`` with two sequences (one with glasses, one exo-only) and ``train/02_grappling.zip`` with one."""
    for split, scene, sequences in (("test", "01_hugging", ("002_hugging", "003_hugging")), ("train", "02_grappling", ("001_grappling",))):
        (root / split).mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(root / split / f"{scene}.zip", "w") as archive:
            for name in sequences:
                directory = write_sequence(tmp_path / "staging" / scene / name, glasses=name != "003_hugging")
                for path in sorted(directory.rglob("*")):
                    if path.is_file():
                        archive.write(path, f"{scene}/{name}/{path.relative_to(directory)}")


def test_discover_finds_every_sequence_in_the_zips_and_selects_by_archive_or_sequence(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    write_release(root, tmp_path)
    found = Harmony4dConfig(root=root).setup().discover()
    assert [identity.recording_id for identity, _ in found] == [
        "harmony4d__test__01_hugging__002_hugging",
        "harmony4d__test__01_hugging__003_hugging",
        "harmony4d__train__02_grappling__001_grappling",
    ]
    assert found[0][1].prefix == "01_hugging/002_hugging"
    by_archive = Harmony4dConfig(root=root, sequences=("test/01_hugging",)).setup().discover()
    assert [identity.sequence_key for identity, _ in by_archive] == ["test/01_hugging/002_hugging", "test/01_hugging/003_hugging"]
    one = Harmony4dConfig(root=root, sequences=("train/02_grappling/001_grappling",)).setup().discover()
    assert [identity.sequence_key for identity, _ in one] == ["train/02_grappling/001_grappling"]
    with pytest.raises(ValueError, match="download the archive first"):
        Harmony4dConfig(root=root, sequences=("train/09_karate",)).setup().discover()


def test_the_selection_the_verbs_read_keeps_the_archive_prefix_rule(tmp_path: Path) -> None:
    # An archive key is no sequence key, recording id or part: the generic rule would refuse it, so the dataset keeps its own.
    root = tmp_path / "raw"
    write_release(root, tmp_path)
    dataset = Harmony4dConfig(root=root, sequences=("test/01_hugging",)).setup()
    assert [identity.sequence_key for identity, _ in dataset.select(dataset.discover())] == ["test/01_hugging/002_hugging", "test/01_hugging/003_hugging"]


def harmony_hub(monkeypatch: pytest.MonkeyPatch) -> HubStore:
    store = HubStore({SOURCE_REPO: SOURCE_REVISION, BODY_MODELS_REPO: BODY_MODELS_REVISION})
    for path in ("test/01_hugging.zip", "train/02_grappling.zip", "README.md"):
        store.add(SOURCE_REPO, path, f"bytes of {path}".encode(), lfs=path.endswith(".zip"))
    store.add(BODY_MODELS_REPO, SMPL_FILE, b"smpl", lfs=True)
    store.install(monkeypatch, harmony4d, transports)
    return store


def test_gopro_panes_are_cameras_every_take_ships() -> None:
    """206 of the 208 takes ship cam01-cam20 (only two 01_hugging takes add cam21/cam22): every pane must exist in all of them."""
    assert len(harmony4d.EXO_PANES) == 8
    assert harmony4d.EXO_PANES[0] == 1 and harmony4d.EXO_PANES[-1] == 20
    assert all(1 <= rig <= 20 for rig in harmony4d.EXO_PANES)


def test_the_card_shows_skeletons_and_the_layout_keeps_the_meshes() -> None:
    """Pablo, 2026-12-01: skeletons only in the card, meshes later (they made the preview layer 28.9 MB)."""
    meshes: set[str] = {f"- {schema.person_body_path(person, 'mesh')}/**" for person in range(2)}
    assert meshes <= set(content_rules(harmony4d.scene_view(card=True)))
    assert not meshes & set(content_rules(harmony4d.scene_view()))


def test_remote_sequences_are_the_release_zips(monkeypatch: pytest.MonkeyPatch) -> None:
    harmony_hub(monkeypatch)
    listed = Harmony4dConfig(root=Path("/nonexistent")).setup().remote_sequences()
    assert [(sequence.key, sequence.files) for sequence in listed] == [
        ("test/01_hugging", ("test/01_hugging.zip",)),
        ("train/02_grappling", ("train/02_grappling.zip",)),
    ]
    assert listed[0].size_bytes == len(b"bytes of test/01_hugging.zip")


def test_download_fetches_the_selected_zip_and_the_smpl_model_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hub = harmony_hub(monkeypatch)
    zips: dict[str, bytes] = {f"/{path}": data for (repo, path), data in hub.files.items() if repo == SOURCE_REPO and path.endswith(".zip")}
    with serve(zips) as cdn:
        # The zips come as ranges from the CDN the Hub redirects to; the listing and the SMPL model stay on the fake Hub.
        monkeypatch.setattr(transports, "hf_cdn_url", lambda _session, _repo, _revision, path: (f"{cdn.base_url}/{path}", len(zips[f"/{path}"])))
        dataset = Harmony4dConfig(root=tmp_path / "raw", sequences=("test/01_hugging",)).setup()
        dataset.download()
        assert (tmp_path / "raw/test/01_hugging.zip").read_bytes() == b"bytes of test/01_hugging.zip"
        assert not (tmp_path / "raw/train").exists()
        assert (tmp_path / "raw/body_models/smpl/SMPL_NEUTRAL.pkl").read_bytes() == b"smpl"
        gets = [request for request in cdn.served if request.method == "GET"]
        assert {request.path for request in gets} == {"/test/01_hugging.zip"}
        fetched = [call for call in hub.calls if call.kind == "fetch"]
        dataset.download()
        assert [request for request in cdn.served if request.method == "GET"] == gets  # complete files are not fetched again
        assert [call for call in hub.calls if call.kind == "fetch"] == fetched
    with pytest.raises(ValueError, match="no archive"):
        Harmony4dConfig(root=tmp_path / "raw", sequences=("test/99_nothing",)).setup().download()


def test_split_batches_keeps_small_aria_groups_together_and_splits_exo_contiguously(tmp_path: Path) -> None:
    from dataforge.datasets.harmony4d_layers import _split_batches
    from dataforge.video_encoding import ClipInput

    def make_clips(n: int) -> list[ClipInput]:
        return [ClipInput([], tmp_path / f"c{i:02d}.mp4", 1) for i in range(n)]

    # 1-4 clip Aria RGB/SLAM groups stay in one batched session instead of spawning 1-clip sessions.
    for count in (1, 2, 4):
        batches = _split_batches(make_clips(count))
        assert len(batches) == 1 and len(batches[0]) == count

    # 20-camera exo rig splits into two contiguous halves for sequential zip reads.
    exo_batches = _split_batches(make_clips(20))
    assert [[c.output.name for c in batch] for batch in exo_batches] == [
        [f"c{i:02d}.mp4" for i in range(10)],
        [f"c{i:02d}.mp4" for i in range(10, 20)],
    ]


def test_download_stream_yields_zips_in_requested_order_and_respects_admit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hub = harmony_hub(monkeypatch)
    zips: dict[str, bytes] = {f"/{path}": data for (repo, path), data in hub.files.items() if repo == SOURCE_REPO and path.endswith(".zip")}
    with serve(zips) as cdn:
        resolved: list[str] = []

        def fake_cdn_url(_session: object, _repo: str, _revision: str, path: str) -> tuple[str, int]:
            resolved.append(path)
            return f"{cdn.base_url}/{path}", len(zips[f"/{path}"])

        monkeypatch.setattr(transports, "hf_cdn_url", fake_cdn_url)
        first_landed: bool = False
        admitted: list[str] = []

        def admit(key: str) -> bool:
            if key == "train/02_grappling" and not first_landed:
                return False
            admitted.append(key)
            return True

        # Request smallest first (28 B before 31 B): largest_first=True would invert admission order.
        dataset = Harmony4dConfig(root=tmp_path / "raw", sequences=("test/01_hugging", "train/02_grappling")).setup()
        landed: list[str] = []
        for key, _ in dataset.download_stream(admit=admit):
            landed.append(key)
            if key == "test/01_hugging":
                # Second archive must not have had its CDN URL signed while held back by admit.
                assert resolved == ["test/01_hugging.zip"]
                first_landed = True
        assert landed == ["test/01_hugging", "train/02_grappling"]
        assert admitted == ["test/01_hugging", "train/02_grappling"]
        assert resolved == ["test/01_hugging.zip", "train/02_grappling.zip"]
        assert (tmp_path / "raw/test/01_hugging.zip").read_bytes() == b"bytes of test/01_hugging.zip"
        assert (tmp_path / "raw/train/02_grappling.zip").read_bytes() == b"bytes of train/02_grappling.zip"


def test_hf_iter_verified_many_signs_lazily_and_resigns_on_403(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import hashlib
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    payload = b"0123456789abcdef" * 4
    digest = hashlib.sha256(payload).hexdigest()
    files = [
        transports.HfFileInfo(path="done.zip", size_bytes=len(payload), lfs_sha256=digest, blob_id="0" * 40),
        transports.HfFileInfo(path="expiring.zip", size_bytes=len(payload), lfs_sha256=digest, blob_id="0" * 40),
    ]
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "done.zip").write_bytes(payload)  # already complete on disk: must never call hf_cdn_url

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if "token=expired" in self.path:
                self.send_response(403)
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes 0-{len(payload) - 1}/{len(payload)}")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        calls: list[str] = []

        def fake_cdn_url(_session: object, _repo: str, _revision: str, path: str) -> tuple[str, int]:
            calls.append(path)
            token = "expired" if len(calls) == 1 else "fresh"
            return f"http://127.0.0.1:{port}/{path}?token={token}", len(payload)

        monkeypatch.setattr(transports, "hf_cdn_url", fake_cdn_url)
        report = transports.FetchReport()
        results = list(
            transports.hf_iter_verified_many(
                SOURCE_REPO, files, local_dir=raw, revision=SOURCE_REVISION, report=report, streams=2, largest_first=False
            )
        )
        assert [r.job.dest.name for r in results] == ["done.zip", "expiring.zip"]
        assert [r.fetched for r in results] == [False, True]
        assert calls == ["expiring.zip", "expiring.zip"]  # never called for done.zip; re-signed once on 403
        assert (raw / "expiring.zip").read_bytes() == payload
    finally:
        server.shutdown()
        server.server_close()


def test_hf_iter_verified_many_preserves_order_when_first_head_is_slow(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A slow lazy HEAD on file 0 must not let sibling workers pop file 1 and enqueue its ranges ahead of file 0."""
    import hashlib
    import time

    payload = b"0123456789abcdef" * 4
    digest = hashlib.sha256(payload).hexdigest()
    files = [
        transports.HfFileInfo(path="slow_first.zip", size_bytes=len(payload), lfs_sha256=digest, blob_id="0" * 40),
        transports.HfFileInfo(path="fast_second.zip", size_bytes=len(payload), lfs_sha256=digest, blob_id="0" * 40),
    ]
    raw = tmp_path / "raw"
    raw.mkdir()
    with serve({"/slow_first.zip": payload, "/fast_second.zip": payload}) as cdn:
        resolved: list[str] = []

        def fake_cdn_url(_session: object, _repo: str, _revision: str, path: str) -> tuple[str, int]:
            if path == "slow_first.zip":
                time.sleep(0.08)
            resolved.append(path)
            return f"{cdn.base_url}/{path}", len(payload)

        monkeypatch.setattr(transports, "hf_cdn_url", fake_cdn_url)
        report = transports.FetchReport()
        results = list(
            transports.hf_iter_verified_many(
                SOURCE_REPO, files, local_dir=raw, revision=SOURCE_REVISION, report=report, streams=4, largest_first=False
            )
        )
        assert len(results) == 2
        assert resolved == ["slow_first.zip", "fast_second.zip"]


@pytest.mark.integration
def test_convert_writes_four_layers_on_the_release_clock(tmp_path: Path, nvenc_ffmpeg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw_asset("official neutral SMPL (dataforge-download harmony4d)", SMPL_ROOT / "smpl/SMPL_NEUTRAL.pkl")
    root = tmp_path / "raw"
    write_release(root, tmp_path)
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    dataset = Harmony4dConfig(root=root, sequences=("test/01_hugging",), smpl_model_root=SMPL_ROOT).setup()
    assert isinstance(dataset, Harmony4dDataset)
    expected_times = [(frame - FRAMES[0]) * 50_000_000 for frame in FRAMES]
    for identity, source in dataset.discover():
        dataset.convert(identity, source, force=False)
        targets = dataset.targets(identity)
        assert all(target.is_file() for target in targets.values())
        glasses = identity.parts[-1] == "002_hugging"

        base = read_back(targets["base"])
        for rig in (1, 2):
            samples = column_rows(base, f"{schema.video_path(rig, 0)}:VideoStream:sample")
            assert samples[schema.TIMELINE].cast("int64").to_pylist() == expected_times
            by_frame = base.reader(index=schema.FRAME_INDEX).to_arrow_table().select([schema.FRAME_INDEX, f"{schema.video_path(rig, 0)}:VideoStream:sample"])
            assert sorted(by_frame.drop_null()[schema.FRAME_INDEX].to_pylist()) == list(FRAMES)  # the release's own frame numbers
            values = static_values(base, schema.cam_path(rig, 0))
            assert (values["source_width"], values["stored_width"], values["stored_height"]) == (3840, 1920, 1080)
            assert values["camera_model"] == "OPENCV_FISHEYE"
        aria_streams = [f"{schema.video_path(91, cam)}:VideoStream:sample" for cam in range(3)]
        for column in aria_streams:
            if glasses:
                assert len(column_rows(base, column)) == len(FRAMES)
        if glasses:
            assert static_values(base, schema.cam_path(91, 0))["image_rotation_cw_deg"] == 90
            poses = column_rows(base, f"{schema.rig_path(91)}:Transform3D:translation")
            assert len(poses) == len(FRAMES)
        capture = recording_properties(base, "capture")
        assert capture["num_frames"] == len(FRAMES) and capture["num_cameras"] == (5 if glasses else 2)

        pose = read_back(targets["body_pose"])
        for person in (0, 1):
            keypoints = column_rows(pose, f"{schema.person_coco133_xyz_path(person)}:Points3D:positions")
            assert keypoints[schema.TIMELINE].cast("int64").to_pylist() == expected_times
            assert static_values(pose, schema.person_path(person))["name"] == f"aria0{person + 1}"
        betas = column_rows(pose, f"{schema.person_body_path(0, 'smpl')}:betas")
        np.testing.assert_allclose(np.array(betas.column(betas.column_names[-1]).to_pylist())[:, 0], 0.1, rtol=1e-6)

        mesh = read_back(targets["body_mesh"])
        rows = column_rows(mesh, f"{schema.person_body_path(0, 'mesh')}:Mesh3D:vertex_positions")
        assert rows[schema.TIMELINE].cast("int64").to_pylist() == expected_times[::2]  # 10 Hz of the 20 fps release

        projected = {str(chunk.entity_path) for chunk in read_chunks(targets["projections"]) if not chunk.is_static}
        cameras = [(1, 0), (2, 0)] + ([(91, cam) for cam in range(3)] if glasses else [])
        expected = {schema.person_projection_path(rig, cam, person) for rig, cam in cameras for person in (0, 1)}
        expected |= {schema.boxes_path(1, 0, f"person_{person:02d}") for person in (0, 1)}
        assert projected == expected
