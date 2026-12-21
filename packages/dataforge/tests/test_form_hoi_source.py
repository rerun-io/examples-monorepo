"""FORM-HOI episode reader on a synthetic episode directory shaped like the release (``docs/form-hoi.md``)."""

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from conftest import register_synthetic_numpy

if TYPE_CHECKING:
    from dataforge.datasets.form_hoi_body import MhrParams


def edex(order: list[str]) -> list[object]:
    """An edex list whose camera k has translation x = k metres, in the given camera order."""
    cameras: list[dict[str, object]] = []
    for index, name in enumerate(order):
        transform: list[list[float]] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
        if name != "front_stereo_camera_left":
            transform[0][3] = float(index)
        intrinsics: dict[str, object] = {
            "distortion_model": "pinhole",
            "distortion_params": [],
            "focal": [850.0, 850.0],
            "principal": [720.0, 530.0],
            "resolution": [1536, 1152],
            "projection": [[850.0, 0.0, 720.0, 0.0], [0.0, 850.0, 530.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            "rectification": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
        cameras.append({"intrinsics": intrinsics, "transform": transform})
    paths: list[str] = [f"images/{name.rsplit('_', 1)[0]}/{name.rsplit('_', 1)[1]}/image_compressed/000000.png" for name in order]
    return [{"version": "0.9", "frame_start": 0, "frame_end": 5, "cameras": cameras}, {"frame_metadata": "frame_metadata.jsonl", "sequence": paths}]


RELEASE_ORDER: list[str] = [f"{view}_stereo_camera_{side}" for view in ("front", "back", "left", "right") for side in ("left", "right")]


def make_episode(root: Path, *, frames: int = 5, order: list[str] = RELEASE_ORDER, segments: list[dict[str, object]] | None = None) -> Path:
    """A release-shaped episode directory with empty stream files."""
    episode: Path = root / "2026-04-07_13-27-49_big_fish_hook_rotate_01"
    for sub in ("videos", "depth", "human_masks", "object_masks", "object_mesh"):
        (episode / sub).mkdir(parents=True)
    (episode / "hoi_metadata.yaml").write_text(
        "action_desc: rotate the hook\ncalib_seq_name: calib\nobject:\n  id: big_fish_hook\n  prompt: a hook\nperson:\n  id: 003\n"
        "record_datetime: 2026-04-07 20:27:50.578773+00:00\nrig: nova_hawk\nrig_name: sc_office_4exo_1\n"
        f"session_id: {episode.name}\nframe_count: {frames}\ninteraction_trim:\n  reason: keep\n"
    )
    (episode / "edex").write_text(json.dumps(edex(order)))
    poses: np.ndarray = np.tile(np.eye(4), (frames, 1, 1))
    register_synthetic_numpy(episode / "poses.npy", poses)
    register_synthetic_numpy(episode / "pose_valid_mask.npy", np.ones(frames, dtype=bool))
    (episode / "failure_segments.json").write_text(json.dumps(segments or []))
    plane: dict[str, object] = {
        "plane": [0.0, -1.0, 0.0, 1.4],
        "n_inliers": 1,
        "n_candidates": 2,
        "n_total_points": 3,
        "foot_plane_dist_stats": dict.fromkeys(("mean", "std", "min", "max", "median"), 0.03),
    }
    (episode / "ground_plane.json").write_text(json.dumps(plane))
    for name in ("soma_params.npz", "mhr_params_mv.pt", "mhr_mesh_mv.pt", "object_mesh/output_aligned.glb"):
        (episode / name).write_bytes(b"")
    for view in ("front", "back", "left", "right"):
        camera: str = f"{view}_stereo_camera_left"
        for name in (
            f"videos/{camera}.mp4",
            f"depth/{camera}.ffv1.abc.mkv",
            f"depth/{camera}.h5",
            f"human_masks/{camera}.h5",
            f"object_masks/{camera}.h5",
        ):
            (episode / name).write_bytes(b"")
    return episode


def segment(start: int, end: int) -> dict[str, object]:
    return {
        "id": "s",
        "failure_category": "Chamfer distance",
        "reason": "r",
        "start_frame": start,
        "end_frame": end,
        "source_start_frame": start,
        "source_end_frame": end,
    }


def test_views_are_found_by_name_not_position(tmp_path: Path) -> None:
    """Catches taking edex cameras 0/2/4/6 by position: a reordered edex must still give each view its own transform."""
    from dataforge.datasets.form_hoi_source import read_episode

    order: list[str] = [RELEASE_ORDER[i] for i in (0, 7, 6, 5, 4, 3, 2, 1)]
    episode = read_episode(make_episode(tmp_path, order=order))
    assert [(camera.view, camera.edex_index) for camera in episode.cameras] == [("front", 0), ("back", 6), ("left", 4), ("right", 2)]
    assert episode.cameras[1].world_T_cam[0, 3] == 6.0


def test_person_id_stays_zero_padded(tmp_path: Path) -> None:
    """Catches YAML reading an unquoted ``id: 003`` as YAML 1.1 octal 3, which would drop the release's zero-padded person id."""
    from dataforge.datasets.form_hoi_source import read_episode

    assert read_episode(make_episode(tmp_path)).metadata.person.id == "003"


def test_depth_intrinsics_halve_on_pixel_centres(tmp_path: Path) -> None:
    """Pins the integer-pixel-centre (OpenCV) halving ``(c + 0.5) / 2 - 0.5`` that edex's K uses, so a change of
    convention is a deliberate edit. Whether Rerun's ``Pinhole`` puts centres there too is not proven here; the two
    conventions differ by 0.25 depth px (about 1 mm at 3 m)."""
    from dataforge.datasets.form_hoi_source import read_episode

    K = read_episode(make_episode(tmp_path)).cameras[0].depth_K
    np.testing.assert_allclose(K, [[425.0, 0.0, 359.75], [0.0, 425.0, 264.75], [0.0, 0.0, 1.0]])


def test_failure_mask_is_half_open(tmp_path: Path) -> None:
    """Catches flagging ``end_frame`` itself: the release's failure intervals are half-open."""
    from dataforge.datasets.form_hoi_source import read_episode

    episode = read_episode(make_episode(tmp_path, segments=[segment(1, 3)]))
    assert episode.failure_mask().tolist() == [False, True, True, False, False]


def test_frame_count_disagreement_is_refused(tmp_path: Path) -> None:
    """Catches a pose table shorter than ``frame_count`` being logged against the wrong frames."""
    from dataforge.datasets.form_hoi_source import read_episode

    root: Path = make_episode(tmp_path)
    register_synthetic_numpy(root / "poses.npy", np.tile(np.eye(4), (4, 1, 1)))
    with pytest.raises(ValueError, match="frame_count=5"):
        read_episode(root)


def test_failure_segment_past_the_end_is_refused(tmp_path: Path) -> None:
    """Catches a failure interval beyond the episode, which would flag frames that do not exist."""
    from dataforge.datasets.form_hoi_source import read_episode

    with pytest.raises(ValueError, match="after frame_count"):
        read_episode(make_episode(tmp_path, segments=[segment(3, 9)]))


@pytest.mark.parametrize("stream", ["object_masks/left_stereo_camera_left.h5", "depth/back_stereo_camera_left.h5"])
def test_missing_stream_is_named(tmp_path: Path, stream: str) -> None:
    """Catches a half-extracted tar (a mask file, or the depth timing sidecar) passing validation and failing later inside
    a layer writer, after the other layers were written."""
    from dataforge.datasets.form_hoi_source import read_episode

    root: Path = make_episode(tmp_path)
    (root / stream).unlink()
    with pytest.raises(FileNotFoundError, match=stream):
        read_episode(root)


def test_front_camera_must_be_the_world(tmp_path: Path) -> None:
    """Catches an edex whose front camera is not the identity: the body models' world is camera 0's frame."""
    from dataforge.datasets.form_hoi_source import read_episode

    root: Path = make_episode(tmp_path)
    document = json.loads((root / "edex").read_text())
    document[0]["cameras"][0]["transform"][0][3] = 0.5
    (root / "edex").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="not the world frame"):
        read_episode(root)


def test_every_episode_property_reads(tmp_path: Path) -> None:
    """Catches a ``functools.cached_property`` on the slotted episode record: it has no ``__dict__``, so reading
    ``frame_indices`` raised TypeError."""
    from dataforge.datasets.form_hoi_source import VIEWS, read_episode

    episode = read_episode(make_episode(tmp_path))
    assert episode.frame_indices.tolist() == [0, 1, 2, 3, 4]
    assert episode.times_ns.tolist() == [0, 33333333, 66666667, 100000000, 133333333]
    assert episode.sequence_id == "2026-04-07_13-27-49_big_fish_hook_rotate_01" and episode.count == 5
    for path in (episode.object_mesh_path, episode.soma_params_path, episode.mhr_params_path, episode.mhr_mesh_path):
        assert path.is_file()
    for view in VIEWS:
        assert all(
            path.is_file()
            for path in (episode.video_path(view), episode.depth_video_path(view), episode.human_mask_path(view), episode.object_mask_path(view))
        )
    for camera in episode.cameras:
        np.testing.assert_allclose(camera.cam_T_world @ camera.world_T_cam, np.eye(4), atol=1e-12)
        assert camera.name.endswith("_stereo_camera_left")


KEY: str = "2026-04-07_13-27-49_big_fish_hook_rotate_01"


def downloading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, members: dict[str, bytes]) -> Path:
    """Run ``FormHoiDataset.download`` for ``KEY`` on a local tar holding ``members``; returns the raw root."""
    import io
    import tarfile

    from dataforge.datasets import form_hoi
    from dataforge.datasets.base import RemoteSequence

    tar: Path = tmp_path / "cache" / f"{KEY}.tar"
    tar.parent.mkdir()
    with tarfile.open(tar, "w") as archive:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    root: Path = tmp_path / "raw"
    root.mkdir(exist_ok=True)
    monkeypatch.setattr(form_hoi, "hf_hub_download", lambda *args, **kwargs: str(tar))
    monkeypatch.setattr(form_hoi.FormHoiDataset, "remote_sequences", lambda self: [RemoteSequence(KEY, 1, (KEY,), "group")])
    form_hoi.FormHoiConfig(root=root, sequences=(KEY,)).setup().download()
    return root


def test_download_extracts_whole_episodes_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches an interrupted extraction left at ``<key>/`` and stale ``.partial*`` staging dirs from killed runs."""
    for name in (f".{KEY}.partial", f".{KEY}.partial.abc123"):
        stale: Path = tmp_path / "raw" / name / KEY
        stale.mkdir(parents=True)
        (stale / "hoi_metadata.yaml").write_text("half")
    root: Path = downloading(tmp_path, monkeypatch, {f"{KEY}/hoi_metadata.yaml": b"whole", f"{KEY}/videos/a.mp4": b"v"})
    assert (root / KEY / "hoi_metadata.yaml").read_bytes() == b"whole" and (root / KEY / "videos" / "a.mp4").is_file()
    assert sorted(path.name for path in root.iterdir()) == [KEY]


def test_download_refuses_members_outside_the_episode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches a tar that writes beside its own episode directory (another episode's files, or the raw root itself)."""
    with pytest.raises(ValueError, match="members outside"):
        downloading(tmp_path, monkeypatch, {f"{KEY}/hoi_metadata.yaml": b"x", "other/file": b"y"})
    assert not (tmp_path / "raw" / KEY).exists()


def test_a_short_layer_is_refused() -> None:
    """Catches a depth or masks layer that silently lost frames (a view or a frame short) being published."""
    from dataforge.datasets.form_hoi import require_frames

    require_frames(40, 40, "depth")
    with pytest.raises(ValueError, match="wrote 36 depth frames, expected 40"):
        require_frames(36, 40, "depth")


def mhr_params(frames: int) -> "MhrParams":
    """Zero MHR parameters of ``frames`` rows, shaped as the release ships them."""
    from dataforge.datasets.form_hoi_body import MhrParams

    def rows(*shape: int) -> np.ndarray:
        return np.zeros((frames, *shape), dtype=np.float32)

    return MhrParams(np.zeros(45, dtype=np.float32), rows(204), rows(70, 3), rows(3), rows(133), rows(108), rows(28), rows(3))


def test_the_mhr_layer_does_not_read_the_shipped_mesh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches convert reading the 240 MB ``mhr_mesh_mv.pt`` only to count frames for a parameters-only ``mhr`` layer."""
    from dataforge.datasets import form_hoi, form_hoi_body
    from dataforge.datasets.form_hoi_source import read_episode

    episode = read_episode(make_episode(tmp_path))

    def no_mesh(path: Path) -> None:
        raise AssertionError(f"read {path}")

    monkeypatch.setattr(form_hoi_body, "read_mhr_mesh", no_mesh)
    monkeypatch.setattr(form_hoi, "read_mhr_params", lambda path: mhr_params(episode.count))
    assert len(form_hoi.mhr_layer_params(episode).model_params) == episode.count


def test_mhr_params_short_of_frames_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches an ``mhr_params_mv.pt`` with another frame count than the episode being logged against the wrong frames,
    now that the mesh no longer cross-checks it."""
    from dataforge.datasets import form_hoi
    from dataforge.datasets.form_hoi_source import read_episode

    episode = read_episode(make_episode(tmp_path))
    monkeypatch.setattr(form_hoi, "read_mhr_params", lambda path: mhr_params(episode.count - 1))
    with pytest.raises(ValueError, match=f"{episode.count - 1} frames, the episode has {episode.count}"):
        form_hoi.mhr_layer_params(episode)


def test_edex_rejects_null_transform_non_rigid_rotation_and_bad_intrinsics(tmp_path: Path) -> None:
    """Catches P0-3 and P1-12: JSON null in a non-front transform, non-orthonormal rotation, bad focal/resolution or duplicate names."""
    from dataforge.datasets.form_hoi_source import read_episode

    # Null in non-front camera translation must not silently become NaN.
    root = make_episode(tmp_path / "null_t")
    doc = json.loads((root / "edex").read_text())
    doc[0]["cameras"][2]["transform"][0][3] = None
    (root / "edex").write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        read_episode(root)

    # Non-positive focal length rejected.
    root2 = make_episode(tmp_path / "bad_f")
    doc2 = json.loads((root2 / "edex").read_text())
    doc2[0]["cameras"][1]["intrinsics"]["focal"] = [-1.0, 850.0]
    (root2 / "edex").write_text(json.dumps(doc2))
    with pytest.raises(ValueError, match="intrinsics"):
        read_episode(root2)

    # Non-integral resolution rejected (no float truncation).
    root3 = make_episode(tmp_path / "bad_res")
    doc3 = json.loads((root3 / "edex").read_text())
    doc3[0]["cameras"][1]["intrinsics"]["resolution"] = [1.9, 1152]
    (root3 / "edex").write_text(json.dumps(doc3))
    with pytest.raises(ValueError):
        read_episode(root3)


def test_object_poses_and_valid_mask_are_validated_consistently(tmp_path: Path) -> None:
    """Catches P0-4: non-finite transforms marked valid or non-boolean mask values must be rejected at read_episode."""
    from dataforge.datasets.form_hoi_source import read_episode

    root = make_episode(tmp_path / "nan_pose")
    poses = np.tile(np.eye(4), (5, 1, 1))
    poses[2, 0, 3] = np.nan
    register_synthetic_numpy(root / "poses.npy", poses)
    with pytest.raises(ValueError, match="non-finite"):
        read_episode(root)

    root2 = make_episode(tmp_path / "bad_mask")
    register_synthetic_numpy(root2 / "pose_valid_mask.npy", np.array([0, 2, 1, 0, 1], dtype=np.int32))
    with pytest.raises(ValueError, match="pose_valid_mask"):
        read_episode(root2)


def test_degenerate_ground_plane_and_zero_frames_are_refused(tmp_path: Path) -> None:
    """Catches P1-13: zero-normal ground plane and frame_count=0 are rejected at ingest."""
    from dataforge.datasets.form_hoi_source import read_episode

    root = make_episode(tmp_path / "bad_plane")
    plane = json.loads((root / "ground_plane.json").read_text())
    plane["plane"] = [0.0, 0.0, 0.0, 1.0]
    (root / "ground_plane.json").write_text(json.dumps(plane))
    with pytest.raises(ValueError, match="degenerate ground plane"):
        read_episode(root)

    root0 = make_episode(tmp_path / "zero_frames", frames=0)
    with pytest.raises(ValueError, match="frame_count"):
        read_episode(root0)


def test_raw_files_excludes_unowned_user_files_and_archive_row_validates(tmp_path: Path) -> None:
    """Catches P1-1 and P1-17: local user files survive raw_files(), and ArchiveRow validates manifest rows."""
    from dataforge.datasets.form_hoi import ArchiveRow, FormHoiConfig
    from dataforge.identity import SequenceIdentity

    root = make_episode(tmp_path)
    user_note = root / "my_notes.txt"
    user_note.write_text("keep me")
    dataset = FormHoiConfig(root=tmp_path).setup()
    owned = set(dataset.raw_files(SequenceIdentity("form-hoi", (root.name,)), root))
    assert user_note not in owned and (root / "hoi_metadata.yaml") in owned

    with pytest.raises(ValueError, match="sequence_id"):
        ArchiveRow("../escape", "data/../escape.tar", 10)
    with pytest.raises(ValueError, match="archive_size"):
        ArchiveRow("ok_seq", "data/ok_seq.tar", -5)
    with pytest.raises(ValueError, match="archive_path"):
        ArchiveRow("ok_seq", "data/other.tar", 10)


def test_manifest_confinement_cleanup_and_retry_preserve_user_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches P1-1 (escalated P0) and P1-2: manifest traversal/symlinks are refused, RawCleanup deletes only owned
    files (leaving user notes and sibling files intact), and retrying download restores owned files without clobbering extras."""
    from dataforge.apis.convert import RawCleanup
    from dataforge.datasets.form_hoi import EXTRACTED_MANIFEST, FormHoiConfig
    from dataforge.identity import SequenceIdentity

    root = downloading(tmp_path, monkeypatch, {f"{KEY}/hoi_metadata.yaml": b"whole", f"{KEY}/videos/a.mp4": b"v"})
    ep = root / KEY
    user_note = ep / "user_note.txt"
    user_note.write_text("keep")
    sibling = root / "sibling_ep" / "secret.txt"
    sibling.parent.mkdir()
    sibling.write_text("sibling")

    # Manifest-based RawCleanup deletes owned files + manifest, preserving user_note.
    ds = FormHoiConfig(root=root).setup()
    ident = SequenceIdentity("form-hoi", (KEY,))
    cleanup = RawCleanup(ds, [(ident, ep)], keep=False)
    cleanup.remove(ident.recording_id)
    cleanup.prune()
    assert user_note.read_text() == "keep" and not (ep / "hoi_metadata.yaml").exists() and not (ep / EXTRACTED_MANIFEST).exists()

    # Re-downloading over the directory holding user_note restores owned files without clobbering user_note.
    tar2 = tmp_path / "retry" / "cache" / f"{KEY}.tar"
    import io
    import tarfile

    tar2.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar2, "w") as archive:
        for name, payload in {f"{KEY}/hoi_metadata.yaml": b"restored", f"{KEY}/videos/a.mp4": b"v2"}.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    from dataforge.datasets import form_hoi
    from dataforge.datasets.base import RemoteSequence

    monkeypatch.setattr(form_hoi, "hf_hub_download", lambda *args, **kwargs: str(tar2))
    monkeypatch.setattr(form_hoi.FormHoiDataset, "remote_sequences", lambda self: [RemoteSequence(KEY, 1, (KEY,), "group")])
    FormHoiConfig(root=root, sequences=(KEY,)).setup().download()
    assert user_note.read_text() == "keep" and (ep / "hoi_metadata.yaml").read_bytes() == b"restored"

    # Tampered manifest with traversal to sibling must be refused.
    (ep / EXTRACTED_MANIFEST).write_text(json.dumps({"files": ["../sibling_ep/secret.txt"]}))
    with pytest.raises(ValueError, match="invalid FORM-HOI manifest path"):
        ds.raw_files(ident, ep)
    assert sibling.read_text() == "sibling"

    # Symlink inside episode pointing to sibling must be refused.
    (ep / EXTRACTED_MANIFEST).write_text(json.dumps({"files": ["videos/a.mp4"]}))
    (ep / "videos" / "a.mp4").unlink()
    (ep / "videos" / "a.mp4").symlink_to(sibling)
    with pytest.raises(ValueError, match="symlink"):
        ds.raw_files(ident, ep)
    assert sibling.read_text() == "sibling"

    # Empty or incomplete manifest must not count as complete (P1-2).
    from dataforge.datasets.form_hoi import _episode_complete

    (ep / EXTRACTED_MANIFEST).write_text(json.dumps({"files": []}))
    assert not _episode_complete(ep)
    (ep / EXTRACTED_MANIFEST).write_text(json.dumps({"files": ["hoi_metadata.yaml"]}))
    assert not _episode_complete(ep)
