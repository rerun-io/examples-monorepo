"""Which way an Assembly101 recording's world lies, read off its exo cameras and read back from the written base."""

from pathlib import Path

import numpy as np
import pytest
from conftest import read_back, read_chunks, recording_properties
from numpy import ndarray
from scipy.spatial.transform import Rotation

from dataforge import schema, writing
from dataforge.datasets import assembly101_layers
from dataforge.datasets.assembly101_actions import Actions
from dataforge.datasets.assembly101_layers import CameraVideo, Poses, Scene, write_base
from dataforge.datasets.assembly101_source import EGO_RIG, EXO_SERIALS
from dataforge.datasets.assembly101_world import RIG_CENTRES
from dataforge.identity import SequenceIdentity
from dataforge.timing import SequenceTimer

WORLD_R_RIG: Rotation = Rotation.from_rotvec([0.3, -1.1, 2.0])


def written_base(path: Path, centres: ndarray, monkeypatch: pytest.MonkeyPatch) -> dict[str, tuple[ndarray, ndarray]]:
    """``{entity: (translation, mat3x3)}`` of the static transforms ``write_base`` logs for exo cameras at ``centres`` (metres)."""
    monkeypatch.setattr(assembly101_layers, "log_video_stream", lambda *_args, **_kwargs: None)
    exo: list[CameraVideo] = [CameraVideo(Path("v.mp4"), serial, rig, 0, (1280, 720), 1, 1) for rig, serial in enumerate(EXO_SERIALS)]
    ego: CameraVideo = CameraVideo(Path("v.mp4"), "20", EGO_RIG, 0, (636, 480), 1, 1)
    fixed: dict[str, ndarray] = {camera.key: np.eye(4) for camera in exo}
    for camera, centre in zip(exo, centres, strict=True):
        fixed[camera.key][:3, 3] = centre * 1000  # the release's millimetres
    poses: Poses = Poses(fixed, {}, np.array([0]), np.eye(4)[None], {ego.key: np.eye(4)}, 0.0)
    identity: SequenceIdentity = SequenceIdentity("assembly101", ("s",))
    with writing.recording_to(path, recording_id=identity.recording_id, send_properties=False) as recording:
        write_base(recording, Scene([*exo, ego], poses), identity, Actions(coarse=[], fine=[]), None, SequenceTimer())
    found: dict[str, tuple[ndarray, ndarray]] = {}
    for chunk in read_chunks(path):
        batch = chunk.to_record_batch()
        if chunk.is_static and "Transform3D:mat3x3" in batch.schema.names:
            translation, columns = (np.array(batch.column(f"Transform3D:{name}")[0].as_py()[0]) for name in ("translation", "mat3x3"))
            found[str(chunk.entity_path)] = (translation, columns.reshape(3, 3).T)  # Rerun stores a matrix by columns
    return found


def test_a_turned_base_is_carried_into_the_rig_frame(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    centres: ndarray = WORLD_R_RIG.apply(RIG_CENTRES) + [0.5, -1.0, 0.2]
    transforms = written_base(tmp_path / "s.rrd", centres, monkeypatch)
    translation, matrix = transforms["/world"]
    cameras: ndarray = np.array([transforms[schema.cam_path(rig, 0)][0] for rig in range(8)])
    np.testing.assert_allclose(cameras, centres, atol=1e-6)  # the shipped pose, in metres
    np.testing.assert_allclose(cameras @ matrix.T + translation, RIG_CENTRES, atol=1e-6)
    np.testing.assert_allclose(matrix @ WORLD_R_RIG.apply([0.0, 1.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-6)
    properties = recording_properties(read_back(tmp_path / "s.rrd"), "world")
    assert properties["turned_deg"] == pytest.approx(np.degrees(WORLD_R_RIG.magnitude()), abs=1e-4)


def test_a_base_that_lies_as_usual_gets_no_transform(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    small_turn: Rotation = Rotation.from_euler("z", 0.6, degrees=True)
    assert "/world" not in written_base(tmp_path / "s.rrd", small_turn.apply(RIG_CENTRES) + 0.05, monkeypatch)
    assert "/__properties/world" not in {str(chunk.entity_path) for chunk in read_chunks(tmp_path / "s.rrd")}


def test_cameras_that_are_not_the_rig_leave_the_world_as_shipped_and_say_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    centres: ndarray = WORLD_R_RIG.apply(RIG_CENTRES)
    centres[3] += [0.0, 1.0, 0.0]
    assert "/world" not in written_base(tmp_path / "s.rrd", centres, monkeypatch)
    assert "do not form the known rig" in str(recording_properties(read_back(tmp_path / "s.rrd"), "world")["note"])
