from simtwin.person_textures import training_ids


def test_holdout():
    assert training_ids([0, 10, 11, 12, 97], (11,)) == [0, 12]


def test_gate():
    import numpy as np

    from simtwin.person_textures import gated

    labels = np.ones((25, 25), np.uint8)
    labels[:, :3] = 2
    obj = np.zeros_like(labels)
    obj[12, 14] = 1
    assert gated(labels, obj)[12, [4, 5, 9, 20]].tolist() == [0, 1, 0, 1]


def test_cloth(tmp_path):
    import numpy as np

    from simtwin.person_sim import cloth

    joints = np.zeros((151, 77, 3), "f")
    joints[:, 3, 2] = 0.4
    joints[:, 11, 0] = 0.2
    result = cloth(tmp_path, joints)
    assert result.stable and result.seconds >= 5 - 1e-6


def test_outlier():
    import numpy as np

    from simtwin.person_textures import fuse

    def observations():
        for color, facing in [(40, 1)] * 5 + [(42, 1)] * 5 + [(255, 1), (55, 0.15)]:
            yield np.array([0]), np.full((1, 3), color, "f"), np.ones(1, "f"), np.array([facing], "f")

    mean, valid = fuse(2, observations)
    assert valid.tolist() == [True, False]
    np.testing.assert_allclose(mean[0], 41, atol=0.1)


def test_all_views_contribute():
    import numpy as np

    from simtwin.person_textures import fuse

    def observations():
        for color in [100, 100, 100, 108]:
            yield np.array([0]), np.full((1, 3), color, "f"), np.ones(1, "f"), np.ones(1, "f")

    mean, _ = fuse(1, observations)
    np.testing.assert_allclose(mean[0], 102)


def test_poke_through():
    import numpy as np
    import trimesh

    from simtwin.person_sim import audit

    mesh = trimesh.creation.icosphere(subdivisions=1)
    v = np.asarray(mesh.vertices, dtype="f")
    f = np.asarray(mesh.faces)
    tracks = {"body_collision": (np.stack([v, v]), f, None), "top": (np.stack([1.02 * v, 0.98 * v]), f, None)}
    result = audit(tracks, [0, 1])["top"]
    assert result.maximum == len(v)
    assert result.mean == len(v) / 2


def test_remote_garment():
    import numpy as np
    import trimesh

    from simtwin.person_sim import audit

    mesh = trimesh.creation.icosphere(subdivisions=1)
    v = np.asarray(mesh.vertices, dtype="f")[None]
    f = np.asarray(mesh.faces)
    assert audit({"body_collision": (v, f, None), "hair": (v + 10, f, None)}, [0])["hair"].maximum == 0


def test_recording_last_batch(tmp_path):
    from types import SimpleNamespace

    import numpy as np
    import rerun as rr

    from simtwin.person_sim import recording

    ep = SimpleNamespace(frame_indices=np.arange(33), times_ns=np.arange(33) * 33333333)
    spec = SimpleNamespace(part_name="body_collision")
    manifest = SimpleNamespace(parts=[spec], episode_id="test")
    v = np.zeros((33, 3, 3), "f")
    recording(tmp_path, ep, {"body_collision": (v, np.array([[0, 1, 2]]), None)}, manifest)
    frames = []
    for chunk in rr.chunk.RrdReader(tmp_path / "person_r2.rrd").stream():
        if not chunk.is_static:
            batch = chunk.to_record_batch()
            assert "video_time" in batch.schema.names
            frames.extend(batch.column("frame_index").to_pylist())
    assert sorted(frames) == list(range(33))


def test_fill_preserves_observations():
    import numpy as np

    from simtwin.person_textures import fill_holes

    tex = np.zeros((17, 17, 3), np.uint8)
    tex[8, 8:10] = [[110, 111, 112], [115, 116, 117]]
    filled = fill_holes(tex, tex[:, :, 0] > 0)
    np.testing.assert_array_equal(filled[8, 8:10], tex[8, 8:10])
    np.testing.assert_array_equal(filled[8, 0], tex[8, 8])
