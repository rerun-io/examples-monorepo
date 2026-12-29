import numpy as np

from simtwin.person_hair_body import training_ids


def test_training():
    ids = training_ids(1071)
    assert len(ids) == 20 and not set(ids).intersection((10, 97, 185, 228, 316, 403, 447, 535, 666, 753, 841, 1016))


def test_wire():
    from simtwin.person_hair_body import wire

    v, f = wire(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.05]]))
    assert len(f) == 16
    np.testing.assert_allclose(np.linalg.norm(v[:, :2], axis=1), 0.00055)


def test_sparse_labels(tmp_path):
    import h5py

    from simtwin.person_hair_body import labels_at

    assert labels_at(tmp_path, "front", 3) is None
    with h5py.File(tmp_path / "front.h5", "w") as file:
        file["frame_indices"] = [10, 3]
        file["labels"] = np.array([[[6]], [[2]]], dtype="uint8")
    assert labels_at(tmp_path, "front", 3).item() == 2
    assert labels_at(tmp_path, "front", 10) is None
    assert 3 in training_ids(1071, tmp_path)


def test_read_split_track(tmp_path):
    import rerun as rr

    from simtwin.person_parts_io import load_part_render_frames

    path = tmp_path / "wire.rrd"
    rec = rr.RecordingStream("wire")
    rec.save(path)
    ent = "person_r2/parts/glasses/mesh"
    pixels = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    rec.log(
        ent,
        rr.Mesh3D.from_fields(
            triangle_indices=[[0, 1, 2]],
            vertex_texcoords=[[0, 0], [1, 0], [0, 1]],
            albedo_texture_buffer=pixels.tobytes(),
            albedo_texture_format=rr.encodings.ImageFormat(width=2, height=2, color_model="RGB", channel_datatype="U8"),
        ),
        static=True,
    )
    rec.set_time("frame_index", sequence=3)
    rec.log(ent, rr.Mesh3D.from_fields(vertex_positions=np.eye(3, dtype=np.float32)))
    rec.flush()
    rec.disconnect()
    part = load_part_render_frames(path, "glasses", (3,))[3]
    np.testing.assert_array_equal(part.texture, pixels)
    np.testing.assert_array_equal(part.vertices, np.eye(3))


def test_skin_gate():
    from simtwin.person_hair_body import skin_gate

    labels = np.ones((9, 9), dtype=np.uint8)
    labels[:, 0] = 3
    labels[:, 8] = 2
    mask = skin_gate(labels, np.ones_like(labels, dtype=bool))
    np.testing.assert_array_equal(np.flatnonzero(mask[4]), [3, 4, 5])


def test_rim_dimensions():
    from simtwin.person_hair_body import glasses

    eyes = np.array([[0.032, -0.081, 0.048], [-0.032, -0.081, 0.048]])
    v, _ = glasses(eyes, np.array([[0.0, -0.1, 0.048]]))
    rim = v[16 : 16 + 57 * 8].reshape(57, 8, 3).mean(axis=1)
    np.testing.assert_allclose(np.ptp(rim, axis=0), [0.046, 0, 0.03864], atol=1e-7)
    np.testing.assert_allclose(rim[:, 1], -0.105)


def test_custom_split():
    assert training_ids(12, held_out_frames=(6,)) == tuple(t for t in range(12) if t != 6)


def test_glasses_require_repeated_frontal_support():
    from simtwin.person_hair_body import has_glasses

    assert not has_glasses({})
    assert not has_glasses({0: 1000, 1: 0, 2: 20})
    assert not has_glasses(dict.fromkeys(range(20), 100))
    assert has_glasses({0: 150, 1: 240, 2: 210})


def test_rear_hair_needs_sustained_protrusion():
    from simtwin.person_hair_body import has_rear_bun

    rear = np.full(200, 0.124)
    rear[0] = 0.18
    assert not has_rear_bun(rear, 0.1)
    rear[:40] = 0.148
    assert has_rear_bun(rear, 0.1)
