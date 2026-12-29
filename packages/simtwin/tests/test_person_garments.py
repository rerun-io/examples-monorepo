import numpy as np

from simtwin.person_eval import MAIN_HELD_OUT_FRAMES
from simtwin.person_garments import fit_frames, radial_profile


def test_split():
    ids = fit_frames(1071)
    assert len(ids) == 20
    assert not set(ids).intersection(MAIN_HELD_OUT_FRAMES)


def test_taper():
    height = np.linspace(0, 1, 512)
    angle = np.arange(512) * 2 * np.pi / 32
    radius = radial_profile(height, angle, 0.08 + height * 0.04)
    assert radius[-1] > radius[0] + 0.03


def test_contact_preserves_unrelated_fold():
    from simtwin.person_garments import resolve_contacts
    from simtwin.person_parts_io import count_poke_through_vertices

    base = np.array([[0, 0, 0], [0.02, 0, 0], [1, 0, 0]], dtype=np.float32)
    normals = np.tile(np.array([0, 0, 1], dtype=np.float32), (3, 1))
    cloth = np.array([[0, 0, 0.03], [0, 0, -0.006], [1, 0, 0.05]], dtype=np.float32)
    mask = np.ones(3, bool)
    assert count_poke_through_vertices(base, normals, mask, cloth) > 0
    resolve_contacts(cloth, base, normals, 0.004)
    assert count_poke_through_vertices(base, normals, mask, cloth) == 0
    assert np.isclose(cloth[2, 2], 0.05)


def test_opposing_folds_keep_local_clearance():
    from simtwin.person_garments import resolve_contacts
    from simtwin.person_parts_io import count_poke_through_vertices

    base = np.array([[0, 0, 0], [0.001, 0, 0.002]], dtype=np.float32)
    normals = np.array([[0, 0, 1], [0, 0, -1]], dtype=np.float32)
    cloth = base + normals * 0.004
    resolve_contacts(cloth, base, normals, 0.004)
    assert np.all(((cloth - base) * normals).sum(1) >= 0.004)
    assert count_poke_through_vertices(base, normals, np.ones(2, bool), cloth) == 0


def test_mask_split(tmp_path):
    import h5py

    from simtwin.person_eval import VIEWS

    for cam in VIEWS:
        with h5py.File(tmp_path / f"{cam}.h5", "w") as file:
            file["frame_indices"] = np.arange(0, 101, 5)
    assert fit_frames(101, tmp_path) == sorted(set(range(0, 101, 5)) - {10})


def test_level_open_hem_keeps_interior():
    from simtwin.garment_edges import extend_hems, smooth_edges

    track = np.zeros((2, 5, 3), dtype=np.float32)
    track[:, :, 2] = [0.1, 0.12, 0.14, 0.1, 0.19]
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    joints = np.zeros((2, 77, 3), dtype=np.float32)
    joints[:, 69, 2] = [0.105, 0.145]
    base = track.copy()
    base[1, :, 2] += 0.04
    boundary = smooth_edges(track, faces)
    result, triangles, uv = extend_hems(track, faces, np.zeros((4, 3, 2)), boundary, np.ones(5), joints, base)
    assert triangles.shape == (4, 3)
    assert uv.shape == (4, 3, 2)
    np.testing.assert_allclose(result[:, 1:, 2], np.repeat([[0.077], [0.117]], 4, axis=1), atol=1e-6)
    np.testing.assert_allclose(track[:, 4, 2], 0.19)


def test_stereo_excludes_other_garment():
    from simtwin.person_garments import stereo_fit

    depth = np.array([[0.01], [0.012], [0.09], [0.08]])
    labels = np.array([[3], [3], [3], [4]])
    assert np.isclose(stereo_fit(depth, labels, 3, 1)[0, 0], 0.012)


def test_sleeve_transition_ignores_occluded_skin():
    from simtwin.person_garments import cuff_position

    along = np.linspace(0, 0.6, 61)
    for end in (0.16, 0.56):
        labels = np.tile(np.where(along <= end, 3, 1), (3, 1))
        labels[1:] = 1
        residual = np.zeros_like(labels, dtype=float)
        residual[1:] = np.nan
        assert abs(cuff_position(along, labels, residual, 0.6) - end) < 0.015


def test_custom_split():
    held = (0, 6, 20, 34, 48, 62, 76, 90, 104, 118, 132, 145, 157)
    assert set(fit_frames(163, held_out_frames=held)).isdisjoint(held)
