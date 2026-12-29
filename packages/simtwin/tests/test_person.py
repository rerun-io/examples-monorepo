import numpy as np

from simtwin.person import raster, smooth


def test_depth_order():
    xy = np.tile([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]], (2, 1))
    depth, _, _ = raster(xy, np.repeat([1.0, 2.0], 3), np.arange(6).reshape(2, 3), (5, 5))
    assert depth[1, 1] == 1 and depth[4, 4] == 0


def test_sparse_fit():
    v = smooth(np.array([[0, 1, 2]]), np.array([0.04, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    assert np.all((v > 0.03) & (v <= 0.04))


def test_atlas_shared_edge():
    from simtwin.person import atlas

    faces = np.array([[0, 1, 2], [2, 1, 3]])
    colors = np.array([[10, 60, 80], [70, 50, 25], [45, 75, 20], [200, 200, 200]], dtype=np.uint8)
    uv, image = atlas(faces, colors)
    x, y = (uv * 2048).astype(int).T
    np.testing.assert_array_equal(image[y, x], colors[faces.ravel()])


def test_visibility():
    from simtwin.person import mask_iou

    a = np.array([True, True, False])
    b = np.array([True, False, True])
    assert mask_iou(a, b, np.array([False, True, True])) == (1.0, 1 / 3)


def test_bake_rejects_masked_and_occluded_pixels():
    from simtwin.person import bake

    # Two overlapping surfaces. The rear one must inherit the visible color.
    xy = np.array([[2.0, 2.0], [2.0, 12.0], [12.0, 2.0]])
    front = np.column_stack((xy, np.ones(3)))
    vertices = np.tile(np.vstack((front, 2 * front))[None], (3, 1, 1))
    rgb = np.full((16, 16, 3), 100, np.uint8)
    rgb[2, 2] = [0, 0, 255]
    safe = np.ones((16, 16), bool)
    safe[2, 2] = False
    data = [("front", 0, np.ones((16, 16)), safe, rgb, np.eye(4), np.eye(3), ~safe, safe)]
    uv, image = bake(vertices, np.arange(6).reshape(2, 3), data, {0})
    x, y = (uv * 2048).astype(int).T
    assert np.all(image[y, x] == 100)


def test_bake_excludes_missing_and_inconsistent_stereo():
    from simtwin.person import bake

    vertices = np.tile([[[2.0, 2.0, 1.0], [2.0, 12.0, 1.0], [12.0, 2.0, 1.0]]], (4, 1, 1))
    safe = np.ones((16, 16), bool)
    data = []
    for t, depth in enumerate([0.0, 1.036, 1.034]):
        rgb = np.full((16, 16, 3), 50 + 50 * t, np.uint8)
        data.append(("front", t, np.full(safe.shape, depth), safe, rgb, np.eye(4), np.eye(3), ~safe, safe))
    uv, image = bake(vertices, np.array([[0, 1, 2]]), data, {0, 1, 2})
    assert image.shape == (2048, 2048, 3)
    x, y = (uv * 2048).astype(int).T
    assert np.all(image[y, x] == 150)


def test_camera_balance_ignores_unshared_samples():
    from simtwin.person import camera_gain

    front = np.array([[100, 120, 90], [0, 0, 0]])
    side = np.array([[125, 120, 75], [240, 240, 240]])
    np.testing.assert_allclose(camera_gain(front, side), [0.8, 1, 1.2])


def test_match_skin_preserves_shading_and_clothing():
    from simtwin.person import match_skin

    regions = np.array(["Face", "LeftHand", "Neck"])
    front = np.array([[150, 120, 105], [0, 0, 0], [0, 0, 0]])
    color = np.array([[[150, 120, 105], [50, 50, 50]], [[180, 120, 75], [120, 80, 50]], [[180, 120, 75], [80, 90, 60]]], dtype=np.uint8)
    match_skin(color, regions, front)
    np.testing.assert_array_equal(color[1], [[150, 120, 105], [100, 80, 70]])
    np.testing.assert_array_equal(color[2], [[150, 120, 105], [80, 90, 60]])


def test_seam_weights_mix_at_boundary_only():
    from simtwin.person import seam_weights

    rest = np.array([[-0.03, 0, 0], [0, -0.01, 0], [0, 0.01, 0], [0.03, 0, 0]])
    faces = np.array([[0, 1, 2], [1, 2, 3]])
    labels = np.array([[0, 0], [1, 0]])
    weights = seam_weights(rest, faces, labels, np.array([[True, False], [True, False]]), 2)
    assert weights[0, 1] == weights[3, 0] == 0
    assert weights[0, 0] > 0 and weights[3, 1] > 0
    assert weights[1, 0] == weights[1, 1] > 0
