"""A studio template (pctool project) turned into what the studio sends to /v1/generate (studio/app.js `generate`)."""

import base64
import math

import numpy as np
import pytest

from viewnext_rerun.studio import CatmullRomCurve3, image_targets, interpolate, local_file, studio_request

JPEG = b"\xff\xd8\xff\xe0fake-jpeg"


def view(name: str = "a.jpg", visible: bool = True) -> dict:
    return {"name": name, "dataURL": "data:image/jpeg;base64," + base64.b64encode(JPEG + name.encode()).decode(),
            "header": {"width": 768, "height": 536, "K": [[657.8, 0, 384], [0, 657.8, 268], [0, 0, 1]],
                       "model": "moge-2-vitl-normal"},
            "scale": 1.25, "visible": visible, "c2w": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]}


def project(keys: list[dict], aspect: str = "4:3", views: list[dict] | None = None, frames: int = 97) -> dict:
    return {"version": 1, "views": views or [view()], "keys": keys,
            "settings": {"frames": str(frames), "aspect": aspect, "resolution": "768p", "prompt": "", "faceForward": False}}


def key(position: list[float], fov: float = 90.0, quaternion: list[float] | None = None) -> dict:
    return {"position": position, "quaternion": quaternion or [0.0, 0.0, 0.0, 1.0], "fov": fov}


THREE_KEYS = [key([0, 0, 0], 60), key([1, 0.5, 0], 70), key([3, 0, 1], 50)]


# ---------------------------------------------------------------- three.js CatmullRomCurve3 (centripetal)

def test_the_curve_passes_through_every_keyframe() -> None:
    points = np.array([k["position"] for k in THREE_KEYS], np.float64)
    curve = CatmullRomCurve3(points)
    for i, point in enumerate(points):
        np.testing.assert_allclose(curve.point(i / (len(points) - 1)), point, atol=1e-12)


def test_evenly_spaced_collinear_keys_give_a_straight_evenly_timed_path() -> None:
    curve = CatmullRomCurve3(np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], np.float64))
    for u in (0.1, 0.25, 0.5, 0.8):
        np.testing.assert_allclose(curve.point(curve.u_to_t(u)), [2 * u, 0, 0], atol=1e-3)


def test_arc_lengths_use_200_divisions_and_grow() -> None:
    lengths = CatmullRomCurve3(np.array([k["position"] for k in THREE_KEYS], np.float64)).lengths()
    assert len(lengths) == 201 and lengths[0] == 0
    assert np.all(np.diff(lengths) > 0)


# ---------------------------------------------------------------- studio interpolate() and imageTargets()

def test_the_path_has_n_frames_from_the_first_to_the_last_keyframe() -> None:
    frames, key_frames = interpolate(THREE_KEYS, 49)
    assert len(frames) == 49
    np.testing.assert_allclose(frames[0]["position"], THREE_KEYS[0]["position"], atol=1e-12)
    np.testing.assert_allclose(frames[-1]["position"], THREE_KEYS[-1]["position"], atol=1e-12)
    assert frames[0]["fov"] == 60 and frames[-1]["fov"] == 50
    assert key_frames[0] == 0 and key_frames[-1] == 48 and 0 < key_frames[1] < 48


def test_the_rotation_spline_and_fov_keep_their_pinned_values() -> None:
    s20, c20 = math.sin(math.radians(20)), math.cos(math.radians(20))
    # The third key is in the other hemisphere, so the sign flip before the spline is covered.
    keys = [key([0, 0, 0], 60.0), key([1, 0.5, 0], 70.0, [0.0, s20, 0.0, c20]), key([3, 0, 1], 50.0, [0.0, -0.5, 0.0, -math.sqrt(0.75)]), key([4, 1, 1], 55.0, [0.1, 0.7, 0.0, math.sqrt(0.5)])]
    frames, key_frames = interpolate(keys, 7)
    assert key_frames == [0, 1, 4, 6]
    pinned = [
        [0.0, 0.0, 0.0, 1.0, 60.0],
        [0.0, 0.2538899905736161, 0.0, 0.9672331015254436, 67.24534737335117],
        [-0.0022059250585125777, 0.3903564813292322, 0.0, 0.9206611490547958, 65.1651518434961],
        [-0.006799597247744403, 0.4343751916541512, 0.0, 0.9007063663329399, 58.93778251153438],
        [-0.004200098675175643, 0.48189430168240815, 0.0, 0.8762192882932577, 52.10028660047408],
        [0.04434210314950021, 0.602952654942521, 0.0, 0.7965437048813104, 52.261004707807544],
        [0.09999999999999999, 0.7000000000000001, 0.0, 0.7071067811865477, 55.0],
    ]
    np.testing.assert_allclose([[*frame["quaternion"], frame["fov"]] for frame in frames], pinned, rtol=0, atol=1e-12)


def test_path_rotations_are_unit_quaternions_through_the_keys() -> None:
    turn = [0.0, math.sin(math.radians(30)), 0.0, math.cos(math.radians(30))]   # 60 degrees about y
    keys = [key([0, 0, 0]), key([1, 0, 0], quaternion=turn), key([2, 0, 0])]
    frames, key_frames = interpolate(keys, 21)
    for frame in frames:
        assert np.linalg.norm(frame["quaternion"]) == pytest.approx(1.0)
    middle = frames[key_frames[1]]["quaternion"]
    assert abs(float(np.dot(middle, turn))) > 0.99


def test_image_targets_are_the_keyframes_plus_cameras_splitting_the_widest_gaps() -> None:
    frames, key_frames = interpolate(THREE_KEYS, 97)
    targets = image_targets(THREE_KEYS, frames, key_frames, min_views=8)
    assert len(targets) == 8
    positions = [tuple(np.round(t["position"], 9)) for t in targets]
    for k in THREE_KEYS:   # every keyframe is a target, exactly
        assert tuple(np.round(np.asarray(k["position"], np.float64), 9)) in positions
    assert positions[0] == tuple(np.round(np.asarray(THREE_KEYS[0]["position"], np.float64), 9))


def test_the_studio_default_is_six_image_targets() -> None:
    frames, key_frames = interpolate(THREE_KEYS, 97)
    assert len(image_targets(THREE_KEYS, frames, key_frames)) == 6


def test_six_or_more_keyframes_are_the_image_targets() -> None:
    keys = [key([i, 0, 0]) for i in range(7)]
    frames, key_frames = interpolate(keys, 97)
    assert len(image_targets(keys, frames, key_frames, min_views=6)) == 7


# ---------------------------------------------------------------- the request (camerasJson + uploads)

def test_the_photos_are_the_views_own_bytes_so_template_captions_hit() -> None:
    request = studio_request(project(THREE_KEYS), mode="image", count=8)
    assert request.images == [JPEG + b"a.jpg"]


def test_hidden_views_are_not_sent_and_order_is_kept() -> None:
    views = [view("a.jpg"), view("b.jpg", visible=False), view("c.jpg")]
    request = studio_request(project(THREE_KEYS, views=views), mode="image", count=8)
    assert request.images == [JPEG + b"a.jpg", JPEG + b"c.jpg"]
    assert [i["name"] for i in request.cameras["inputs"]] == ["a.jpg", "c.jpg"]


def test_inputs_carry_the_view_camera_like_cameras_json() -> None:
    request = studio_request(project(THREE_KEYS), mode="image", count=8)
    (inp,) = request.cameras["inputs"]
    assert inp["c2w"] == np.eye(4).tolist()
    assert (inp["width"], inp["height"], inp["scale"], inp["model"]) == (768, 536, 1.25, "moge-2-vitl-normal")
    assert inp["image"] == "inputs/00.png"
    assert inp["K"][0][0] == 657.8


def test_a_three_js_keyframe_becomes_an_opencv_camera() -> None:
    keys = [key([1, 2, 3]), key([1, 2, 3])]
    request = studio_request(project(keys), mode="video", count=22)
    first = np.asarray(request.cameras["targets"]["path"]["c2w"][0])
    np.testing.assert_allclose(first[:3, 3], [1, -2, -3])
    np.testing.assert_allclose(first[:3, :3], np.eye(3))


def test_a_half_turn_about_y_flips_x_and_z() -> None:
    half_turn = [0.0, 1.0, 0.0, 0.0]   # three.js quaternion (x, y, z, w): 180 degrees about y
    request = studio_request(project([key([0, 0, 0], quaternion=half_turn), key([1, 0, 0], quaternion=half_turn)]),
                             mode="video", count=22)
    rotation = np.asarray(request.cameras["targets"]["path"]["c2w"][0])[:3, :3]
    np.testing.assert_allclose(rotation, np.diag([-1.0, 1.0, -1.0]), atol=1e-12)


def test_the_path_is_on_the_studio_output_size_with_its_vertical_fov() -> None:
    request = studio_request(project(THREE_KEYS), mode="video", count=49)
    path = request.cameras["targets"]["path"]
    assert (path["width"], path["height"]) == (1024, 768)   # the studio's 4:3 output size; the app rescales K
    assert request.aspect_ratio == "4:3"
    assert len(path["c2w"]) == len(path["K"]) == len(path["guide"]) == 49
    focal = 768 / 2 / math.tan(math.radians(60) / 2)
    np.testing.assert_allclose(path["K"][0], [[focal, 0, 512], [0, focal, 384], [0, 0, 1]])
    assert request.cameras["fps"] == 24
    assert len(request.cameras["keyframes"]) == 3


def test_sixteen_by_nine_uses_1280_by_720() -> None:
    path = studio_request(project(THREE_KEYS, aspect="16:9"), mode="image", count=8).cameras["targets"]["path"]
    assert (path["width"], path["height"]) == (1280, 720)
    assert len(path["c2w"]) == 8


def test_a_video_without_a_count_uses_the_projects_frame_setting() -> None:
    request = studio_request(project(THREE_KEYS, frames=97), mode="video", count=None)
    assert len(request.cameras["targets"]["path"]["c2w"]) == 97


def test_an_image_render_without_a_count_is_the_studio_default_of_six() -> None:
    request = studio_request(project(THREE_KEYS), mode="image", count=None)
    assert len(request.cameras["targets"]["path"]["c2w"]) == 6


def test_video_frames_stay_in_the_studio_range() -> None:
    with pytest.raises(ValueError):
        studio_request(project(THREE_KEYS), mode="video", count=200)


def test_upload_urls_name_the_uploaded_file() -> None:
    assert local_file("/v1/files/0123456789abcdef0123456789abcdef.json") == "0123456789abcdef0123456789abcdef.json"
