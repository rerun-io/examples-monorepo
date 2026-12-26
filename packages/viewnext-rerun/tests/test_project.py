"""Projects from photos: what `viewnext-run --photos` renders is what the studio would open."""

import numpy as np
import pytest

from viewnext_rerun.lift_blob import Lift
from viewnext_rerun.project import made_by, project_from_photos, with_new_geometry
from viewnext_rerun.studio import studio_request

JPEG = b"\xff\xd8\xffphoto"


def lift(x_m: float, model: str = "loopmap", scale: float = 1.0) -> Lift:
    """A 768x576 photo with a 60 degree vertical view, `x_m` to the right of the first and tilted by 10 degrees."""
    c, s = np.cos(np.radians(10)), np.sin(np.radians(10))
    c2w = [[1, 0, 0, x_m], [0, c, -s, 0.5], [0, s, c, 0], [0, 0, 0, 1]]
    focal = 288 / np.tan(np.radians(30))
    header = {"width": 768, "height": 576, "K": [[focal, 0, 384], [0, focal, 288], [0, 0, 1]], "c2w": c2w, "scale": scale, "count": 1, model: {}}
    return Lift(header, np.array([7], np.uint32), np.array([[1, 2, 3]], np.float32), np.array([[9, 8, 7]], np.uint8))


def test_the_request_has_the_photos_cameras_and_a_path_through_them() -> None:
    request = studio_request(project_from_photos(["a.jpg", "b.jpg"], [JPEG, JPEG], [lift(0.0), lift(2.0)]), "image", 6)
    assert request.images == [JPEG, JPEG]
    np.testing.assert_allclose(request.cameras.inputs[1].c2w, lift(2.0).header["c2w"], atol=1e-9)
    path = np.array(request.cameras.targets.path.c2w)
    np.testing.assert_allclose(path[[0, -1]], [lift(0.0).header["c2w"], lift(2.0).header["c2w"]], atol=1e-6)
    assert len(path) == 6 and request.aspect_ratio == "4:3"
    assert request.cameras.keyframes[0].vfov == pytest.approx(60.0)


def test_new_geometry_replaces_only_the_photos_a_model_placed() -> None:
    old = project_from_photos(["a.jpg", "b.jpg"], [JPEG, JPEG], [lift(0.0, "mapanything"), lift(1.0, "mapanything")])
    added = {**old["views"][0], "name": "added.jpg", "header": {k: v for k, v in old["views"][0]["header"].items() if k != "mapanything"}}
    old["views"] = [old["views"][0], added, {**old["views"][1], "visible": False}]
    new = with_new_geometry(old, [lift(0.0), lift(3.0, scale=1.5)])
    assert [made_by(view) for view in new["views"]] == ["loopmap", None, "loopmap"]
    assert [view["name"] for view in new["views"]] == ["a.jpg", "added.jpg", "b.jpg"]
    assert (new["views"][2]["visible"], new["views"][2]["scale"]) == (False, 1.5)
    assert new["keys"] == old["keys"]


def test_a_project_names_its_model_even_when_this_version_does_not_know_it() -> None:
    assert [made_by({"header": lift(0.0, name).header}) for name in ("loopmap", "dmap", "mapanything", "a-later-model")] == ["loopmap", "dmap", "mapanything", "a-later-model"]
    assert made_by({"header": {"width": 768, "K": [[1.0]], "model": "moge-2-vitl-normal"}}) is None
