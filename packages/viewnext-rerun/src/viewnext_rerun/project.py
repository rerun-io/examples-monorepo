"""Studio projects (`*.viewnext.json`, `<template>.pctool.json`) built from photos, for `viewnext-run`."""

import base64
import math
from typing import Any, TypeAlias

import numpy as np
import rerun as rr
from jaxtyping import Float64
from numpy import ndarray
from scipy.spatial.transform import Rotation

from viewnext_rerun.lift_blob import Lift
from viewnext_rerun.studio import ASPECTS, FLIP, photo_bytes

Project: TypeAlias = dict[str, Any]
"""The studio's own project format, version 1 (`projectBlob` in the Space's app.js)."""


def image_media_type(blob: bytes) -> rr.components.MediaType:
    """PNG or JPEG from the magic bytes: the inputs keep their bytes under a `.jpg` name, and `rr.MediaType` has only these two."""
    if blob.startswith(b"\x89PNG\r\n\x1a\n"):
        return rr.MediaType.PNG
    if blob.startswith(b"\xff\xd8\xff"):
        return rr.MediaType.JPEG
    raise ValueError(f"neither PNG nor JPEG (first bytes {blob[:8]!r})")


def data_url(blob: bytes) -> str:
    return f"data:{image_media_type(blob).value};base64," + base64.b64encode(blob).decode()


def stored_view(name: str, photo: bytes, lift: Lift) -> dict[str, Any]:
    """One photo of a `lift_multi` answer as a project stores it: the camera as three.js column-major elements."""
    arrays: dict[str, str] = {key: base64.b64encode(array.tobytes()).decode() for key, array in (("index", lift.index), ("points", lift.points), ("colors", lift.colors))}
    three: Float64[ndarray, "4 4"] = FLIP @ np.asarray(lift.header["c2w"], np.float64) @ FLIP
    return {"name": name, "dataURL": data_url(photo), "header": lift.header, "scale": lift.header["scale"], "visible": True, "c2w": three.T.reshape(-1).tolist(), **arrays}


def keyframe(view: dict[str, Any]) -> dict[str, Any]:
    """A keyframe at a view's own camera."""
    three: Float64[ndarray, "4 4"] = np.asarray(view["c2w"], np.float64).reshape(4, 4).T
    header: dict[str, Any] = view["header"]
    vfov: float = math.degrees(2 * math.atan(header["height"] / 2 / header["K"][1][1]))
    return {"position": three[:3, 3].tolist(), "quaternion": Rotation.from_matrix(three[:3, :3]).as_quat().tolist(), "fov": vfov}


def project_from_photos(names: list[str], photos: list[bytes], lifts: list[Lift]) -> Project:
    """A scene from several photos, with a camera path through the photos' own cameras in order."""
    views: list[dict[str, Any]] = [stored_view(name, photo, lift) for name, photo, lift in zip(names, photos, lifts, strict=True)]
    shape: float = views[0]["header"]["width"] / views[0]["header"]["height"]
    aspect: str = min(ASPECTS, key=lambda name: abs(math.log(ASPECTS[name][0] / ASPECTS[name][1] / shape)))
    settings: dict[str, Any] = {"frames": "97", "aspect": aspect, "resolution": "480p", "prompt": "", "ahead": "48", "faceForward": False}
    return {"version": 1, "views": views, "keys": [keyframe(view) for view in views], "settings": settings}


def made_by(view: dict[str, Any]) -> str | None:
    """The model that placed this view among several photos; None for a single photo or a view added by hand.

    A lift header holds one record under the model's own name, and nothing else in it is a record. So this also reads
    projects of models that this version does not know.
    """
    return next((name for name, value in view["header"].items() if isinstance(value, dict)), None)


def with_new_geometry(project: Project, lifts: list[Lift]) -> Project:
    """The project with new geometry for the photos that a geometry model placed; everything else stays.

    The new cameras are relative to the first of these photos, so it must be the world frame, as it is in every template.
    (The studio's `withNewGeometry` also takes scenes whose first photo was deleted.)
    """
    fresh = iter(lifts)
    views: list[dict[str, Any]] = [
        view if made_by(view) is None else {**stored_view(view["name"], photo_bytes(view), next(fresh)), "visible": view.get("visible", True)} for view in project["views"]
    ]
    return {**project, "views": views}
