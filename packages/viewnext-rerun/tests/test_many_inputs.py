"""More than eight input photos: the Space's limit is on its page, not on the render that a saved request gets."""

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np

from viewnext_rerun.client import read_request, save_request
from viewnext_rerun.records import CameraInput, CamerasPayload, CameraTargets, TargetPath
from viewnext_rerun.rerun_log import _space_cameras
from viewnext_rerun.studio import StudioRequest, space_dir


def space_video_loop(window: Any) -> Any:
    """The Space's own ``_video`` (app.py itself loads the models on import), with ``window`` in place of the GPU call."""
    tree = ast.parse((space_dir() / "app.py").read_text())
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_video"]
    names: dict[str, Any] = {"np": np, "cam": _space_cameras(), "_window_gpu": window, "VIDEO_STEPS": 6}
    limits = [node for node in tree.body if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "MAX_REFERENCES"]
    exec(compile(ast.Module([*ast.parse("from __future__ import annotations").body, *limits, *body], []), "app.py", "exec"), names)
    return names["_video"]


def ring(count: int, radius: float) -> np.ndarray:
    poses = np.tile(np.eye(4), (count, 1, 1))
    angles = 2.0 * np.pi * np.arange(count) / count
    poses[:, 0, 3], poses[:, 1, 3] = radius * np.cos(angles), radius * np.sin(angles)
    return poses


def test_a_video_of_twelve_photos_uses_the_four_nearest_in_each_window(tmp_path: Path) -> None:
    lens = [[1000.0, 0.0, 688.0], [0.0, 1000.0, 384.0], [0.0, 0.0, 1.0]]
    inputs = [CameraInput(image=f"inputs/{i:02d}.png", name=f"cam{i}", c2w=pose.tolist(), K=lens, width=1376, height=768) for i, pose in enumerate(ring(12, 3.0))]
    path = TargetPath(kind="views", width=1376, height=768, c2w=ring(145, 2.0).tolist(), K=[lens] * 145)
    photos = [bytes([i]) for i in range(12)]
    save_request(tmp_path, StudioRequest(images=photos, cameras=CamerasPayload("OpenCV c2w; metres", 24, inputs, CameraTargets(path)), aspect_ratio="16:9"))
    request = read_request(tmp_path)
    assert request.images == photos

    given: list[tuple[list[int], np.ndarray]] = []

    def window(images, ctx, history, c2w, K, frames, *rest):  # noqa: ANN001, ANN002, ANN202
        given.append((ctx, c2w[len(ctx) + len(history) :][:, :3, 3]))
        return [object()] * frames, 1.0, 0.0, 0.0, {}

    in_c2w, in_K, path_c2w, path_K = _space_cameras().parse_path_json(json.loads((tmp_path / "cameras.json").read_text()), 1376, 768)
    frames, _ = space_video_loop(window)({}, request.images, in_c2w, in_K, path_c2w, path_K, None, 0, 1376, 768, "768p")
    assert len(frames) == 145 and len(given) == 3
    eyes = np.array([view.c2w for view in inputs])[:, :3, 3]
    for chosen, targets in given:
        assert len(chosen) == 4
        reach = np.linalg.norm(eyes[:, None] - targets, axis=-1).min(axis=1)
        assert set(chosen) <= set(np.flatnonzero(reach < 2.0).tolist()), "only photos beside this part of the path"
    assert max(max(chosen) for chosen, _ in given) >= 8 and len({photo for chosen, _ in given for photo in chosen}) > 8
