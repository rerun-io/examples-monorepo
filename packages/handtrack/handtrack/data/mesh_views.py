"""Labels from the hand meshes of the 2D-keypoint datasets that ship them: GSI RoboCap-10k (SOMA-X, ``hand_mesh`` layer) and
Gen-HumanEgo (MANO, ``hand_mesh`` layer), both at ``/world/gt/hands/<side>/mesh`` in the world frame, one row per ``frame_index``.

Three things come from the meshes:

* trust: a hand counts on a frame only where its mesh row holds a finite mesh. dataforge writes a ``Clear`` instead where the fit
  is not trusted (SOMA-X fit error over 3 mm) and NaN vertices on a SLAM dropout, so both drop out;
* the DetNet circle: the smallest circle around the mesh vertices in front of the camera and inside its image, in the net frame;
* visibility: ``labels.visibility.keypoints_hidden`` (a keypoint behind the OTHER hand's mesh), as the hand-model datasets do.
"""

from collections.abc import Sequence

import numpy as np
import pyarrow as pa
import torch
from jaxtyping import Bool, Float32, Int64
from numpy import ndarray
from torch import Tensor

from handtrack.data.rerun_source import HANDS, dense_rows
from handtrack.geometry.camera import CameraRig, in_front, inside_image, project, world_to_cameras
from handtrack.geometry.letterbox import Letterbox
from handtrack.labels.circles import enclosing_circles
from handtrack.labels.visibility import keypoints_hidden

MESH_ENTITIES: tuple[str, str] = (f"{HANDS}/left/mesh", f"{HANDS}/right/mesh")
VISIBILITY_VIEWS: int = 64
"""Camera views per ray-casting call (bounds the (view, ray, triangle) tensor: 64 x 21 x 1538 MANO faces)."""


_FACES: dict[str, Int64[Tensor, "f 3"]] = {}
"""Triangle indices per dataset: one topology per dataset (SOMA-X XLO for GSI, MANO for Gen-HumanEgo)."""


def mesh_faces(dataset, name: str, segment: str) -> Int64[Tensor, "f 3"]:
    """The hands' triangle indices: static (GSI) or on the first mesh row of each chunk (Gen-HumanEgo), from whichever hand logs them
    (a segment can have only one hand's mesh), read once per dataset; both sides share one topology."""
    if name not in _FACES:
        import datafusion

        for entity in MESH_ENTITIES:
            column: str = f"{entity}:Mesh3D:triangle_indices"
            selection = dataset.filter_segments([segment]).filter_contents([entity])
            rows: pa.Table = selection.reader(index=None).to_arrow_table()
            if column not in rows.column_names or not rows[column].combine_chunks().is_valid().to_numpy(zero_copy_only=False).any():
                rows = selection.reader(index="frame_index").select(column).filter(datafusion.col(column).is_not_null()).limit(1).to_arrow_table()
            valid = [row for row in rows[column].combine_chunks() if row.is_valid and len(row)] if column in rows.column_names else []
            if valid:
                _FACES[name] = torch.from_numpy(np.asarray(valid[0].values.flatten().to_numpy(zero_copy_only=False), dtype=np.int64).reshape(-1, 3))
                break
        else:
            raise ValueError(f"{name} {segment}: neither hand logs Mesh3D:triangle_indices; the segment lacks the hand_mesh layer")
    return _FACES[name]


def mesh_vertices(table: pa.Table) -> tuple[Float32[Tensor, "k 2 v 3"], Bool[Tensor, "k 2"]]:
    """Both hands' world-frame mesh per row (NaN without one) and where a whole finite mesh exists (no Clear, no dropout)."""
    columns: list[str] = [f"{entity}:Mesh3D:vertex_positions" for entity in MESH_ENTITIES if f"{entity}:Mesh3D:vertex_positions" in table.column_names]
    lengths: list[int] = [int(table[c].combine_chunks().value_lengths().fill_null(0).to_numpy(zero_copy_only=False).max(initial=0)) for c in columns]
    vertex_count: int = max(lengths, default=0)
    out: Float32[Tensor, "k 2 v 3"] = torch.full((table.num_rows, 2, vertex_count, 3), torch.nan)
    ok: Bool[Tensor, "k 2"] = torch.zeros((table.num_rows, 2), dtype=torch.bool)
    for side, entity in enumerate(MESH_ENTITIES):
        column: str = f"{entity}:Mesh3D:vertex_positions"
        if column not in table.column_names:
            continue
        vertices, has = dense_rows(table[column], vertex_count, inner=3)
        finite: Bool[ndarray, "k"] = has & np.isfinite(vertices).all(axis=(1, 2))
        out[:, side] = torch.from_numpy(vertices)
        ok[:, side] = torch.from_numpy(finite)
    return out, ok


def hidden_by_other_hand(points_cam: Float32[Tensor, "k c 2 21 3"], vertices_cam: Float32[Tensor, "k c 2 v 3"], faces: Int64[Tensor, "f 3"],
                         device: torch.device | None = None) -> Bool[Tensor, "k c 2 21"]:
    """``keypoints_hidden`` for every camera view (self-occlusion off, as for the hand-model datasets), on the GPU when there is one."""
    run_on: torch.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    frames, cameras = points_cam.shape[:2]
    points: Float32[Tensor, "q 2 21 3"] = points_cam.reshape(frames * cameras, 2, 21, 3)
    meshes: Float32[Tensor, "q 2 v 3"] = vertices_cam.reshape(frames * cameras, 2, -1, 3)
    margin: Float32[Tensor, "21"] = torch.zeros(21)
    parts: list[Bool[Tensor, "n 2 21"]] = [
        keypoints_hidden(points[start : start + VISIBILITY_VIEWS].to(run_on), meshes[start : start + VISIBILITY_VIEWS].to(run_on), faces, margin).cpu()
        for start in range(0, points.shape[0], VISIBILITY_VIEWS)
    ]
    hidden: Bool[Tensor, "q 2 21"] = torch.cat(parts) if parts else torch.zeros((0, 2, 21), dtype=torch.bool)
    return hidden.reshape(frames, cameras, 2, 21)


def mesh_circles(rig: CameraRig, vertices_cam: Float32[Tensor, "k c 2 v 3"], letterboxes: Sequence[Letterbox]) -> Float32[Tensor, "k c 2 3"]:
    """Smallest enclosing circle (cx, cy, r) in each camera's net frame of the mesh vertices in front of it and inside its image; NaN
    for a hand without such a vertex."""
    frames, cameras, _, count, _ = vertices_cam.shape
    flat: Float32[Tensor, "k c n 3"] = vertices_cam.reshape(frames, cameras, 2 * count, 3)
    pixels: Float32[Tensor, "k c n 2"] = project(rig, flat)
    seen: Bool[Tensor, "k c n"] = in_front(flat) & inside_image(rig, pixels) & torch.isfinite(pixels).all(dim=-1)
    net: Float32[Tensor, "k c n 2"] = torch.stack([letterbox.to_net(pixels[:, c]) for c, letterbox in enumerate(letterboxes)], dim=1)
    circles: Float32[ndarray, "k c 2 3"] = enclosing_circles(torch.nan_to_num(net).reshape(frames, cameras, 2, count, 2).numpy(),
                                                             seen.reshape(frames, cameras, 2, count).numpy())
    return torch.from_numpy(circles)


def to_cameras(rig: CameraRig, world_from_rig: Float32[Tensor, "k 4 4"], points_world: Float32[Tensor, "k 2 n 3"]) -> Float32[Tensor, "k c 2 n 3"]:
    """Both hands' world points in every camera of the rig."""
    frames, _, count, _ = points_world.shape
    cams: Float32[Tensor, "k c m 3"] = world_to_cameras(rig, world_from_rig, points_world.reshape(frames, 2 * count, 3))
    return cams.reshape(frames, cams.shape[1], 2, count, 3)
