from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from einops import rearrange
from jaxtyping import Bool, Float32, Float64, Int64, UInt8
from simplecv.camera_parameters import PinholeParameters, rescale_intri
from simplecv.rerun_log_utils import log_pinhole

from monopriors.depth_utils import clip_disparity, depth_edges_mask, depth_to_disparity, depth_to_points, inverse_depth_edges_mask
from monopriors.models.metric_depth import MetricDepthPrediction
from monopriors.models.multiview.multiview_model import MultiviewPred
from monopriors.models.relative_depth import RelativeDepthPrediction
from monopriors.models.stereo_depth import StereoDepthPrediction
from monopriors.models.surface_normal.base_normal_model import SurfaceNormalPrediction

CONFIDENCE_THRESHOLD: float = 0.5
"""Confidence in [0, 1] above which a pixel is shown as ``confident`` in the semantic mask."""


def log_confidence(
    pinhole_path: Path,
    confidence_hw: Float32[np.ndarray, "h w"],
    threshold: float = CONFIDENCE_THRESHOLD,
    static: bool = False,
) -> None:
    """Log a confidence map twice: the full [0, 1] spectrum as grayscale (``confidence``), and its
    thresholded semantic version as a segmentation image (``confidence_mask``: confident / not confident)."""
    confidence_u8: UInt8[np.ndarray, "h w"] = (np.clip(confidence_hw, 0.0, 1.0) * 255).astype(np.uint8)
    rr.log(f"{pinhole_path}/confidence", rr.Image(confidence_u8, color_model=rr.ColorModel.L), static=static)
    classes: list[rr.AnnotationInfo] = [
        rr.AnnotationInfo(id=0, label="not confident", color=(220, 60, 60)),
        rr.AnnotationInfo(id=1, label="confident", color=(60, 200, 90)),
    ]
    rr.log(f"{pinhole_path}/confidence_mask", rr.AnnotationContext(classes), static=True)
    rr.log(f"{pinhole_path}/confidence_mask", rr.SegmentationImage((confidence_hw > threshold).astype(np.uint8)), static=static)


def create_relative_depth_blueprint(parent_log_path: Path) -> rrb.Blueprint:
    """3D view beside image / depth / confidence (mask tab first, spectrum behind it).

    The confidence views stay in the layout even for predictors without a confidence head; an
    empty view is cheaper than a blueprint that depends on the prediction. Image-plane quads are
    excluded from the 3D view so only the point cloud and camera are drawn there.
    """
    pinhole_path: Path = parent_log_path / "camera" / "pinhole"
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(contents=["$origin/**", f"- {pinhole_path}/image", f"- {pinhole_path}/confidence", f"- {pinhole_path}/confidence_mask"]),
            rrb.Vertical(
                rrb.Spatial2DView(origin=f"{pinhole_path}/image"),
                rrb.Spatial2DView(origin=f"{pinhole_path}/depth"),
                rrb.Tabs(
                    rrb.Spatial2DView(origin=f"{pinhole_path}/confidence_mask", name="confidence mask"),
                    rrb.Spatial2DView(origin=f"{pinhole_path}/confidence", name="confidence"),
                    active_tab=0,
                ),
            ),
            column_shares=[3, 1],
        ),
        collapse_panels=True,
    )


def log_relative_pred(
    parent_log_path: Path,
    relative_pred: RelativeDepthPrediction,
    rgb_hw3: UInt8[np.ndarray, "h w 3"],
    remove_flying_pixels: bool = True,
    log_disparity: bool = False,
    jpeg_quality: int = 90,
    depth_edge_threshold: int | float = 1.1,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> None:
    cam_log_path: Path = parent_log_path / "camera"
    pinhole_path: Path = cam_log_path / "pinhole"

    # assume camera is at the origin
    cam_T_world_44: Float64[np.ndarray, "4 4"] = np.eye(4)

    rr.log(
        f"{cam_log_path}",
        rr.Transform3D(
            translation=cam_T_world_44[:3, 3],
            mat3x3=cam_T_world_44[:3, :3],
            relation=rr.TransformRelation.ChildFromParent,
        ),
    )
    rr.log(
        f"{pinhole_path}",
        rr.Pinhole(
            image_from_camera=relative_pred.K_33,
            width=rgb_hw3.shape[1],
            height=rgb_hw3.shape[0],
            camera_xyz=rr.ViewCoordinates.RDF,
        ),
    )
    rr.log(f"{pinhole_path}/image", rr.Image(rgb_hw3).compress(jpeg_quality=jpeg_quality))

    depth_hw: Float32[np.ndarray, "h w"] = relative_pred.depth
    # filter out any inf/nan values
    depth_hw = np.asarray(np.nan_to_num(depth_hw, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)

    if remove_flying_pixels:
        edges_mask: Bool[np.ndarray, "h w"] = depth_edges_mask(depth_hw, threshold=depth_edge_threshold)
        depth_hw = np.asarray(depth_hw * ~edges_mask, dtype=np.float32)

    rr.log(f"{pinhole_path}/depth", rr.DepthImage(depth_hw))

    if relative_pred.confidence is not None:
        log_confidence(pinhole_path, relative_pred.confidence, threshold=confidence_threshold)

    if log_disparity:
        # removes outliers from disparity (sometimes we can get weirdly large values)
        clipped_disparity: UInt8[np.ndarray, "h w"] = clip_disparity(relative_pred.disparity)
        # log to cam_log_path to avoid backprojecting disparity
        rr.log(f"{cam_log_path}/disparity", rr.DepthImage(clipped_disparity))

    depth_1hw: Float32[np.ndarray, "1 h w"] = rearrange(depth_hw, "h w -> 1 h w")
    pts_3d: Float32[np.ndarray, "h w 3"] = depth_to_points(depth_1hw, relative_pred.K_33)

    rr.log(
        f"{parent_log_path}/point_cloud",
        rr.Points3D(
            positions=pts_3d.reshape(-1, 3),
            colors=rgb_hw3.reshape(-1, 3),
        ),
    )


def start_eye(median_depth: float) -> rrb.EyeControls3D:
    """First viewpoint of a single-photo scene: from behind and above the camera, towards the middle of the scene."""
    return rrb.EyeControls3D(
        position=(0.35 * median_depth, -0.35 * median_depth, -0.6 * median_depth),
        look_target=(0.0, 0.0, median_depth),
        eye_up=(0.0, -1.0, 0.0),
    )


def log_depth_map(
    entity_path: Path, depth: Float32[np.ndarray, "h w"], depth_range: tuple[float, float] | None = None, half_precision: bool = False
) -> None:
    """Log a static depth picture; pixels without a finite depth stay empty. The default colours span its 2nd to 98th percentile.

    ``half_precision`` halves the bytes and keeps the depth to 0.1 %; depths beyond 65504 then count as none.
    """
    surface: Bool[np.ndarray, "h w"] = np.isfinite(depth) & (depth > 0.0)
    if half_precision:
        surface &= depth <= np.finfo(np.float16).max
    if depth_range is None and surface.any():
        near, far = np.percentile(depth[surface], (2.0, 98.0))
        depth_range = (float(near), float(far))
    filled: Float32[np.ndarray, "h w"] = np.where(surface, depth, np.float32(0.0))
    rr.log(f"{entity_path}", rr.DepthImage(filled.astype(np.float16) if half_precision else filled, meter=1.0, depth_range=depth_range), static=True)


def normals_to_rgb(normal_hw3: Float32[np.ndarray, "h w 3"]) -> UInt8[np.ndarray, "h w 3"]:
    """Unit normals as colours: [-1, 1] becomes [0, 255]."""
    return ((normal_hw3 + 1.0) / 2.0 * 255.0).astype(np.uint8)


def surface_mask(depth: Float32[np.ndarray, "h w"], edge_threshold: float | None = 0.04) -> Bool[np.ndarray, "h w"]:
    """The pixels that show a surface: finite, positive depth, and no flying pixel at a depth step.

    Args:
        depth: Depth map.
        edge_threshold: ``inverse_depth_edges_mask`` threshold that removes flying pixels; None keeps them.
    """
    surface: Bool[np.ndarray, "h w"] = np.isfinite(depth) & (depth > 0.0)
    if edge_threshold is None:
        return surface
    return surface & ~inverse_depth_edges_mask(np.where(surface, depth, np.float32(1e6)), threshold=edge_threshold)


def sample_grid(height: int, width: int, max_side: int) -> tuple[Int64[np.ndarray, "sh sw"], Int64[np.ndarray, "sh sw"], float]:
    """Rows and columns of a regular grid of pixels, at most ``max_side`` along the longer side, and the step between them."""
    step: float = max(1.0, max(height, width) / max_side)
    # Whole pixels, never averages: a mean across an edge would lie on no surface.
    rows, columns = (np.arange(0.0, side, step).astype(np.int64) for side in (height, width))
    v, u = np.meshgrid(rows, columns, indexing="ij")
    return v, u, step


def unproject(
    u: Int64[np.ndarray, "n"], v: Int64[np.ndarray, "n"], z: Float32[np.ndarray, "n"], K_33: Float32[np.ndarray, "3 3"]
) -> Float32[np.ndarray, "n 3"]:
    """Camera-space points of the pixels ``(u, v)`` at depth ``z``."""
    return np.stack([(u - K_33[0, 2]) / K_33[0, 0] * z, (v - K_33[1, 2]) / K_33[1, 1] * z, z], axis=-1).astype(np.float32)


def surface_cloud(
    depth: Float32[np.ndarray, "h w"],
    K_33: Float32[np.ndarray, "3 3"],
    rgb_hw3: UInt8[np.ndarray, "h w 3"],
    keep: Bool[np.ndarray, "h w"],
    max_side: int = 1024,
    radius: float = 1.5,
    scale: float = 1.0,
) -> rr.Points3D:
    """A regular subset of a depth map's pixels as coloured points.

    It shows what a surface hides: on hair or ironwork a mesh joins or drops what lies between two samples.

    Args:
        depth: Depth map.
        K_33: Camera in pixels.
        rgb_hw3: Photo of the same size.
        keep: The pixels that may give a point (:func:`surface_mask`).
        max_side: At most this many points along the photo's longer side, to keep the recording small.
        radius: Radius of a point in steps between neighbours. A wall seen from its front closes at 0.71; smaller points let the
            background shine through.
        scale: Factor on the positions.
    """
    v, u, step = sample_grid(depth.shape[0], depth.shape[1], max_side)
    kept: Bool[np.ndarray, "sh sw"] = keep[v, u]
    v, u = v[kept], u[kept]
    z: Float32[np.ndarray, "n"] = depth[v, u] * np.float32(scale)
    return rr.Points3D(positions=unproject(u, v, z, K_33), colors=rgb_hw3[v, u], radii=radius * step * z / K_33[0, 0])


MAX_MESH_SIDE: int = 640
"""``surface_mesh`` takes at most this many vertices along a photo's longer side; the photo on it keeps more detail."""
MAX_TEXTURE_SIDE: int = 1024
"""Longest side of a photo that travels uncompressed. A scene is about this wide on a laptop."""
COMPARE_GAP: float = 0.1
"""Space between the two models of a comparison, in median depths."""
MAX_POINTS_SIDE: int = 512
"""Points along a photo's longer side in a comparison: two clouds, 350,000 points, turn at 124 fps on an M4."""


def photo_texture(rgb_hw3: UInt8[np.ndarray, "h w 3"]) -> UInt8[np.ndarray, "th tw 3"]:
    """The photo, reduced to ``MAX_TEXTURE_SIDE``."""
    height, width, _ = rgb_hw3.shape
    shrink: float = min(1.0, MAX_TEXTURE_SIDE / max(height, width))
    if shrink == 1.0:
        return rgb_hw3
    return np.asarray(cv2.resize(rgb_hw3, (round(width * shrink), round(height * shrink)), interpolation=cv2.INTER_AREA), dtype=np.uint8)


MAX_DEPTH_SIDE: int = 640
"""Longest side of a multi-view depth picture. The models predict 518 pixels or fewer; a photo-sized map only repeats them."""


def picture_pinhole(pinhole: PinholeParameters) -> PinholeParameters:
    """The camera of the photo as ``photo_texture`` reduces it, so that the picture fills its image plane in 3D."""
    height, width = pinhole.intrinsics.height, pinhole.intrinsics.width
    assert height is not None and width is not None
    shrink: float = min(1.0, MAX_TEXTURE_SIDE / max(height, width))
    return replace(pinhole, intrinsics=rescale_intri(pinhole.intrinsics, target_width=round(width * shrink), target_height=round(height * shrink)))


def log_multiview_depth(entity_path: Path, depth: Float32[np.ndarray, "h w"]) -> None:
    """Log one view's photo-sized depth as a picture of ``MAX_DEPTH_SIDE``, in half precision."""
    v, u, _ = sample_grid(depth.shape[0], depth.shape[1], MAX_DEPTH_SIDE)
    log_depth_map(entity_path, depth[v, u], half_precision=True)


def log_multiview_pictures(camera_path: Path, mv_pred: MultiviewPred, keep: UInt8[np.ndarray, "h w"]) -> None:
    """Log one view's camera, photo, depth, and the mask (0 or 255) of the pixels kept for geometry."""
    log_pinhole(picture_pinhole(mv_pred.pinhole_param), cam_log_path=camera_path, image_plane_distance=0.05, static=True)
    v, u, _ = sample_grid(keep.shape[0], keep.shape[1], MAX_DEPTH_SIDE)
    rr.log(f"{camera_path}/pinhole/image", rr.Image(photo_texture(mv_pred.rgb_image)).compress(jpeg_quality=90), static=True)
    rr.log(f"{camera_path}/pinhole/confidence", rr.Image(keep[v, u], color_model=rr.ColorModel.L), static=True)
    log_multiview_depth(camera_path / "pinhole" / "depth", mv_pred.depth_map)
    log_multiview_depth(camera_path / "pinhole" / "filtered_depth", np.where(keep > 0, mv_pred.depth_map, np.float32(0.0)))


def log_multiview_scene(
    parent_log_path: Path,
    mv_preds: list[MultiviewPred],
    keep: list[UInt8[np.ndarray, "h w"]],
    *,
    point_budget: int,
    pictures: bool,
    depths: list[Float32[np.ndarray, "h w"]] | None = None,
) -> None:
    """Log every camera of a multi-view prediction with its part of the scene as points in the photo's colours.

    The points are logged and not left to the viewer: it would unproject every pixel of the photo-sized depth maps (16 million
    for 8 photos of 1920 x 1080), of which the model predicted a tenth, and colour them by depth.

    Args:
        parent_log_path: Root entity of the scene.
        mv_preds: One prediction per photo.
        keep: Mask (0 or 255) of the pixels of each view that may give a point.
        point_budget: About this many points in total, evenly spread over the kept pixels of all views.
        pictures: Also log each view's photo, depth and mask.
        depths: Depth of the points, one per photo; None takes the predicted depth.
    """
    step: float = max(1.0, float(np.sqrt(sum(np.count_nonzero(mask) for mask in keep) / point_budget)))
    for mv_pred, mask, depth in zip(mv_preds, keep, depths or [mv_pred.depth_map for mv_pred in mv_preds], strict=True):
        camera_path: Path = parent_log_path / mv_pred.cam_name
        if pictures:
            log_multiview_pictures(camera_path, mv_pred, mask)
        else:
            log_pinhole(mv_pred.pinhole_param, cam_log_path=camera_path, image_plane_distance=0.05, static=True)
        K_33 = np.asarray(mv_pred.pinhole_param.intrinsics.k_matrix, dtype=np.float32)
        surface: Bool[np.ndarray, "h w"] = (mask > 0) & np.isfinite(depth) & (depth > 0.0)
        cloud: rr.Points3D = surface_cloud(depth, K_33, mv_pred.rgb_image, surface, max_side=max(1, round(max(depth.shape) / step)), radius=0.75)
        rr.log(f"{camera_path}/points", cloud, static=True)


def surface_mesh(
    depth: Float32[np.ndarray, "h w"],
    K_33: Float32[np.ndarray, "3 3"],
    rgb_hw3: UInt8[np.ndarray, "h w 3"],
    keep: Bool[np.ndarray, "h w"],
    across_gaps: bool = False,
    scale: float = 1.0,
) -> rr.Mesh3D | None:
    """The surface of a depth map as a triangle mesh with the photo on it; None when no triangle has depth.

    A mesh and not a point cloud, for the viewer's sake: Rerun 0.46 copies every ``Points3D`` to the GPU again on each
    frame (1.4 million points: 35 frames per second on an M4) but uploads a mesh once (the same surface: 154).

    Args:
        depth: Depth map.
        K_33: Camera in pixels.
        rgb_hw3: Photo of the same size.
        keep: The pixels that may carry the surface (:func:`surface_mask`).
        across_gaps: Join vertices also across a pixel that is not kept, as for a mask without an edge threshold.
        scale: Factor on the vertex positions.
    """
    height, width = depth.shape
    grid_v, grid_u, step = sample_grid(height, width, MAX_MESH_SIDE)
    kept: Bool[np.ndarray, "sh sw"] = keep[grid_v, grid_u]
    index: Int64[np.ndarray, "sh sw"] = np.cumsum(kept).reshape(kept.shape) - 1
    index[~kept] = -1
    top_left, top_right = index[:-1, :-1], index[:-1, 1:]
    bottom_left, bottom_right = index[1:, :-1], index[1:, 1:]
    triangles: Int64[np.ndarray, "t 3"] = np.concatenate(
        [
            np.stack([top_left, bottom_left, top_right], axis=-1).reshape(-1, 3),
            np.stack([top_right, bottom_left, bottom_right], axis=-1).reshape(-1, 3),
        ]
    )
    drawn: Bool[np.ndarray, "t"] = (triangles >= 0).all(axis=1)
    if not across_gaps:
        # An edge can also run between the vertices: no triangle may lie across a pixel that was cut.
        reach: int = int(np.ceil(step)) + 1
        cut: UInt8[np.ndarray, "h w"] = np.asarray(cv2.dilate((~keep).astype(np.uint8), np.ones((reach, reach), np.uint8), anchor=(0, 0)), dtype=np.uint8)
        drawn &= np.tile(cut[grid_v, grid_u][:-1, :-1].reshape(-1) == 0, 2)
    triangles = triangles[drawn]
    if len(triangles) == 0:
        return None
    v, u = grid_v[kept], grid_u[kept]
    z: Float32[np.ndarray, "n"] = depth[v, u] * np.float32(scale)
    return rr.Mesh3D(
        vertex_positions=unproject(u, v, z, K_33),
        vertex_texcoords=np.stack([(u + 0.5) / width, (v + 0.5) / height], axis=-1).astype(np.float32),
        triangle_indices=triangles.astype(np.uint32),
        albedo_texture=photo_texture(rgb_hw3),
    )


@dataclass(frozen=True, slots=True)
class SceneExtent:
    """How much room one model's scene takes. Lengths are in median depths, so that models with other units compare."""

    median: float
    """Median depth, in the model's own units."""
    left: float
    """Left end of the scene (2nd percentile of x)."""
    right: float
    """Right end of the scene (98th percentile of x)."""
    height: float
    """Height of the photo at the median depth."""


def scene_extent(depth: Float32[np.ndarray, "h w"], K_33: Float32[np.ndarray, "3 3"]) -> SceneExtent:
    """Measure one model's scene; a depth map without any surface counts as one flat plane at depth 1."""
    surface: Bool[np.ndarray, "h w"] = np.isfinite(depth) & (depth > 0.0)
    flat: Float32[np.ndarray, "h w"] = depth if surface.any() else np.ones_like(depth)
    if not surface.any():
        surface = np.ones_like(surface)
    median: float = float(np.median(flat[surface]))
    rays_x: Float32[np.ndarray, "w"] = (np.arange(depth.shape[1], dtype=np.float32) - K_33[0, 2]) / K_33[0, 0]
    x: Float32[np.ndarray, "n"] = np.broadcast_to(rays_x, depth.shape)[surface] * flat[surface]
    left, right = np.percentile(x, (2.0, 98.0))
    return SceneExtent(median=median, left=float(left) / median, right=float(right) / median, height=depth.shape[0] / float(K_33[1, 1]))


def side_by_side_offset(left: SceneExtent, right: SceneExtent) -> float:
    """Distance between the origins of two scenes that stand next to each other without overlap, in median depths."""
    return left.right - right.left + COMPARE_GAP


COMPARE_SLOTS: tuple[Path, Path] = (Path("left"), Path("right"))
"""Root entities of the two models of a comparison. They do not name the model: the next run replaces what the last one logged."""


def create_compare_depth_blueprint(names: tuple[str, str], extent: SceneExtent, with_normals: bool) -> rrb.Blueprint:
    """Two models side by side: 3D above, pictures below.

    The viewer cannot link the cameras of two views. So the first two tabs (surfaces, points) show both scenes in one
    view, the right model beside the left one, and one camera moves both; the third has a view for each model, with equal
    start viewpoints.

    Args:
        names: What to call the left and the right model.
        extent: Scene of the model that is ready first. The other one sees the same photo, so it needs about the same room.
        with_normals: Whether at least one model will log normals.
    """

    def pictures(name: str, entity: str) -> rrb.Horizontal:
        views: list[rrb.Spatial2DView] = [
            rrb.Spatial2DView(origin=f"{slot}/{entity}", name=f"{model} {name}") for slot, model in zip(COMPARE_SLOTS, names, strict=True)
        ]
        return rrb.Horizontal(*views, name=name)

    # Near enough that the scene fills the view: its height, or the width of both models in a view twice as wide as high.
    offset: float = side_by_side_offset(extent, extent)
    distance: float = max(1.1 * extent.height, offset)
    eye: rrb.EyeControls3D = rrb.EyeControls3D(
        position=(offset / 2.0, -0.25 * distance, 1.0 - distance), look_target=(offset / 2.0, 0.0, 1.0), eye_up=(0.0, -1.0, 0.0)
    )
    surface, points = (
        rrb.Spatial3DView(
            origin="/", contents=[f"/{slot}/{entity}" for slot in COMPARE_SLOTS], name=title, eye_controls=eye
        )
        for title, entity in ((f"3D surface: {names[0]} | {names[1]}", "surface"), ("3D points", "points"))
    )
    apart: rrb.Horizontal = rrb.Horizontal(
        *[
            rrb.Spatial3DView(
                origin=f"{slot}",
                contents=[f"/{slot}/surface", f"/{slot}/camera/pinhole"],
                name=f"3D {model}",
                eye_controls=start_eye(1.0),
            )
            for slot, model in zip(COMPARE_SLOTS, names, strict=True)
        ],
        name="3D separate",
    )
    picture_tabs: list[rrb.Horizontal | rrb.Spatial2DView] = [pictures("depth", "camera/pinhole/depth")]
    if with_normals:
        picture_tabs.append(pictures("normals", "camera/pinhole/normals"))
    picture_tabs.append(rrb.Spatial2DView(origin="/photo", name="photo"))
    return rrb.Blueprint(
        rrb.Vertical(rrb.Tabs(surface, points, apart, active_tab=0), rrb.Tabs(*picture_tabs, active_tab=0), row_shares=[2, 1]),
        collapse_panels=True,
    )


def start_comparison(rgb_hw3: UInt8[np.ndarray, "h w 3"]) -> None:
    """Show the photo, and hide what an earlier comparison logged, so that a new photo never stands beside an old result.

    A comparison logs no JPEG: Rerun 0.46 takes the JPEGs of one entity for a video, so it still draws a cleared one, and fails
    when the next one has another size.
    """
    rr.log("/", rr.ViewCoordinates.RDF, static=True)
    rr.log("/photo", rr.Image(photo_texture(rgb_hw3)), static=True)
    for slot in COMPARE_SLOTS:
        for entity in ("surface", "points", "camera/pinhole/depth", "camera/pinhole/normals"):
            rr.log(f"{slot}/{entity}", rr.Clear(recursive=False), static=True)
        # Rerun 0.46 still draws a cleared static camera, so it shrinks to nothing instead.
        rr.log(f"{slot}/camera/pinhole", rr.Pinhole.from_fields(image_plane_distance=0.0), static=True)


def log_compare_pred(
    slot: Path,
    depth: Float32[np.ndarray, "h w"],
    K_33: Float32[np.ndarray, "3 3"],
    rgb_hw3: UInt8[np.ndarray, "h w 3"],
    edge_threshold: float | None,
    extent: SceneExtent,
) -> None:
    """Log one model of a comparison under its slot, at median depth 1 (matches ``create_compare_depth_blueprint``)."""
    pinhole_path: Path = slot / "camera" / "pinhole"
    height, width, _ = rgb_hw3.shape
    rr.log(
        f"{pinhole_path}",
        rr.Pinhole(image_from_camera=K_33, width=width, height=height, camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=0.1),
        static=True,
    )
    keep: Bool[np.ndarray, "h w"] = surface_mask(depth, edge_threshold)
    scale: float = 1.0 / extent.median
    mesh: rr.Mesh3D | None = surface_mesh(depth, K_33, rgb_hw3, keep, across_gaps=edge_threshold is None, scale=scale)
    if mesh is not None:
        rr.log(f"{slot}/surface", mesh, static=True)
        # Half as wide again as the gap between neighbours, so that a wall seen from its front looks closed.
        rr.log(f"{slot}/points", surface_cloud(depth, K_33, rgb_hw3, keep, max_side=MAX_POINTS_SIDE, radius=0.75, scale=scale), static=True)
    log_depth_map(pinhole_path / "depth", depth, half_precision=True)


def log_compare_normals(slot: Path, normal_pred: SurfaceNormalPrediction) -> None:
    """Log one model's normals under its slot, as colours."""
    rr.log(f"{slot}/camera/pinhole/normals", rr.Image(normals_to_rgb(normal_pred.normal_hw3)), static=True)


def log_metric_pred(
    parent_log_path: Path,
    metric_pred: MetricDepthPrediction,
    rgb_hw3: UInt8[np.ndarray, "h w 3"],
    remove_flying_pixels: bool = True,
    jpeg_quality: int = 90,
    depth_edge_threshold: float = 1.1,
) -> None:
    cam_log_path: Path = parent_log_path / "camera"
    pinhole_path: Path = cam_log_path / "pinhole"

    # assume camera is at the origin
    cam_T_world_44: Float64[np.ndarray, "4 4"] = np.eye(4)

    rr.log(
        f"{cam_log_path}",
        rr.Transform3D(
            translation=cam_T_world_44[:3, 3],
            mat3x3=cam_T_world_44[:3, :3],
            relation=rr.TransformRelation.ChildFromParent,
        ),
    )
    rr.log(
        f"{pinhole_path}",
        rr.Pinhole(
            image_from_camera=metric_pred.K_33,
            width=rgb_hw3.shape[1],
            height=rgb_hw3.shape[0],
            camera_xyz=rr.ViewCoordinates.RDF,
        ),
    )
    rr.log(f"{pinhole_path}/image", rr.Image(rgb_hw3).compress(jpeg_quality=jpeg_quality))

    depth_hw: Float32[np.ndarray, "h w"] = metric_pred.depth_meters
    if remove_flying_pixels:
        edges_mask: Bool[np.ndarray, "h w"] = depth_edges_mask(depth_hw, threshold=depth_edge_threshold)
        depth_hw = np.asarray(depth_hw * ~edges_mask, dtype=np.float32)

    rr.log(f"{pinhole_path}/depth", rr.DepthImage(depth_hw, meter=1.0))

    # removes outliers from disparity (sometimes we can get weirdly large values)
    clipped_disparity: Float32[np.ndarray, "h w"] = depth_to_disparity(
        depth_hw, focal_length=int(metric_pred.K_33[0, 0]), baseline=1000.0
    )

    # log to cam_log_path to avoid backprojecting disparity
    rr.log(f"{cam_log_path}/disparity", rr.DepthImage(clipped_disparity))

    depth_1hw: Float32[np.ndarray, "1 h w"] = rearrange(depth_hw, "h w -> 1 h w")
    pts_3d: Float32[np.ndarray, "h w 3"] = depth_to_points(depth_1hw, metric_pred.K_33)

    rr.log(
        f"{parent_log_path}/point_cloud",
        rr.Points3D(
            positions=pts_3d.reshape(-1, 3),
            colors=rgb_hw3.reshape(-1, 3),
        ),
    )


def log_normal_pred(
    parent_log_path: Path,
    normal_pred: SurfaceNormalPrediction,
    rgb_hw3: UInt8[np.ndarray, "h w 3"],
    K_33: Float32[np.ndarray, "3 3"] | None = None,
    jpeg_quality: int = 90,
) -> None:
    """Log surface normal prediction to Rerun.

    Args:
        parent_log_path: Root entity path for logging.
        normal_pred: Surface normal prediction to log.
        rgb_hw3: Input RGB image.
        K_33: Camera intrinsics. When provided, logs the real pinhole.
            When None, falls back to an estimated pinhole using max(h, w) as focal length.
        jpeg_quality: JPEG compression quality for images.
    """
    cam_log_path: Path = parent_log_path / "camera"
    pinhole_path: Path = cam_log_path / "pinhole"

    h: int
    w: int
    h, w, _ = rgb_hw3.shape

    if K_33 is not None:
        rr.log(
            f"{pinhole_path}",
            rr.Pinhole(
                image_from_camera=K_33,
                width=w,
                height=h,
                camera_xyz=rr.ViewCoordinates.RDF,
            ),
        )
    else:
        rr.log(
            f"{pinhole_path}",
            rr.Pinhole(
                focal_length=max(h, w),
                width=w,
                height=h,
                camera_xyz=rr.ViewCoordinates.RDF,
            ),
        )
    rr.log(f"{pinhole_path}/image", rr.Image(rgb_hw3).compress(jpeg_quality=jpeg_quality))

    rr.log(f"{pinhole_path}/normals", rr.Image(normals_to_rgb(normal_pred.normal_hw3)).compress(jpeg_quality=jpeg_quality))

    confidence_hw1: Float32[np.ndarray, "h w 1"] = normal_pred.confidence_hw1
    rr.log(f"{pinhole_path}/confidence", rr.Image((confidence_hw1 * 255).astype(np.uint8)))


def create_stereo_depth_blueprint(parent_log_path: Path) -> rrb.Blueprint:
    """3D rig + cloud beside the stereo pair, metric depth, and disparity (matches ``log_stereo_pred``)."""
    left_path: Path = parent_log_path / "rig_00" / "cam_00"
    right_path: Path = parent_log_path / "rig_00" / "cam_01"
    return rrb.Blueprint(
        rrb.Horizontal(
            # Images stay in the 3D view so each frustum shows its picture (exoego convention); disparity is 2D-only.
            rrb.Spatial3DView(origin=f"{parent_log_path}", contents=["$origin/**", f"- {left_path}/disparity"]),
            rrb.Vertical(
                rrb.Horizontal(rrb.Spatial2DView(origin=f"{left_path}/pinhole/image", name="left"), rrb.Spatial2DView(origin=f"{right_path}/pinhole/image", name="right")),
                rrb.Spatial2DView(origin=f"{left_path}/pinhole/depth", name="depth (m)"),
                rrb.Spatial2DView(origin=f"{left_path}/disparity", name="disparity (px)"),
            ),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )


def log_stereo_pred(
    parent_log_path: Path,
    stereo_pred: StereoDepthPrediction,
    left_rgb: UInt8[np.ndarray, "h w 3"],
    right_rgb: UInt8[np.ndarray, "h w 3"],
    max_depth_m: float = 20.0,
    remove_flying_pixels: bool = True,
    depth_edge_threshold: float = 0.5,
    jpeg_quality: int = 90,
) -> None:
    """Log a calibrated stereo prediction as an exoego:v2 rig.

    ``rig_00/cam_00`` is the left (reference) camera, ``cam_01`` the right one at ``+baseline`` along x. Metric depth goes
    under the left pinhole (``cam_00/pinhole/depth``) so the viewer backprojects it; disparity is logged beside the pinhole
    (``cam_00/disparity``) so it is not. Depth beyond ``max_depth_m`` is dropped: sub-pixel disparities explode to kilometres.

    Args:
        parent_log_path: World entity path; the rig is logged at ``<parent>/rig_00``.
        stereo_pred: Prediction with ``K_33``, ``baseline_m``, and ``depth_meters`` filled.
        left_rgb: Left image, ``UInt8[ndarray, "h w 3"]``.
        right_rgb: Right image, ``UInt8[ndarray, "h w 3"]``.
        max_depth_m: Depth cut-off for the logged depth image.
        remove_flying_pixels: Zero depth on depth edges so the backprojected cloud has no streaks between surfaces.
        depth_edge_threshold: Depth-gradient magnitude (metres per pixel) above which a pixel counts as an edge.
        jpeg_quality: JPEG quality for the two images.
    """
    from simplecv.rerun_rig_logger import log_rig_static
    from simplecv.rig import Rig, stereo_rig_calibration

    height: int = left_rgb.shape[0]
    width: int = left_rgb.shape[1]
    rig: Rig = Rig(index=0, calibration=stereo_rig_calibration(stereo_pred.K_33, stereo_pred.baseline_m, width, height), image_plane_distance=0.5)
    rr.log(f"{parent_log_path}", rr.ViewCoordinates.RDF, static=True)
    log_rig_static(rig, world_path=str(parent_log_path))
    left_path: Path = parent_log_path / "rig_00" / "cam_00"
    right_path: Path = parent_log_path / "rig_00" / "cam_01"
    rr.log(f"{left_path}/pinhole/image", rr.Image(left_rgb).compress(jpeg_quality=jpeg_quality), static=True)
    rr.log(f"{right_path}/pinhole/image", rr.Image(right_rgb).compress(jpeg_quality=jpeg_quality), static=True)
    depth_hw: Float32[np.ndarray, "h w"] = np.where(stereo_pred.depth_meters > max_depth_m, 0.0, stereo_pred.depth_meters).astype(np.float32)
    if remove_flying_pixels:
        edges_hw: Bool[np.ndarray, "h w"] = depth_edges_mask(depth_hw, threshold=depth_edge_threshold)
        depth_hw = np.asarray(depth_hw * ~edges_hw, dtype=np.float32)
    rr.log(f"{left_path}/pinhole/depth", rr.DepthImage(depth_hw, meter=1.0, depth_range=(0.0, max_depth_m)), static=True)
    rr.log(f"{left_path}/disparity", rr.DepthImage(stereo_pred.disparity), static=True)
