"""ARKitScenes layouts: the rig layout over the ARKit mesh and boxes, in portrait and landscape, and the pages of the layers
other packages stack on (CA-1M laser ground truth, PromptDA depth, gauss-surf splats).

The pages name entities a converted segment does not have until those layers are registered; their panes stay empty
until then (an override or a pane on a missing entity is inert).
"""

import rerun as rr
import rerun.blueprint as rrb
from arkitscenes_download import paths as contract
from simplecv.rerun_eye_controls import follow_eye_controls

from dataforge import blueprints, schema
from dataforge.datasets.arkitscenes_layers import CONFIDENCE, DEPTH_CAM, IMU, RIG, ULTRAWIDE, WIDE

CHASE: blueprints.ChaseEye = blueprints.ChaseEye("+z", distance_m=2.5, floor_m=-1.2)
"""ARKit worlds are z-up, with the origin where the session started. The floor (the 1st percentile of the ARKit mesh's
heights) lies 0.4-1.9 m below it in the 11 validation captures, median 1.2 m: an estimate, the release ships no floor."""
RUN_SOURCE: str = schema.rig_source(RIG)
"""The iPad's derived head trail (``trail_rigs``), which the chase eyes track."""
FOLLOW_EYE: rrb.EyeControls3D = follow_eye_controls((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), back_m=0.5, up_m=0.3, ahead_m=1.0)
"""The segment layouts' Now eye, in the iPad's level follow frame (x where the iPad looks, z up): a handheld scan mostly
turns in place, and a world-angle eye stayed on one wall while the iPad panned across the room. Close behind, because the
scan often stands by a wall: at 1.2 m the eye left the room (47115416 at 22 s) and saw the wall's splats from behind."""
PORTRAIT_SHARES: tuple[int, int] = blueprints.RIG_COLUMN_SHARES
"""3D column to camera grid for upright (tall) frames."""
LANDSCAPE_SHARES: tuple[int, int] = (1, 1)
"""A wider camera grid for landscape frames, which fill it with two rows of 4:3 panes."""
LASER: str = f"/{contract.LASER}"
"""CA-1M's laser ground truth (``packages/arkitscenes-download`` ca1m tool): its own aligned frame under ``/world/gt``."""
LASER_PINHOLE: str = f"/{contract.LASER_PINHOLE_WIDE}"
"""The laser-rendered depth's camera."""
PROMPTDA_DEPTH: str = f"/{contract.DEPTH_PROMPTDA}"
"""PromptDA's depth on the wide camera's grid (``packages/prompt-da``)."""
PROMPTDA_MESH: str = f"/{contract.PROMPTDA_MESH}"
"""The mesh fused from PromptDA's depth."""
SPLATS: str = f"{schema.WORLD}/pred/gauss_surf"
"""gauss-surf's Gaussian splats (``/world/pred/gauss_surf/splats``)."""
CARD_CHASE: blueprints.ChaseEye = blueprints.ChaseEye("+z", distance_m=1.5, floor_m=CHASE.floor_m)
"""The card's eye, closer than the segment layouts' CHASE: from 2.5 m it mostly stood outside the room, and the mesh's walls
hid the camera."""
CARD_FRUSTUM_M: float = 0.6
"""Image-plane distance of the wide camera's frustum in the card's 3D view, where the preview draws its video: Rerun's
default 0.1 m is a few pixels in a card pane."""
PREDICTIONS: str = f"{schema.WORLD}/pred"
"""Every method's output: hidden from the default layout, which shows the capture and its shipped ground truth."""


def wide_pane() -> rrb.Spatial2DView:
    """The wide video with the boxes projected over it."""
    return blueprints.camera_view("wide", RIG, WIDE, contents=[schema.video_path(RIG, WIDE), f"{schema.boxes3d_path()}/**"])


def ultrawide_pane() -> rrb.Spatial2DView:
    """The ultrawide video with the boxes projected over it."""
    return blueprints.camera_view("ultrawide", RIG, ULTRAWIDE, contents=[schema.video_path(RIG, ULTRAWIDE), f"{schema.boxes3d_path()}/**"])


def arkit_depth_pane() -> rrb.Spatial2DView:
    """ARKit's own depth (``cam_02``); the depth video reports its frame's 2D bounds, as a depth image does."""
    return blueprints.camera_view("depth ARKit", RIG, DEPTH_CAM, contents=[schema.depth_path(RIG, DEPTH_CAM)])


def confidence_pane() -> rrb.Spatial2DView:
    """ARKit's depth confidence (low / medium / high)."""
    return blueprints.camera_view("confidence", RIG, DEPTH_CAM, contents=[CONFIDENCE])


def layout(
    panes: list[rrb.Spatial2DView],
    *,
    portrait: bool | None,
    overview_exclude: tuple[str, ...] = (PREDICTIONS, LASER),
    now_exclude: tuple[str, ...] = (PREDICTIONS, LASER),
) -> rrb.Blueprint:
    """The rig layout (``blueprints.rig_blueprint``) with ``panes`` in the camera grid; the 3D views never draw the confidence
    planes, and the Overview leaves the depth cloud to the Now view. ``portrait=None`` lays out for either orientation
    (landscape column shares, depth panes bounded for both)."""
    return blueprints.rig_blueprint(
        panes,
        rig=RIG,
        run_source=RUN_SOURCE,
        chase=CHASE,
        plots=blueprints.imu_plots(RIG, IMU),
        overview_exclude=[schema.depth_path(RIG, DEPTH_CAM), CONFIDENCE, *overview_exclude],
        now_exclude=[CONFIDENCE, *now_exclude],
        column_shares=PORTRAIT_SHARES if portrait is True else LANDSCAPE_SHARES,
        follow_eye=FOLLOW_EYE,
    )


def capture_layout(*, portrait: bool | None) -> rrb.Blueprint:
    """The default: the mesh, boxes and trail in 3D beside wide, ultrawide, ARKit depth and confidence, over the IMU plots."""
    return layout([wide_pane(), ultrawide_pane(), arkit_depth_pane(), confidence_pane()], portrait=portrait)


def ca1m_layout(*, portrait: bool | None) -> rrb.Blueprint:
    """With CA-1M: the laser-aligned poses and depth (``/world/gt/laser``) in 3D, the laser depth beside ARKit's.

    The laser depth is a 512x384 ``EncodedDepthImage`` as Apple ships it (not orientation-baked): it reports its own 2D
    bounds, so its pane sets none."""
    laser_depth: rrb.Spatial2DView = rrb.Spatial2DView(name="depth GT (laser)", origin=LASER_PINHOLE, contents=[f"{LASER_PINHOLE}/depth"])
    return layout([wide_pane(), laser_depth, arkit_depth_pane(), ultrawide_pane()], portrait=portrait, overview_exclude=(PREDICTIONS,), now_exclude=(PREDICTIONS,))


def promptda_layout(*, portrait: bool | None) -> rrb.Blueprint:
    """With PromptDA: its depth beside ARKit's, and its fused mesh in 3D."""
    promptda_depth: rrb.Spatial2DView = blueprints.camera_view("depth PromptDA", RIG, WIDE, contents=[PROMPTDA_DEPTH])
    return layout(
        [wide_pane(), promptda_depth, arkit_depth_pane(), confidence_pane()],
        portrait=portrait,
        overview_exclude=(SPLATS, LASER, schema.env_mesh_path()),
        now_exclude=(SPLATS, LASER, PROMPTDA_DEPTH),
    )


def gauss_surf_layout(*, portrait: bool | None) -> rrb.Blueprint:
    """With gauss-surf: the splats in 3D instead of the ARKit mesh (a splat blocks the view from every side)."""
    return layout(
        [wide_pane(), ultrawide_pane()],
        portrait=portrait,
        overview_exclude=(PROMPTDA_MESH, PROMPTDA_DEPTH, LASER, schema.env_mesh_path()),
        now_exclude=(PROMPTDA_MESH, PROMPTDA_DEPTH, LASER, schema.env_mesh_path()),
    )


def card() -> rrb.Blueprint:
    """The segment-table card: the ARKit mesh, the trail and boxes beside the wide video.

    ``dataforge-preview`` copies the card's 3D content into every segment's preview layer, the mesh decimated to
    ``preview.MESH_TRIANGLES`` (the full mesh is tens of MB a capture and stays in the segment layouts). The card drops
    every method's output: the 3D ones under ``/world/pred`` (PromptDA's mesh, gauss-surf's splats), the 2D ones under each
    pinhole, and gauss-surf's rectified ultrawide (``pinhole_rect``), whose images made a preview 30 MB. The wide camera's
    frustum is drawn at CARD_FRUSTUM_M and seen from CARD_CHASE, so it and the preview video on it read at card size.
    """
    return blueprints.table_blueprint(
        2,
        rig=RIG,
        run_source=RUN_SOURCE,
        chase=CARD_CHASE,
        front_pane=blueprints.camera_view("wide", RIG, WIDE, contents=[schema.video_path(RIG, WIDE)]),
        depth_cameras=(DEPTH_CAM,),
        exclude=[
            CONFIDENCE,
            PREDICTIONS,
            LASER,
            *(f"{schema.pinhole_path(RIG, cam)}/pred" for cam in (WIDE, ULTRAWIDE, DEPTH_CAM)),
            f"{schema.cam_path(RIG, ULTRAWIDE)}/pinhole_rect",
        ],
        overrides={schema.pinhole_path(RIG, WIDE): rr.Pinhole.from_fields(image_plane_distance=CARD_FRUSTUM_M)},
    )
