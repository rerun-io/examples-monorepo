"""AssemblyHands-X layer writers: the shipped SMPL-X parameters and keypoints, the display mesh, and the exo projections.

Every row sits at its release frame id on the parent's EXO clock (``SmplxLabels.frames``). The parent's ego videos, ego
poses and hand keypoints run on another clock that departs from it by up to 96 frames (docs/assemblyhands-x.md, Clocks),
so nothing here is projected into an ego view. An exo video that lost frames also shows a label some frames early (up to 12);
the rows are not corrected for it.
"""

from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.chunk as rrc
from jaxtyping import Bool, Float32
from numpy import ndarray
from simplecv.camera_parameters import BrownConradyDistortion
from simplecv.catalog_calibration import CatalogCameraCalibration, read_camera_models_from_store

from dataforge import hands, meshes, paths, projections, schema
from dataforge.datasets.assemblyhands_x_body import PosedBody
from dataforge.datasets.assemblyhands_x_source import FRAME_RATE, FRAME_STEP, LABEL_REPO, LABEL_REVISION, SmplxLabels
from dataforge.logging_toolkit import frame_index_column, time_column
from dataforge.smplx_body import V1_1_NEUTRAL
from dataforge.triangulation import calibrated_radius

PERSON: int = 0
"""The one labelled person: ``person_00``."""
SOMA_LAYER: str = "soma"
"""Our SOMA-X conversion, written by the GPU step (``dataforge-assemblyhands-x-soma``)."""
SOMA_PRED: str = "soma_x"
"""``pred`` name of the conversion: it changes the numbers, so it is no label (``schema.person_body_path``)."""
SOMA_LOD: str = "xlo"
"""Mesh level of the ``soma`` layer; the fit runs at ``low``."""
EXO_SERIALS: tuple[str, ...] = ("C10095", "C10115", "C10118", "C10119", "C10379", "C10390", "C10395", "C10404")
"""The parent's fixed cameras in rig order: ``rig_00`` to ``rig_07``, each ``cam_00``."""
SELDOM_OBSERVED: tuple[str, ...] = ("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_foot", "right_foot")
"""The leg joints of ``body_pose``, by their SMPL-X names."""
CLOCK: str = (
    f"frame_index is the release's frame id, a frame of the parent's {FRAME_RATE} fps exo videos (every {FRAME_STEP}nd one); video_time = frame_index / {FRAME_RATE}. "
    "An exo video that lost frames shows a label up to 12 frames early (docs/assemblyhands-x.md). The parent's ego videos, ego poses and hand_pose rows run on another clock"
)
"""``property:body_pose:clock``."""


def write_body_pose(recording: rr.RecordingStream, labels: SmplxLabels, posed: PosedBody) -> None:
    """The parameters as shipped (float32, bit for bit) and the COCO-133 keypoints of the posed model, at every label row."""
    recording.send_property(
        paths.BODY_POSE_LAYER,
        rr.AnyValues(
            source_repo=LABEL_REPO,
            source_revision=LABEL_REVISION,
            num_rows=len(labels.frames),
            first_frame=int(labels.frames[0]),
            last_frame=int(labels.frames[-1]),
            rate_hz=FRAME_RATE / FRAME_STEP,
            clock=CLOCK,
        ),
    )
    rr.log(
        schema.person_path(PERSON),
        rr.AnyValues(
            source=LABEL_REPO,
            fit_method="SMPL-X fitted per sequence to multi-view 2D detections (DWPose), AssemblyHands' 3D hands and person masks",
            gender="neutral",
            model=V1_1_NEUTRAL.path,
            seldom_observed_joints=pa.array(SELDOM_OBSERVED),
            lower_body="regularised, seldom observed: the release advises to mask these joints out",
            confidence="none shipped: a keypoint's 1.0 says only that the model places it",
        ),
        static=True,
        recording=recording,
    )
    path: str = schema.person_body_path(PERSON, "smplx")
    rr.log(
        path,
        rr.AnyValues(
            betas=labels.betas,
            gender="neutral",
            model="SMPL-X v1.1",
            flat_hand_mean=False,
            pose_layout="axis-angle per joint, SMPL-X order: global_orient 1, body_pose 21, left_hand_pose 15, right_hand_pose 15",
            translation_pivot="root joint (smplx transl)",
            unfitted="jaw, eyes and expression are zero: the release does not annotate the face",
        ),
        static=True,
        recording=recording,
    )
    rows: dict[str, Float32[ndarray, "t d"]] = {
        "global_orient": labels.global_orient,
        "body_pose": labels.body_pose.reshape(-1, 63),
        "left_hand_pose": labels.left_hand_pose.reshape(-1, 45),
        "right_hand_pose": labels.right_hand_pose.reshape(-1, 45),
        "transl": labels.transl,
    }
    rr.send_columns(
        path,
        indexes=[time_column(labels.times_ns), frame_index_column(labels.frames)],
        columns=rr.AnyValues.columns(
            **{name: pa.FixedSizeListArray.from_arrays(pa.array(values.reshape(-1)), values.shape[1]) for name, values in rows.items()}
        ),
        recording=recording,
    )
    hands.log_keypoints3d(
        recording,
        times_ns=labels.times_ns,
        frame_indices=labels.frames,
        positions=posed.coco133,
        confidence=None,
        path=schema.person_coco133_xyz_path(PERSON),
    )


def write_body_mesh(recording: rr.RecordingStream, labels: SmplxLabels, posed: PosedBody) -> None:
    """The posed SMPL-X mesh at ``posed.mesh_rows``."""
    recording.send_property(
        paths.BODY_MESH_LAYER, rr.AnyValues(model="SMPL-X v1.1 neutral", rate_hz=FRAME_RATE / FRAME_STEP / meshes.BODY_MESH_STRIDE, num_rows=len(posed.mesh_rows))
    )
    present: Bool[ndarray, "k"] = np.ones(len(posed.mesh_rows), dtype=bool)
    meshes.log_mesh_rows(
        recording,
        schema.person_body_path(PERSON, "mesh"),
        times_ns=labels.times_ns[posed.mesh_rows],
        frame_indices=labels.frames[posed.mesh_rows],
        vertices=posed.vertices,
        present=present,
        topology=posed.faces,
        albedo_factor=hands.BODY_ALBEDO,
    )


def exo_cameras(base: Path) -> list[projections.ProjectionCamera]:
    """The parent's 8 exo cameras in rig order, pose and full lens, read from its ``base`` file (float32, stored pixels).

    Raises:
        ValueError: A camera has no calibration, is not Brown-Conrady, or is not the serial its rig stands for.
    """
    nodes: list[str] = [schema.cam_path(rig, 0) for rig in range(len(EXO_SERIALS))]
    models: dict[str, CatalogCameraCalibration] = read_camera_models_from_store(rrc.RrdReader(base).store(), nodes, str(base))
    cameras: list[projections.ProjectionCamera] = []
    for node, serial in zip(nodes, EXO_SERIALS, strict=True):
        model: CatalogCameraCalibration = models[node]
        if model.node_name != serial:
            raise ValueError(f"{base}: {node} is camera {model.node_name}, expected {serial}")
        if model.distortion is None or model.distortion.model != "brown_conrady":
            raise ValueError(f"{base}: {node} ({serial}) has no brown_conrady lens: {model.distortion}")
        size: tuple[int, int] = (model.pinhole.intrinsics.width, model.pinhole.intrinsics.height)
        K: ndarray = np.asarray(model.pinhole.intrinsics.k_matrix, dtype=np.float64)
        cameras.append(
            projections.ProjectionCamera(
                pose=projections.StaticPose(np.asarray(model.pinhole.extrinsics.cam_T_world, dtype=np.float64)),
                lens=projections.BrownConradyLens(
                    K=K,
                    distortion=BrownConradyDistortion(*model.distortion.coefficients.tolist()),
                    size=size,
                    max_radius=calibrated_radius(K, model.distortion.coefficients, size),
                ),
            )
        )
    return cameras


def write_projections(recording: rr.RecordingStream, labels: SmplxLabels, posed: PosedBody, base: Path) -> None:
    """The keypoints through each exo camera's full lens model, read from the parent's ``base`` file."""
    hands.log_projections_property(recording, camera_model="brown_conrady", calibration_source="the parent's base layer")
    recording.send_property(paths.PROJECTIONS_LAYER, rr.AnyValues(cameras="exo only: the parent's ego views run on another clock"))
    projections.write_projections_layer(
        recording,
        [(schema.person_projection_path(rig, 0, PERSON), camera) for rig, camera in enumerate(exo_cameras(base))],
        posed.coco133,
        times_ns=labels.times_ns,
        frame_indices=labels.frames,
        confidence=None,  # 1 where the lens puts the point inside the image, 0 where it is NaN
    )
