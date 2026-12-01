"""GSI RoboCap-10k hands: GSI's MANO parameters posed again, and the ``soma_x`` source read from the ``pose`` layer.

GSI ships no hand vertices in RoboCap-10k, only MANO parameters and the 21 joints they produce. Measured on ten
episodes, MANO with these rules lands on GSI's ``keypoints3d`` within 0.0004 mm on every frame:

- ``global_orient`` is one 3x3 rotation matrix and ``hand_pose`` fifteen, row-major; full pose, no PCA, no mean hand.
- ``transl`` is the wrist joint's position in the rig frame, not MANO's translation (that reading is 95 mm off).
- The left hand uses simplecv's ``fix_left_shapedirs`` and mirrors its finger rotations (M R M, M = diag(-1, 1, 1)),
  not its root: the DAS-Ego convention (``dataforge.das_ego.pose``).
- The fingertips are MANO vertices ``GSI_TIPS``, not simplecv's.
"""

from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun.chunk as rrc
from jaxtyping import Bool, Float32, Float64, Int64
from numpy import ndarray
from scipy.spatial.transform import Rotation
from simplecv.data.skeleton.coco_133 import LEFT_HAND_IDX, RIGHT_HAND_IDX
from simplecv.ops.mano.mano_np import MANOLayerNP

from dataforge import hands, schema, soma_x

MIRROR_X: Float64[ndarray, "3 3"] = np.diag([-1.0, 1.0, 1.0])
"""Mirrors a left hand's finger rotations into the right-hand frame MANO_LEFT expects."""
GSI_TIPS: tuple[int, ...] = (744, 320, 443, 554, 671)
"""MANO vertices GSI uses as the thumb, index, middle, ring and pinky tips."""
SOURCE_MODEL: str = (
    "MANO, GSI RoboCap-10k convention: rotation matrices (row-major), full pose, flat hand mean; transl = wrist joint "
    "position; left: fix_left_shapedirs + finger rotations mirrored; tips = vertices 744, 320, 443, 554, 671; rig frame"
)
SOURCE_ENCODING: dict[str, str] = {
    "betas": "10 MANO shape coefficients, as shipped per frame",
    "global_orient": "3x3 rotation matrix, row-major, GSI rig frame (left_front, FLU)",
    "hand_pose": "15 3x3 rotation matrices, row-major, MANO joint order; a left hand's are mirrored",
    "transl": "metres: the wrist joint position in GSI's rig frame",
}


def pose_mano(
    side: str,
    betas: Float32[ndarray, "10"],
    global_orient: Float64[ndarray, "n 3 3"],
    hand_pose: Float64[ndarray, "n 15 3 3"],
    wrist: Float64[ndarray, "n 3"],
) -> tuple[Float32[ndarray, "n 778 3"], Float32[ndarray, "n 21 3"]]:
    """GSI's MANO hands of one side and shape, in GSI's frame: vertices, and the 21 joints in GSI's order."""
    fingers: Float64[ndarray, "n 15 3 3"] = MIRROR_X @ hand_pose @ MIRROR_X if side == "left" else hand_pose
    rotations: Float64[ndarray, "n 16 3 3"] = np.concatenate([global_orient[:, None], fingers], axis=1)
    pose: Float32[ndarray, "n 48"] = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 48).astype(np.float32)
    layer: MANOLayerNP = MANOLayerNP(side=side, betas=betas, use_pca=False, fix_left_shapedirs=True)  # type: ignore[arg-type]
    vertices, joints = layer(pose, np.zeros((len(pose), 3), dtype=np.float32))
    joints[:, [4, 8, 12, 16, 20]] = vertices[:, list(GSI_TIPS)]  # simplecv put its own tips there
    offset: Float32[ndarray, "n 1 3"] = (wrist.astype(np.float32) - joints[:, 0])[:, None]
    return vertices + offset, joints + offset


def fixed(table: pa.Table, column: str, width: int, source: Path) -> Float64[ndarray, "t w"]:
    """A list column (a component batch of one instance, or a flat list) as rows of float64, NaN where a row is null or empty.

    Raises:
        ValueError: A row holds values, but not ``width`` of them: a changed or damaged column, not a missing hand.
    """
    rows: list[Float64[ndarray, "w"]] = []
    for frame, cell in zip(table.column(schema.FRAME_INDEX).to_pylist(), table.column(column).to_pylist(), strict=True):
        values: Float64[ndarray, "n"] = np.asarray(cell if cell is not None else [], dtype=np.float64).reshape(-1)
        if values.size not in (0, width):
            raise ValueError(f"{source}: {column} holds {values.size} values on frame {frame}, not {width}")
        rows.append(values if values.size else np.full(width, np.nan))
    return np.stack(rows) if rows else np.zeros((0, width))


def read_hands(pose_rrd: Path) -> list[soma_x.SourceHand]:
    """Both hands of one segment's ``pose`` layer, posed in the world frame through each frame's wrist pose.

    The pose layer keeps GSI's MANO record in the rig frame and logs ``world_T_wrist`` (rotation world_R_rig · global_orient,
    translation the world wrist): MANO posed with that root pose is GSI's hand in the world.
    """
    store: rrc.ChunkStore = rrc.RrdReader(pose_rrd).stream().collect()
    keypoints_table: pa.Table = (
        store.reader(index=schema.FRAME_INDEX, contents=schema.coco133_xyz_path()).to_arrow_table().sort_by(schema.FRAME_INDEX)
    )
    coco: Float64[ndarray, "t 133 3"] = fixed(keypoints_table, f"{schema.coco133_xyz_path()}:Points3D:positions", 133 * 3, pose_rrd).reshape(-1, 133, 3)
    result: list[soma_x.SourceHand] = []
    for hand_side in hands.HAND_SIDES:
        side: hands.Side = hand_side.name
        mano: pa.Table = store.reader(index=schema.FRAME_INDEX, contents=schema.hand_mano_path(side)).to_arrow_table().sort_by(schema.FRAME_INDEX)
        wrist_table: pa.Table = (
            store.reader(index=schema.FRAME_INDEX, contents=schema.hand_wrist_path(side)).to_arrow_table().sort_by(schema.FRAME_INDEX)
        )
        frames: Int64[ndarray, "t"] = np.asarray(mano.column(schema.FRAME_INDEX).cast(pa.int64()))
        if not np.array_equal(frames, np.asarray(wrist_table.column(schema.FRAME_INDEX).cast(pa.int64()))) or len(frames) != len(coco):
            raise ValueError(f"{pose_rrd}: the {side} hand's MANO, wrist and keypoint rows differ")
        path: str = schema.hand_mano_path(side)
        record: dict[str, Float64[ndarray, "t w"]] = {
            name: fixed(mano, f"{path}:{name}", width, pose_rrd) for name, width in (("betas", 10), ("global_orient", 9), ("hand_pose", 135), ("transl", 3))
        }
        usable: Bool[ndarray, "t"] = np.array([bool(flag) for flag in mano.column(f"{path}:is_usable").combine_chunks().flatten().to_pylist()])
        wrist_path: str = schema.hand_wrist_path(side)
        world_R_wrist: Float64[ndarray, "t 3 3"] = fixed(wrist_table, f"{wrist_path}:Transform3D:mat3x3", 9, pose_rrd).reshape(-1, 3, 3).transpose(0, 2, 1)
        world_wrist: Float64[ndarray, "t 3"] = fixed(wrist_table, f"{wrist_path}:Transform3D:translation", 3, pose_rrd)
        present: Bool[ndarray, "t"] = usable & np.isfinite(np.concatenate([*record.values(), world_R_wrist.reshape(-1, 9), world_wrist], axis=1)).all(
            axis=1
        )
        rows: Int64[ndarray, "k"] = np.flatnonzero(present)
        betas: Float32[ndarray, "10"] = np.median(record["betas"][rows], axis=0).astype(np.float32) if len(rows) else np.zeros(10, dtype=np.float32)
        # The root rotation turns the hand about its wrist joint and the finger correctives ignore it, so posing MANO with the
        # world wrist pose (world_R_rig · global_orient, at the world wrist) gives the rig-frame hand moved to the world.
        vertices, joints = pose_mano(side, betas, world_R_wrist[rows], record["hand_pose"][rows].reshape(-1, 15, 3, 3), world_wrist[rows])

        result.append(
            soma_x.SourceHand(
                side=side,
                times_ns=np.asarray(mano.column(schema.TIMELINE).cast(pa.int64())),
                frame_indices=frames,
                present=present,
                betas=betas,
                vertices=vertices,
                joints=joints,
                keypoints=coco[rows][:, LEFT_HAND_IDX if side == "left" else RIGHT_HAND_IDX].astype(np.float32),
                source=soma_x.HandSource(
                    model=SOURCE_MODEL, encoding=SOURCE_ENCODING, temporal={name: values.astype(np.float32) for name, values in record.items()}
                ),
                fix_left_shapedirs=True,
            )
        )
    return result
