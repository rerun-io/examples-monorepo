"""GSI RoboCap-10k hands: the ``soma_x`` source read from the ``pose`` layer, GSI's MANO parameters in somafit's convention.

GSI ships no hand vertices in RoboCap-10k, only MANO parameters and the 21 joints they produce. Measured on ten
episodes, MANO with these rules lands on GSI's ``keypoints3d`` within 0.0004 mm on every frame:

- ``global_orient`` is one 3x3 rotation matrix and ``hand_pose`` fifteen, row-major; full pose, no PCA, no mean hand.
- ``transl`` is the wrist joint's position in the rig frame, not MANO's translation (that reading is 95 mm off).
- The left hand uses simplecv's ``fix_left_shapedirs`` and mirrors its finger rotations (M R M, M = diag(-1, 1, 1)),
  not its root: the DAS-Ego convention (``dataforge.das_ego.pose``).
- The fingertips are MANO vertices ``GSI_TIPS``, not simplecv's.

The reader poses nothing: it hands somafit the rotation matrices as GSI ships them (``somafit.mano`` states the
convention) and somafit poses MANO on the device.
"""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import rerun.chunk as rrc
from jaxtyping import Bool, Float32, Float64, Int64
from numpy import ndarray
from simplecv.data.skeleton.coco_133 import LEFT_HAND_IDX, RIGHT_HAND_IDX

from dataforge import hands, schema, soma_x

MIRROR_SIGNS: Float32[ndarray, "3 3"] = np.array([[1, -1, -1], [-1, 1, 1], [-1, 1, 1]], dtype=np.float32)
"""M R M with M = diag(-1, 1, 1), elementwise and exact: mirrors a left hand's finger rotations into the right-hand frame
MANO_LEFT expects."""
GSI_TIPS: tuple[int, ...] = (744, 320, 443, 554, 671)
"""MANO vertices GSI uses as the thumb, index, middle, ring and pinky tips."""
FIX_LEFT_SHAPEDIRS: bool = True
"""GSI's left hands are posed with simplecv's ``fix_left_shapedirs`` (the right side ignores it)."""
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


def mano_rotations(side: str, world_R_wrist: Float64[ndarray, "n 3 3"], hand_pose: Float64[ndarray, "n 15 3 3"]) -> Float32[ndarray, "n 16 3 3"]:
    """somafit's 16 MANO rotations: the world wrist rotation, then GSI's finger rotations (a left hand's mirrored)."""
    rotations: Float32[ndarray, "n 16 3 3"] = np.empty((len(hand_pose), 16, 3, 3), dtype=np.float32)
    rotations[:, 0] = world_R_wrist
    rotations[:, 1:] = hand_pose * MIRROR_SIGNS if side == "left" else hand_pose
    return rotations


def fixed(table: pa.Table, column: str, width: int, source: Path) -> Float64[ndarray, "t w"]:
    """A list column (a component batch of one instance, or a flat list) as rows of float64, NaN where a row is null or empty.

    Arrow throughout: one row's values per cell through ``to_pylist`` held the GIL for ~5 s per 100 episodes.

    Raises:
        ValueError: A row holds values, but not ``width`` of them: a changed or damaged column, not a missing hand.
    """
    values: pa.Array = table.column(column).combine_chunks()
    rows: int = len(values)
    counts: Int64[ndarray, "t"] = np.ones(rows, dtype=np.int64)  # elements of each row at the current list level
    while pa.types.is_list(values.type) or pa.types.is_large_list(values.type) or pa.types.is_fixed_size_list(values.type):
        lengths: Int64[ndarray, "e"] = pc.call_function("list_value_length", [values]).fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
        counts = np.bincount(np.repeat(np.arange(rows), counts), weights=lengths, minlength=rows).astype(np.int64)
        values = pc.call_function("list_flatten", [values])  # drops null lists, whose length counted 0
    bad: Bool[ndarray, "t"] = (counts != 0) & (counts != width)
    if bad.any():
        row: int = int(np.argmax(bad))
        raise ValueError(f"{source}: {column} holds {counts[row]} values on frame {table.column(schema.FRAME_INDEX)[row]}, not {width}")
    out: Float64[ndarray, "t w"] = np.full((rows, width), np.nan)
    out[counts == width] = values.to_numpy(zero_copy_only=False).astype(np.float64).reshape(-1, width)
    return out


def read_hands(pose_rrd: Path) -> list[soma_x.SourceHand]:
    """Both hands of one segment's ``pose`` layer as MANO parameters in the world frame, through each frame's wrist pose.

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
        usable: Bool[ndarray, "t"] = mano.column(f"{path}:is_usable").combine_chunks().flatten().to_numpy(zero_copy_only=False).astype(bool)
        wrist_path: str = schema.hand_wrist_path(side)
        world_R_wrist: Float64[ndarray, "t 3 3"] = fixed(wrist_table, f"{wrist_path}:Transform3D:mat3x3", 9, pose_rrd).reshape(-1, 3, 3).transpose(0, 2, 1)
        world_wrist: Float64[ndarray, "t 3"] = fixed(wrist_table, f"{wrist_path}:Transform3D:translation", 3, pose_rrd)
        present: Bool[ndarray, "t"] = usable & np.isfinite(np.concatenate([*record.values(), world_R_wrist.reshape(-1, 9), world_wrist], axis=1)).all(
            axis=1
        )
        rows: Int64[ndarray, "k"] = np.flatnonzero(present)
        betas: Float32[ndarray, "10"] = np.median(record["betas"][rows], axis=0).astype(np.float32) if len(rows) else np.zeros(10, dtype=np.float32)
        # The root rotation turns the hand about its wrist joint and the finger correctives ignore it, so MANO posed with the
        # world wrist pose (world_R_rig · global_orient, at the world wrist) is the rig-frame hand moved to the world.

        result.append(
            soma_x.SourceHand(
                side=side,
                times_ns=np.asarray(mano.column(schema.TIMELINE).cast(pa.int64())),
                frame_indices=frames,
                present=present,
                betas=betas,
                rotations=mano_rotations(side, world_R_wrist[rows], record["hand_pose"][rows].reshape(-1, 15, 3, 3)),
                wrist=world_wrist[rows].astype(np.float32),
                keypoints=coco[rows][:, LEFT_HAND_IDX if side == "left" else RIGHT_HAND_IDX].astype(np.float32),
                source=soma_x.HandSource(
                    model=SOURCE_MODEL, encoding=SOURCE_ENCODING, temporal={name: values.astype(np.float32) for name, values in record.items()}
                ),
                fix_left_shapedirs=FIX_LEFT_SHAPEDIRS,
            )
        )
    return result
