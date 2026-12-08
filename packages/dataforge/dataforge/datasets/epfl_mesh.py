"""Bounded EPFL hand FK (MANO), preserving origin-pivot translations and per-row shapes."""

from itertools import groupby
from pathlib import Path

import numpy as np
import rerun as rr
import simplecv
from jaxtyping import Float32, Int64, UInt32
from numpy import ndarray
from scipy.spatial.transform import Rotation
from simplecv.ops.mano.mano_np import MANOLayerNP

from dataforge import hands, meshes, schema
from dataforge.datasets.epfl_source import Fit, FitSpec, PoseRow


def corrected_translation(fits: list[Fit], root: Float32[ndarray, "3"]) -> Float32[ndarray, "n 3"]:
    """Convert shipped origin-pivot Th to the simplecv root-joint pivot."""
    rotation = Rotation.from_rotvec(np.stack([fit.parameters.Rh for fit in fits])).as_matrix()
    return (np.stack([fit.parameters.Th for fit in fits]) + np.einsum("bij,j->bi", rotation - np.eye(3), root)).astype(np.float32)


class MeshWriter:
    """Cache one MANO model per side; rebuild on shape changes, never collapse betas."""

    def __init__(self) -> None:
        self.mano: dict[str, MANOLayerNP] = {}
        self.betas: dict[str, Float32[ndarray, "10"]] = {}
        self.topology: dict[str, UInt32[ndarray, "f 3"]] = {}
        for side in hands.HAND_SIDES:
            asset: Path = Path(simplecv.__file__).parent / "data" / f"MANO_{side.name.upper()}.pkl"
            if not asset.is_file():
                raise FileNotFoundError(f"EPFL hand_mesh requires MANO model {asset}")

    def hand_model(self, side: hands.Side, shapes: Float32[ndarray, "10"]) -> MANOLayerNP:
        """Load only shipped MANO assets; do not trigger simplecv's downloader."""
        if side not in self.mano or not np.array_equal(self.betas[side], shapes):
            self.mano[side] = MANOLayerNP(side=side, betas=shapes, use_pca=False)
            self.betas[side] = shapes.copy()
        return self.mano[side]

    def faces(self, side: hands.Side) -> UInt32[ndarray, "f 3"]:
        """Triangle list of one side's model; shape-independent, so it is loaded once from a zero-shape model."""
        if side not in self.topology:
            self.topology[side] = np.asarray(MANOLayerNP(side=side, betas=np.zeros(10, dtype=np.float32), use_pca=False).f, dtype=np.uint32)
        return self.topology[side]

    def start(self, recording: rr.RecordingStream, specs: tuple[FitSpec, ...]) -> None:
        """Log each hand mesh's static albedo once."""
        for spec in specs:
            side: hands.Side = hand_side(spec)
            meshes.log_mesh_static(recording, schema.hand_mesh_path(side), albedo_factor=hands.HAND_ALBEDO[side])

    def write(
        self,
        recording: rr.RecordingStream,
        rows: list[PoseRow],
        times: Int64[ndarray, "n"],
        frames: Int64[ndarray, "n"],
        *,
        specs: tuple[FitSpec, ...],
    ) -> None:
        """Evaluate contiguous equal-shape runs; rejected mesh rows are empty."""
        for spec in specs:
            side: hands.Side = hand_side(spec)
            fits: list[Fit] = [getattr(row, spec.name) for row in rows]
            start: int = 0
            for _, run in groupby(fits, key=lambda fit: fit.parameters.shapes.tobytes()):
                group: list[Fit] = list(run)
                stop: int = start + len(group)
                valid: list[bool] = [fit.accepted for fit in group]
                accepted: list[Fit] = [fit for fit in group if fit.accepted]
                # Empty rows carry no vertices, so their unused vertex dimension is zero.
                vertices: Float32[ndarray, "n v 3"] = np.empty((0, 0, 3), dtype=np.float32)
                if accepted:
                    pose: Float32[ndarray, "n p"] = np.stack([fit.parameters.poses for fit in accepted])
                    pose[:, :3] = np.stack([fit.parameters.Rh for fit in accepted])
                    mano: MANOLayerNP = self.hand_model(side, group[0].parameters.shapes)
                    vertices = mano(pose, corrected_translation(accepted, mano.root_trans.reshape(3)))[0]
                meshes.log_mesh_batch(
                    recording,
                    schema.hand_mesh_path(side),
                    times_ns=times[start:stop],
                    frame_indices=frames[start:stop],
                    vertices=vertices,
                    trusted=valid,
                    topology=self.faces(side),
                )
                start = stop


def hand_side(spec: FitSpec) -> hands.Side:
    """The hand a MANO fit belongs to; the body fit has no mesh (see its ``FITS`` entry).

    Raises:
        ValueError: If ``spec`` is the body fit.
    """
    if spec.name == "body":
        raise ValueError("EPFL logs no body mesh")
    return spec.name
