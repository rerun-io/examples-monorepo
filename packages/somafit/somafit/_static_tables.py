"""One-time extraction of identity-independent tables (CPU & GPU layouts) from upstream SOMAHandLayer, as C-contiguous numpy
arrays the runtimes read (the GPU runtime copies them into its arena once). The tables come in three groups, each beside
its exporter: the transfers (``_transfer_tables``), the skinning (``_skin_tables``) and the solver (``_solver_tables``)."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
import torch
from jaxtyping import Float32, Int32, Int64, UInt32
from numpy import ndarray
from pxr import Usd
from soma.fitting.pose_inversion import PoseInversion
from soma.hand import SOMAHandLayer
from torch import Tensor

from somafit import _somafit_mojo
from somafit._skin_tables import SkinTables, skin_tables
from somafit._solver_tables import SolverTables, solver_tables
from somafit._table_layout import NUM_JOINTS
from somafit._transfer_tables import TransferTables, transfer_tables
from somafit.mano import ManoModel, Side

__all__ = ["FIT_LOD", "LOD", "NUM_JOINTS", "Lod", "TorchDevice", "CompiledDims", "StaticHandTables", "build_static_tables", "check_tables", "soma_layers"]

Lod = Literal["mid", "low", "xlo"]
"""A SOMA-X hand level of detail (2,859, 718 or 134 vertices)."""
TorchDevice = Literal["cpu", "cuda"]
"""Where py-soma-x builds its layers: the table export runs on the CPU, the upstream reference on CUDA."""

FIT_LOD: Final[Lod] = "mid"
"""The level the fit runs at (upstream's PoseInversion layer): the kernels are built for its 2,859 vertices."""
LOD: Final[Lod] = "xlo"
"""The level the fitted hand is posed at: 134 vertices."""


@dataclass(frozen=True, slots=True)
class StaticHandTables:
    """All identity-independent CPU or GPU tables for one hand side (left or right)."""

    faces: UInt32[ndarray, "f 3"]
    """XLO triangles."""
    parents: Int64[ndarray, "25"]
    """Parent of each SOMA-X joint; the wrist (0) is its own."""
    joint_names: tuple[str, ...]
    """SOMA-X joint names (``<Side>Hand``, ...)."""
    V: int
    """Number of fit-LOD (mid) vertices (2859)."""
    X: int
    """Number of XLO output vertices (134)."""
    transfer: TransferTables
    """MANO's model and the transfers to SOMA-X's levels and skeleton."""
    skin: SkinTables
    """The skinning weights of both levels and the kept vertices."""
    solver: SolverTables
    """The refit, the root update and the Gauss-Newton normal equations and their solve."""

    def table(self, name: str) -> ndarray:
        """The table a runtime takes under ``name`` (``_somafit_mojo.host_slots()``): the field, or field path, of the one
        group that has it (field names are unique across the groups)."""
        head: str = name.split(".")[0]
        owners: list[TransferTables | SkinTables | SolverTables] = [g for g in (self.transfer, self.skin, self.solver) if hasattr(g, head)]
        if len(owners) != 1:
            raise KeyError(f"{name!r} is a field of {len(owners)} table groups, not one")
        return operator.attrgetter(name)(owners[0])


@dataclass(frozen=True, slots=True)
class CompiledDims:
    """The dimensions and capacities the native kernels are compiled for (``_somafit_mojo.compiled_dims``): every table
    handed to them must fit, or a kernel indexes past its buffers."""

    num_joints: int
    mid_verts: int
    """Vertices at ``FIT_LOD``."""
    xlo_verts: int
    """Vertices at ``LOD``: the output's vertex count."""
    kept_verts: int
    """Fit-level vertices outside the wrist cut (the median error's sample)."""
    mano_verts: int
    mano_joints: int
    mano_pose_features: int
    num_betas: int
    lbs_k: int
    """Bones per vertex of the top-8 skinning."""
    refit_k: int
    """Subtree and non-subtree skin weights per refit row."""
    refit_levels: int
    refit_level_joints: int
    """Most joints one refit level holds."""
    rbf_max_n: int
    """Most control vertices of one joint's RBF regressor."""
    npair_max: int
    """Most co-occurring bone pairs."""
    out_width: int
    """Floats per frame of the packed output."""

    @classmethod
    def native(cls) -> CompiledDims:
        return cls(**_somafit_mojo.compiled_dims())


def check_tables(tables: StaticHandTables, dims: CompiledDims, *, soma_source: str, mano_source: str) -> None:
    """Raise ``ValueError`` naming the source when its tables do not fit the dimensions the kernels are compiled for: the
    SOMA-X layers' vertex counts, kept vertices, skinning widths, refit levels, RBF control vertices and bone pairs, and the
    MANO model's array shapes. Runs once, before any address goes to the native runtimes."""
    t: StaticHandTables = tables
    level_joints: Int32[ndarray, "l"] = np.diff(t.solver.lvl_joint_off)
    controls: Int32[ndarray, "j"] = np.diff(t.transfer.rbf_off)
    soma_checks: tuple[tuple[bool, str], ...] = (
        (len(t.parents) == dims.num_joints, f"{len(t.parents)} joints, not {dims.num_joints}"),
        (dims.mid_verts == t.V, f"{t.V} {FIT_LOD} vertices, not {dims.mid_verts}"),
        (dims.xlo_verts == t.X, f"{t.X} {LOD} vertices, not {dims.xlo_verts}"),
        (len(t.skin.kept_vids) == dims.kept_verts, f"{len(t.skin.kept_vids)} kept {FIT_LOD} vertices, not {dims.kept_verts}"),
        (
            t.skin.mlbs_idx.shape == (t.V, dims.lbs_k) and t.skin.x_lbs_idx.shape == (t.X, dims.lbs_k) and t.skin.l8i.shape[0] == dims.lbs_k,
            f"top skinning of {t.skin.mlbs_idx.shape[1]} and {t.skin.x_lbs_idx.shape[1]} bones per vertex, not {dims.lbs_k}",
        ),
        (
            t.solver.row_subw.shape[0] == dims.refit_k and t.solver.row_nonw.shape[0] == dims.refit_k,
            f"{t.solver.row_subw.shape[0]} refit weights per row, not {dims.refit_k}",
        ),
        (
            len(level_joints) == dims.refit_levels and int(level_joints.max(initial=0)) <= dims.refit_level_joints,
            f"refit levels of {level_joints.tolist()} joints, not {dims.refit_levels} levels of at most {dims.refit_level_joints}",
        ),
        (
            len(controls) == dims.num_joints and bool(((controls > 4) & (controls <= dims.rbf_max_n)).all()),
            f"RBF control vertices per joint {controls.tolist()}, each must be in 5..{dims.rbf_max_n}",
        ),
        (t.solver.npairs <= dims.npair_max, f"{t.solver.npairs} co-occurring bone pairs, more than {dims.npair_max}"),
        (
            int(t.transfer.xlo_tri.max(initial=0)) < t.V and int(t.transfer.mano_tri.max(initial=0)) < dims.mano_verts,
            f"mesh transfers index past the {FIT_LOD} level or MANO's {dims.mano_verts} vertices",
        ),
    )
    soma: list[str] = [message for fits, message in soma_checks if not fits]
    mano: list[str] = [
        f"{name} has shape {array.shape}, not {shape}"
        for name, array, shape in (
            ("v_template", t.transfer.mano_v_template, (dims.mano_verts, 3)),
            ("shapedirs", t.transfer.mano_shapedirs, (dims.mano_verts, 3, dims.num_betas)),
            ("J_regressor", t.transfer.mano_J_regressor, (dims.mano_joints, dims.mano_verts)),
            ("posedirs", t.transfer.mano_posedirs_t, (dims.mano_pose_features, dims.mano_verts * 3)),
            ("weights", t.transfer.mano_weights, (dims.mano_verts, dims.mano_joints)),
        )
        if array.shape != shape
    ]
    for source, problems in ((soma_source, soma), (mano_source, mano)):
        if problems:
            raise ValueError(f"{source}: does not fit somafit's compiled kernels: {'; '.join(problems)}")


_USD_STAGES: Usd.StageCache = Usd.StageCache()
"""The SOMA-X rig stage, opened once per process for every layer of both sides."""


def soma_layers(
    side: Side, *, mano_model: Path, soma_assets: Path, fix_left_shapedirs: bool, device: TorchDevice
) -> tuple[SOMAHandLayer, SOMAHandLayer]:
    """py-soma-x's hand layers of one side at ``FIT_LOD`` and ``LOD`` on ``device``, with the MANO identity model and no
    correctives (dataforge's settings); x of the left model's shape directions mirrored when the source posed with
    ``fix_left_shapedirs``."""
    settings: dict[str, object] = {
        "data_root": str(soma_assets),
        "hand_type": side,
        "device": device,
        "identity_model_type": "mano",
        "identity_model_kwargs": {"model_path": str(mano_model)},
        "correctives_model_path": None,
    }
    with Usd.StageCacheContext(_USD_STAGES):
        fit_layer: SOMAHandLayer = SOMAHandLayer(**settings, lod=FIT_LOD).to(device)  # type: ignore[arg-type]
        xlo: SOMAHandLayer = SOMAHandLayer(**settings, lod=LOD).to(device)  # type: ignore[arg-type]
    if fix_left_shapedirs and side == "left":
        for layer in (fit_layer, xlo):
            shapedirs = layer.identity_model._shapedirs
            assert isinstance(shapedirs, Tensor)
            shapedirs[:, 0, :] *= -1.0
    return fit_layer, xlo


def build_static_tables(
    side: Side,
    *,
    mano: ManoModel,
    mano_model: Path,
    soma_assets: Path,
    fix_left_shapedirs: bool,
) -> StaticHandTables:
    """Load upstream SOMAHandLayer assets on CPU and build renumbered, coalesced CPU/GPU tables (fit-level vertices sharing
    bones made neighbours; ``_transfer_tables``, ``_skin_tables``, ``_solver_tables`` export each group); the MANO tables come
    from ``mano`` (the same pickle, read once by the fitter). Raises ``ValueError`` naming the asset when the tables do not
    fit the dimensions the kernels are compiled for (``check_tables``)."""
    # Always load upstream layers on CPU so CPU-only use never initializes CUDA
    fit_layer, xlo = soma_layers(side, mano_model=mano_model, soma_assets=soma_assets, fix_left_shapedirs=fix_left_shapedirs, device="cpu")

    inversion: PoseInversion = PoseInversion(fit_layer, low_lod=False)
    with torch.no_grad():
        inversion.prepare_identity(torch.zeros((1, 10), dtype=torch.float32))

    names: list[str] = [str(name) for name in xlo.rig_data["joint_names"]]
    faces = xlo.faces
    assert isinstance(faces, Tensor)
    parents_np: Int64[ndarray, "25"] = np.asarray(torch.as_tensor(xlo.joint_parent_ids).cpu().tolist(), dtype=np.int64)
    parents: list[int] = parents_np.tolist()
    if parents != _somafit_mojo.hand_parents():
        raise ValueError(f"{soma_assets}: SOMA-X's {side} hand tree {parents} is not the kernels' {_somafit_mojo.hand_parents()}")

    # Raw skin weights and top-8 LBS weights (mid)
    W_raw: Float32[ndarray, "v 25"] = fit_layer.skinning_weights.detach().cpu().numpy().astype(np.float32)
    l8_bw_raw: Float32[ndarray, "v 8"] = fit_layer.batched_skinning.get_bone_weights().detach().cpu().numpy().astype(np.float32)
    l8_bi: Tensor | None = fit_layer.batched_skinning.get_bone_indices()  # None only in py-soma-x's dense mode
    assert l8_bi is not None
    l8_bi_raw: Int32[ndarray, "v 8"] = l8_bi.detach().cpu().numpy().astype(np.int32)
    V: int = int(W_raw.shape[0])

    # Renumber fit-LOD vertices so vertices sharing bones are contiguous neighbours
    keys: list[ndarray] = [l8_bi_raw[:, s] * (l8_bw_raw[:, s] > 0.0) for s in range(7, -1, -1)]
    perm: Int64[ndarray, "v"] = np.lexsort([np.arange(V, dtype=np.int64), *keys]).astype(np.int64)
    new_of_old: Int64[ndarray, "v"] = np.empty(V, dtype=np.int64)
    new_of_old[perm] = np.arange(V, dtype=np.int64)

    W_np: Float32[ndarray, "v 25"] = np.ascontiguousarray(W_raw[perm], dtype=np.float32)
    l8_bw_ren: Float32[ndarray, "v 8"] = np.ascontiguousarray(l8_bw_raw[perm], dtype=np.float32)
    l8_bi_ren: Int32[ndarray, "v 8"] = np.ascontiguousarray(l8_bi_raw[perm], dtype=np.int32)

    soma_source: str = f"{soma_assets} ({side} hand)"
    skin: SkinTables = skin_tables(fit_layer, xlo, W_np, l8_bw_ren, l8_bi_ren, new_of_old, soma_source)
    tables: StaticHandTables = StaticHandTables(
        faces=faces.cpu().numpy().astype(np.uint32),
        parents=parents_np,
        joint_names=tuple(names),
        V=V,
        X=len(skin.x_lbs_n),
        transfer=transfer_tables(fit_layer, xlo, inversion, mano, perm, new_of_old, parents),
        skin=skin,
        solver=solver_tables(inversion, W_np, skin, new_of_old, parents),
    )
    check_tables(tables, CompiledDims.native(), soma_source=soma_source, mano_source=str(mano_model))
    return tables
