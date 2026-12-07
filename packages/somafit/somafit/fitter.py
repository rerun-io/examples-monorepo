"""SOMA-X hands fitted to MANO hands: upstream's PoseInversion fit in Mojo on GPU (NVIDIA or Apple) or CPU."""

import dataclasses
import math
import sys
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import numpy as np
from jaxtyping import Bool, Float32, Int64, UInt32
from numpy import ndarray

from somafit import _somafit_mojo
from somafit.mano import MANO_JOINTS, MANO_OUT_JOINTS, MANO_VERTICES, NUM_BETAS, SIMPLECV_TIPS, SOMA_JOINTS_AT_MANO, ManoModel, joint_errors
from somafit.tables import NUM_JOINTS, CompiledDims, HandTables, check_mano

_ROT_FLOATS: int = MANO_JOINTS * 9
Device = Literal["gpu", "cpu"]
DEVICES: tuple[Device, ...] = get_args(Device)


def gpu_available() -> bool:
    return _somafit_mojo.gpu_count() > 0


class _PinnedOwner:
    __slots__ = ("__array_interface__", "__weakref__")

    def __init__(self, address: int, floats: int) -> None:
        self.__array_interface__: dict[str, object] = {"shape": (floats,), "typestr": "<f4", "data": (address, False), "version": 3}


IDLE_PINNED_BYTES: int = 1 << 30
_FREE_BLOCKS: list[tuple[int, object]] = []
_BLOCKS_LOCK: threading.RLock = threading.RLock()
_QUARANTINED: list[ndarray] = []


def _idle_pinned_bytes() -> int:
    with _BLOCKS_LOCK:
        return 4 * sum(cap for cap, _ in _FREE_BLOCKS)


def _give_back(floats: int, block: object) -> None:
    freed: list[object] = []
    with _BLOCKS_LOCK:
        if 4 * floats > IDLE_PINNED_BYTES:
            freed.append(block)
        else:
            _FREE_BLOCKS.append((floats, block))
            while 4 * sum(cap for cap, _ in _FREE_BLOCKS) > IDLE_PINNED_BYTES:
                freed.append(_FREE_BLOCKS.pop(0)[1])
    del freed


def _pinned(runtime: object, floats: int) -> Float32[ndarray, "s"]:
    with _BLOCKS_LOCK:
        fitting = [i for i, (cap, _) in enumerate(_FREE_BLOCKS) if cap >= floats]
        if fitting:
            cap, block = _FREE_BLOCKS.pop(min(fitting, key=lambda i: _FREE_BLOCKS[i][0]))
        else:
            step = 1 << max((floats - 1).bit_length() - 3, 0)
            cap = -(-floats // step) * step
            block = _somafit_mojo.pinned_block(runtime, cap)
    owner = _PinnedOwner(_somafit_mojo.block_address(block), floats)
    weakref.finalize(owner, _give_back, cap, block)
    return np.asarray(owner)


@dataclass(frozen=True, slots=True)
class Fitted:
    """SOMA-X fits of n posed hands of one shape, world metres."""

    rotations: Float32[ndarray, "n j 3"]
    """Local SOMA-X joint rotations, axis-angle (radians)."""
    root_translation: Float32[ndarray, "n 3"]
    """World root translation, metres."""
    vertices: Float32[ndarray, "n v 3"]
    """Posed XLO hand surface vertices, world metres."""
    joints: Float32[ndarray, "n j 3"]
    """Posed 25 SOMA-X hand joints, world metres."""
    joint_rotations: Float32[ndarray, "n j 3 3"]
    """World rotation matrix of each of the 25 SOMA-X hand joints."""
    fit_error_mm: Float32[ndarray, "n"]
    """Median per-vertex distance (mm) over kept mid vertices between fitted SOMA-X and carried MANO target."""
    mano_joints: Float32[ndarray, "n 21 3"] | None = None
    """Posed 21 MANO joints in OpenPose order, world metres (present on somafit outputs; None on upstream)."""


def _out_shapes(x: int) -> dict[str, tuple[int, ...]]:
    return {
        "rotations": (NUM_JOINTS, 3),
        "root_translation": (3,),
        "vertices": (x, 3),
        "joints": (NUM_JOINTS, 3),
        "joint_rotations": (NUM_JOINTS, 3, 3),
        "fit_error_mm": (),
        "mano_joints": (MANO_OUT_JOINTS, 3),
    }


def _unpack(flat: Float32[ndarray, "s"], n: int, x: int) -> Fitted:
    fields: dict[str, Float32[ndarray, "..."]] = {}
    start = 0
    for name, shape in _out_shapes(x).items():
        size = n * math.prod(shape)
        fields[name] = flat[start : start + size].reshape(n, *shape)
        start += size
    return Fitted(**fields)


class HandFitter:
    """MANO to SOMA-X for one side on ``device="gpu"`` (NVIDIA or Apple GPU) or ``device="cpu"``."""

    def __init__(
        self,
        tables: HandTables,
        *,
        mano_model: Path,
        fix_left_shapedirs: bool,
        device: Device = "gpu",
        tips: tuple[int, ...] = SIMPLECV_TIPS,
    ) -> None:
        if device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
        if len(tips) != 5 or not all(0 <= tip < MANO_VERTICES for tip in tips):
            raise ValueError(f"tips must be 5 MANO vertices, got {tips}")
        if device == "gpu" and not gpu_available():
            raise RuntimeError("somafit.HandFitter(device='gpu') needs a GPU, and this process sees none")
        self._lock: threading.Lock = threading.Lock()
        self.device: Device = device
        self.side = tables.side
        self.mano: ManoModel = ManoModel.load(mano_model, tables.side, fix_left_shapedirs=fix_left_shapedirs)
        dims: CompiledDims = CompiledDims.native()
        check_mano(self.mano, dims, source=str(mano_model))
        self.tips: tuple[int, ...] = tuple(tips)
        self._tables: HandTables = tables
        bufs, counts = tables.runtime_buffers()
        bufs.update(
            {
                "mano_v_template": np.ascontiguousarray(self.mano.v_template),
                "mano_shapedirs": np.ascontiguousarray(self.mano.shapedirs),
                "mano_J_regressor": np.ascontiguousarray(self.mano.J_regressor),
                "mano_posedirs_t": np.ascontiguousarray(self.mano.posedirs.reshape(MANO_VERTICES * 3, -1).T),
                "mano_weights": np.ascontiguousarray(self.mano.weights),
            }
        )
        self._buffers: dict[str, ndarray] = bufs
        v, x = tables.num_mid_verts, tables.num_xlo_verts
        self._out_width: int = sum(math.prod(s) for s in _out_shapes(x).values())
        if self._out_width != dims.out_width:
            raise ValueError(f"somafit output width {self._out_width} != kernel width {dims.out_width}")
        own_sizes: dict[str, int] = {
            "betas": NUM_BETAS,
            "shaped": MANO_VERTICES * 3,
            "mano_J": MANO_JOINTS * 3,
            "rest0": v * 3,
            "rest0x": x * 3,
            "rest": v * 3,
            "bind": NUM_JOINTS * 12,
            "binv": NUM_JOINTS * 12,
            "bind_lt": NUM_JOINTS * 3,
            "restx": x * 3,
            "bindx": NUM_JOINTS * 12,
            "bindx_inv": NUM_JOINTS * 12,
            "bindx_lt": NUM_JOINTS * 3,
            "moments": counts["npairs"] * 10,
            "mu": NUM_JOINTS * 4,
            "rbf_val": tables.rbf_nnz,
        }
        self._own: dict[str, ndarray] = {k: np.zeros(sz, dtype=np.float32) for k, sz in own_sizes.items()}
        self._own["tips"] = np.asarray(self.tips, dtype=np.int32)
        self._betas: Float32[ndarray, "10"] = self._own["betas"]
        names = _somafit_mojo.host_slots()
        slots = self._host_slots(names)
        owners = tuple(self._host_buffer(name) for name in names)
        if device == "gpu":
            self._runtime: object = _somafit_mojo.create_gpu_runtime(slots, owners, counts)
        else:
            self._runtime = _somafit_mojo.create_cpu_runtime(slots, owners, counts, 8 if sys.platform == "darwin" else 16)
        self.faces: UInt32[ndarray, "f 3"] = tables.faces
        self.parents: Int64[ndarray, "25"] = tables.parents
        self.joint_names: tuple[str, ...] = tables.joint_names
        self.mano_joint_ids: list[int] = [self.joint_names.index(tables.side.capitalize() + name) for name in SOMA_JOINTS_AT_MANO]

    @property
    def _cpu_lanes(self) -> int:
        return _somafit_mojo.cpu_lanes(self._runtime)

    @_cpu_lanes.setter
    def _cpu_lanes(self, lanes: int) -> None:
        _somafit_mojo.set_cpu_lanes(self._runtime, lanes)

    def _host_buffer(self, name: str) -> ndarray:
        return self._own[name] if name in self._own else self._buffers[name]

    def _host_slots(self, names: list[str]) -> tuple[tuple[int, int], ...]:
        return tuple((a.ctypes.data, a.nbytes) for a in (self._host_buffer(n) for n in names))

    def joint_error_mm(self, fitted: Fitted, keypoints: Float32[ndarray, "n 21 3"]) -> Float32[ndarray, "n"]:
        removed, _ = joint_errors(fitted.joints, fitted.joint_rotations, self.parents, self.mano_joint_ids, keypoints)
        return removed.mean(axis=1)

    def _check(self, betas: Float32[ndarray, "c"], rotations: Float32[ndarray, "n 16 3 3"], wrist: Float32[ndarray, "n 3"]) -> None:
        n = len(rotations)
        if betas.shape != (NUM_BETAS,) or not np.isfinite(betas).all():
            raise ValueError(f"betas must be {NUM_BETAS} finite numbers, got shape {betas.shape}: {betas}")
        if n == 0:
            raise ValueError("fit needs n > 0 frames")
        if rotations.shape != (n, MANO_JOINTS, 3, 3) or wrist.shape != (n, 3):
            raise ValueError(f"rotations must be (n, {MANO_JOINTS}, 3, 3) and wrist (n, 3), got {rotations.shape} and {wrist.shape}")

    def fit(self, betas: Float32[ndarray, "c"], rotations: Float32[ndarray, "n 16 3 3"], wrist: Float32[ndarray, "n 3"]) -> Fitted:
        self._check(betas, rotations, wrist)
        n = len(rotations)
        rots_c: Float32[ndarray, "n 144"] = np.ascontiguousarray(rotations, dtype=np.float32).reshape(n, _ROT_FLOATS)
        wrist_c: Float32[ndarray, "n 3"] = np.ascontiguousarray(wrist, dtype=np.float32)
        with self._lock:
            self._betas[:] = betas
            if self.device == "gpu":
                out: Float32[ndarray, "s"] = _pinned(self._runtime, n * self._out_width)
                try:
                    _somafit_mojo.fit_gpu(self._runtime, n, (rots_c.ctypes.data, wrist_c.ctypes.data, out.ctypes.data))
                except Exception:
                    if not _somafit_mojo.gpu_runtime_usable(self._runtime):
                        _QUARANTINED.append(out)
                    raise
            else:
                out = np.empty(n * self._out_width, dtype=np.float32)
                _somafit_mojo.prepare_identity_cpu(self._runtime)
                _somafit_mojo.fit_chunk_cpu(self._runtime, n, (rots_c.ctypes.data, wrist_c.ctypes.data, out.ctypes.data))
        fitted = _unpack(out, n, self._tables.num_xlo_verts)
        finite: Bool[ndarray, "n"] = np.isfinite(rotations).all(axis=(1, 2, 3)) & np.isfinite(wrist).all(axis=1)
        if not finite.all():
            for field in dataclasses.fields(Fitted):
                val: ndarray | None = getattr(fitted, field.name)
                if val is not None:
                    val[~finite] = np.nan
        return fitted
