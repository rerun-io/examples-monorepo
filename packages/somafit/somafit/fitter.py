"""SOMA-X hands fitted to MANO hands: upstream's ``PoseInversion`` fit (as dataforge runs it) in Mojo, on the GPU (NVIDIA, or
the Apple GPU of a Mac build) or the CPU.

The fitter takes MANO's parameters (``somafit.mano``: rotation matrices and the world wrist per frame, betas per hand),
poses MANO on the device and fits SOMA-X to that mesh. One Mojo source (``somafit/mojo``) holds the GPU runtime and kernels
and the SIMD CPU driver; Python hands it numpy arrays and gets numpy back. The identity-independent tables come from
py-soma-x's own layers (``somafit._static_tables``); ``somafit.upstream`` is the py-soma-x fit it reproduces inside the
accuracy band of ``somafit.band``.
"""

import dataclasses
import math
import sys
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import numpy as np
from jaxtyping import Bool, Float32, Int32, Int64, UInt32
from numpy import ndarray

from somafit import _somafit_mojo
from somafit._static_tables import NUM_JOINTS, CompiledDims, StaticHandTables, build_static_tables
from somafit.mano import MANO_JOINTS, MANO_OUT_JOINTS, MANO_VERTICES, NUM_BETAS, SIMPLECV_TIPS, SOMA_JOINTS_AT_MANO, ManoModel, joint_errors

_ROT_FLOATS: int = MANO_JOINTS * 9
Device = Literal["gpu", "cpu"]
"""Where a fitter runs: ``gpu`` is GPU 0 of the accelerator the extension was built for (NVIDIA on Linux, the Apple GPU on a
Mac); ``cpu`` is SIMD on every core."""
DEVICES: tuple[Device, ...] = get_args(Device)
Side = Literal["left", "right"]


def gpu_available() -> bool:
    """Whether ``device="gpu"`` can run here: the extension's accelerator has a device this process sees."""
    return _somafit_mojo.gpu_count() > 0


class _PinnedOwner:
    """The base of a numpy array over a pinned block (``__array_interface__``); the block goes back to the pool when the
    last view of the array is gone."""

    __slots__ = ("__array_interface__", "__weakref__")

    def __init__(self, address: int, floats: int) -> None:
        self.__array_interface__: dict[str, object] = {"shape": (floats,), "typestr": "<f4", "data": (address, False), "version": 3}


IDLE_PINNED_BYTES: int = 1 << 30
"""Most page-locked bytes the pool keeps in blocks no array uses. Enough for one 200-hand benchmark pass of results
(~0.6 GB) to be reused by the next; a block that comes back past it is freed, the oldest first, and one larger than the
whole budget is freed at once."""
_FREE_BLOCKS: list[tuple[int, object]] = []
"""Pinned blocks no array uses, oldest returned first, with their capacity in floats: the GPU's output lands in them, so
``fit`` returns arrays without a copy (page-locked memory is slow to allocate and free, so blocks are kept, up to
``IDLE_PINNED_BYTES``)."""
_BLOCKS_LOCK: threading.RLock = threading.RLock()
"""Guards ``_FREE_BLOCKS``; re-entrant because a block can come back (a finalizer) while the lock is held."""


def _idle_pinned_bytes() -> int:
    """Bytes of the blocks in the pool."""
    with _BLOCKS_LOCK:
        return 4 * sum(capacity for capacity, _ in _FREE_BLOCKS)


_QUARANTINED: list[ndarray] = []
"""Output arrays of GPU fits that failed without draining their streams: a late copy can still land in their blocks, so
they are held for the life of the process and their blocks never return to the pool."""


def _give_back(floats: int, block: object) -> None:
    """Return a block whose last view is gone to the pool, then free blocks, oldest first, until the pool is within
    ``IDLE_PINNED_BYTES``; a block larger than the whole budget is freed at once and leaves the pool as it was."""
    freed: list[object] = []
    with _BLOCKS_LOCK:
        if 4 * floats > IDLE_PINNED_BYTES:
            freed.append(block)
        else:
            _FREE_BLOCKS.append((floats, block))
            while 4 * sum(capacity for capacity, _ in _FREE_BLOCKS) > IDLE_PINNED_BYTES:
                freed.append(_FREE_BLOCKS.pop(0)[1])
    del freed  # the page-locked memory is released here, outside the lock


def _pinned(runtime: object, floats: int) -> Float32[ndarray, "s"]:
    """``floats`` float32s of pinned host memory as a numpy array: the smallest free block that holds them, else a new one
    rounded up to an eighth of the next power of two (results of similar sizes share blocks; at most 12.5 % unused)."""
    with _BLOCKS_LOCK:
        fitting: list[int] = [i for i, (capacity, _) in enumerate(_FREE_BLOCKS) if capacity >= floats]
        if fitting:
            capacity, block = _FREE_BLOCKS.pop(min(fitting, key=lambda i: _FREE_BLOCKS[i][0]))
        else:
            step: int = 1 << max((floats - 1).bit_length() - 3, 0)
            capacity = -(-floats // step) * step
            block = _somafit_mojo.pinned_block(runtime, capacity)
    owner: _PinnedOwner = _PinnedOwner(_somafit_mojo.block_address(block), floats)
    weakref.finalize(owner, _give_back, capacity, block)
    return np.asarray(owner)


@dataclass(frozen=True, slots=True)
class Fitted:
    """SOMA-X fits of n posed hands of one shape, world metres."""

    rotations: Float32[ndarray, "n j 3"]
    """Absolute local axis-angle joint rotations."""
    root_translation: Float32[ndarray, "n 3"]
    """World translation that the XLO layer's ``pose`` takes."""
    vertices: Float32[ndarray, "n v 3"]
    """XLO vertices."""
    joints: Float32[ndarray, "n j 3"]
    """SOMA-X joints."""
    joint_rotations: Float32[ndarray, "n j 3 3"]
    """World rotation of each SOMA-X joint's frame."""
    fit_error_mm: Float32[ndarray, "n"]
    """Median distance per vertex between the fitted and the carried source mesh at ``FIT_LOD``, the wrist cut left out."""
    mano_joints: Float32[ndarray, "n 21 3"] | None = None
    """The posed MANO's 21 joints in OpenPose order (tips: the fitter's ``tips`` vertices), world metres, from the same
    device pass the fit started from; None from ``somafit.upstream``, which is handed posed vertices."""


def _out_shapes(x: int) -> dict[str, tuple[int, ...]]:
    """Per-frame shape of each ``Fitted`` field in the kernels' packed output, in its order (``slots.mojo``'s ``OUT_*``)."""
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
    """The ``Fitted`` of n frames from the kernels' packed output: field-major, each field ``(n, *shape)`` contiguous."""
    fields: dict[str, Float32[ndarray, "..."]] = {}
    start: int = 0
    for name, shape in _out_shapes(x).items():
        size: int = n * math.prod(shape)
        fields[name] = flat[start : start + size].reshape(n, *shape)
        start += size
    return Fitted(**fields)


class HandFitter:
    """MANO to SOMA-X for one side, on ``device="gpu"`` (the GPU runtime: NVIDIA, or a Mac build's Apple GPU) or
    ``device="cpu"`` (SIMD on every core).

    The fitter poses MANO itself from the source's parameters (``somafit.mano`` states the convention), with the MANO model
    it reads once from the pickle (``self.mano``). A fitter reuses its buffers, its identity and (on the GPU) its streams on
    every call, so ``fit`` and ``pose_mano`` hold a lock: threads that share one fitter run one after the other. One fitter
    per thread runs in parallel.
    """

    def __init__(
        self,
        side: Side,
        *,
        mano_model: Path,
        soma_assets: Path,
        fix_left_shapedirs: bool,
        device: Device = "gpu",
        tips: tuple[int, ...] = SIMPLECV_TIPS,
    ) -> None:
        """Build the static tables of one side from py-soma-x's layers and the MANO pickle, and set up the runtime.

        Args:
            side: ``left`` or ``right``.
            mano_model: The MANO pickle of that side the source poses its hands with.
            soma_assets: The SOMA-X model directory (py-soma-x's ``data_root``).
            fix_left_shapedirs: Mirror x of the left model's shape directions, as sources posed with simplecv's
                ``fix_left_shapedirs`` do; ignored for the right hand.
            device: ``gpu`` for the GPU runtime (raises ``RuntimeError`` on a machine without the GPU the extension was
                built for), ``cpu`` for the CPU driver.
            tips: The MANO vertices at the thumb, index, middle, ring and pinky tips of ``Fitted.mano_joints``.
        """
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        if device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
        if len(tips) != 5 or not all(0 <= tip < MANO_VERTICES for tip in tips):
            raise ValueError(f"tips must be 5 MANO vertices, got {tips}")
        if device == "gpu" and not gpu_available():
            raise RuntimeError("somafit.HandFitter(device='gpu') needs a GPU, and this process sees none")
        self._lock: threading.Lock = threading.Lock()
        self.device: Device = device

        self.mano: ManoModel = ManoModel.load(mano_model, side, fix_left_shapedirs=fix_left_shapedirs)
        """The MANO model the fitter poses (shape fix applied): ``rest_joints`` for readers."""
        self.tips: tuple[int, ...] = tuple(tips)
        self._tables: StaticHandTables = build_static_tables(
            side, mano=self.mano, mano_model=mano_model, soma_assets=soma_assets, fix_left_shapedirs=fix_left_shapedirs
        )
        t: StaticHandTables = self._tables
        V: int = t.V
        X: int = t.X
        gpu: bool = device == "gpu"

        # The identity's host buffers: the CPU identity writes them (on the CPU and, on a Mac, for the Apple GPU); the GPU
        # runtime reads its arena layout from their sizes.
        self._betas: Float32[ndarray, "10"] = np.zeros(NUM_BETAS, dtype=np.float32)
        self._shaped: Float32[ndarray, "s"] = np.zeros(MANO_VERTICES * 3, dtype=np.float32)
        self._mano_J: Float32[ndarray, "s"] = np.zeros(MANO_JOINTS * 3, dtype=np.float32)
        self._tips: Int32[ndarray, "5"] = np.asarray(self.tips, dtype=np.int32)
        self._rest0: Float32[ndarray, "s"] = np.zeros(V * 3, dtype=np.float32)
        self._rest0x: Float32[ndarray, "s"] = np.zeros(X * 3, dtype=np.float32)
        self._rest: Float32[ndarray, "s"] = np.zeros(V * 3, dtype=np.float32)
        self._rest4: Float32[ndarray, "s"] = np.zeros(V * 4 if gpu else 0, dtype=np.float32)
        self._bind: Float32[ndarray, "s"] = np.zeros(NUM_JOINTS * 12, dtype=np.float32)
        self._binv: Float32[ndarray, "s"] = np.zeros(NUM_JOINTS * 12, dtype=np.float32)
        self._bind_lt: Float32[ndarray, "s"] = np.zeros(NUM_JOINTS * 3, dtype=np.float32)
        self._restx: Float32[ndarray, "s"] = np.zeros(X * 3, dtype=np.float32)
        self._bindx: Float32[ndarray, "s"] = np.zeros(NUM_JOINTS * 12, dtype=np.float32)
        self._bindx_inv: Float32[ndarray, "s"] = np.zeros(NUM_JOINTS * 12, dtype=np.float32)
        self._bindx_lt: Float32[ndarray, "s"] = np.zeros(NUM_JOINTS * 3, dtype=np.float32)
        self._moments: Float32[ndarray, "s"] = np.zeros(t.solver.npairs * 10, dtype=np.float32)
        self._mu: Float32[ndarray, "s"] = np.zeros(NUM_JOINTS * 4, dtype=np.float32)
        self._rbf_val: Float32[ndarray, "s"] = np.zeros(t.transfer.rbf_nnz, dtype=np.float32)
        self._out_width: int = sum(math.prod(shape) for shape in _out_shapes(X).values())
        if self._out_width != CompiledDims.native().out_width:
            raise ValueError(f"somafit's output layout has {self._out_width} floats per frame, its kernels {CompiledDims.native().out_width}")

        self._own: dict[str, ndarray] = {
            "betas": self._betas, "shaped": self._shaped, "mano_J": self._mano_J, "tips": self._tips, "rest0": self._rest0,
            "rest0x": self._rest0x, "rest": self._rest, "rest4": self._rest4, "bind": self._bind, "binv": self._binv,
            "bind_lt": self._bind_lt, "restx": self._restx, "bindx": self._bindx, "bindx_inv": self._bindx_inv,
            "bindx_lt": self._bindx_lt, "moments": self._moments, "mu": self._mu, "rbf_val": self._rbf_val,
        }  # fmt: skip
        """The fitter's own host buffers by slot name (the others are tables: ``StaticHandTables.table``)."""
        tr, sk, so = t.transfer, t.skin, t.solver
        mt, xt = tr.mid_tmpl, tr.xlo_tmpl
        counts: dict[str, int] = {
            "rbf_nc": tr.rbf_chunks.n, "rs_nk": tr.rs_nk, "rs_nc": tr.rs_chunks.n, "nrows": so.nrows, "bw_nc": sk.bw_chunks.n,
            "npairs": so.npairs, "blkc_n": so.blkc_n, "m_reg_nc": mt.reg_chunks.n, "m_rs_nk": mt.rs_nk, "m_rs_nc": mt.rs_chunks.n,
            "x_reg_nc": xt.reg_chunks.n, "x_rs_nk": xt.rs_nk, "x_rs_nc": xt.rs_chunks.n, "pair_nc": so.pair_chunks.n,
            "r5_nc": so.r5_chunks.n, "chol_nblocks": so.chol_nblocks, "n_nz_blks": len(so.nz_blks), "l8_ngroups": sk.l8_ngroups,
        }  # fmt: skip
        # Both runtimes resolve every buffer by name once, here, and hold the arrays that own them.
        names: list[str] = _somafit_mojo.host_slots()
        slots: tuple[tuple[int, int], ...] = self._host_slots(names)
        owners: tuple[ndarray, ...] = tuple(self._host_buffer(name) for name in names if name != "rbf_A")
        if gpu:
            self._runtime: object = _somafit_mojo.create_gpu_runtime(slots, owners, counts)
        else:
            # Frames per SIMD lane group on the CPU: 16 fills AVX-512; on the M4's 128-bit NEON 8 ran 7 % faster than 16.
            self._runtime = _somafit_mojo.create_cpu_runtime(slots, owners, counts, 8 if sys.platform == "darwin" else 16)

        self.faces: UInt32[ndarray, "f 3"] = self._tables.faces
        """XLO triangles."""
        self.parents: Int64[ndarray, "25"] = self._tables.parents
        """Parent of each SOMA-X joint; the wrist (0) is its own."""
        self.joint_names: tuple[str, ...] = self._tables.joint_names
        """SOMA-X joint names (``<Side>Hand``, ...)."""
        self.mano_joint_ids: list[int] = [self.joint_names.index(side.capitalize() + name) for name in SOMA_JOINTS_AT_MANO]
        """SOMA-X joint index at each of MANO's 21 joints (``somafit.mano.SOMA_JOINTS_AT_MANO``)."""

    @property
    def _cpu_lanes(self) -> int:
        """Frames per SIMD lane group of the CPU runtime (16, 8 or 1), bound at creation; tests and benchmarks set it."""
        return _somafit_mojo.cpu_lanes(self._runtime)

    @_cpu_lanes.setter
    def _cpu_lanes(self, lanes: int) -> None:
        _somafit_mojo.set_cpu_lanes(self._runtime, lanes)

    def _host_buffer(self, name: str) -> ndarray:
        """The host buffer of a slot name: one of the fitter's own, else a table (``StaticHandTables.table``)."""
        return self._own[name] if name in self._own else self._tables.table(name)

    def _host_slots(self, names: list[str]) -> tuple[tuple[int, int], ...]:
        """``(address, bytes)`` of each named host buffer (``_host_buffer``); ``rbf_A``, the GPU identity's scratch, is device
        only (address 0). The bytes are the buffer's exact size."""
        slots: list[tuple[int, int]] = []
        for name in names:
            if name == "rbf_A":
                slots.append((0, self._tables.transfer.rbf_A_size * 4))
                continue
            arr: ndarray = self._host_buffer(name)
            slots.append((int(arr.ctypes.data), arr.nbytes))
        return tuple(slots)

    def joint_error_mm(self, fitted: Fitted, keypoints: Float32[ndarray, "n 21 3"]) -> Float32[ndarray, "n"]:
        """The per-frame joint error of a fit of this side (the band's and dataforge's): ``somafit.mano.joint_errors``
        against the source's 21 joints, mean over the joints. A frame missing a source joint (or with a non-finite fit) is
        unscored (NaN); it no longer moves the other frames' offsets."""
        removed, _ = joint_errors(fitted.joints, fitted.joint_rotations, self.parents, self.mano_joint_ids, keypoints)
        return removed.mean(axis=1)

    def _check(self, betas: Float32[ndarray, "c"], rotations: Float32[ndarray, "n 16 3 3"], wrist: Float32[ndarray, "n 3"]) -> None:
        n: int = len(rotations)
        if betas.shape != (NUM_BETAS,) or not np.isfinite(betas).all():
            raise ValueError(f"betas must be {NUM_BETAS} finite numbers, got shape {betas.shape}: {betas}")
        if n == 0:
            raise ValueError("fit needs n > 0 frames")
        if rotations.shape != (n, MANO_JOINTS, 3, 3) or wrist.shape != (n, 3):
            raise ValueError(f"rotations must be (n, {MANO_JOINTS}, 3, 3) and wrist (n, 3), got {rotations.shape} and {wrist.shape}")

    def fit(self, betas: Float32[ndarray, "c"], rotations: Float32[ndarray, "n 16 3 3"], wrist: Float32[ndarray, "n 3"]) -> Fitted:
        """Fit SOMA-X to MANO hands that share one shape, posing MANO on the device first (``somafit.mano``: the convention).

        Raises ``ValueError`` for an empty batch, betas that are not 10 finite numbers, or rotations and wrists of other
        shapes. A frame with a non-finite rotation or wrist comes back all NaN and leaves the other frames alone. When the
        GPU fails part way, the error is raised once its streams are drained, and the next call runs normally; if they
        cannot be drained, this and every later call on the fitter raises (the runtime is unusable).

        Args:
            betas: Float32[ndarray, "c"] the MANO shape of every frame; it becomes the SOMA-X identity.
            rotations: Float32[ndarray, "n 16 3 3"] MANO's joint rotations per frame, row-major: joint 0 the wrist's world
                rotation, the others relative to their parent.
            wrist: Float32[ndarray, "n 3"] where MANO's wrist joint lands, world metres; the fit runs centred on it.
        """
        self._check(betas, rotations, wrist)
        n: int = len(rotations)
        rots_c: Float32[ndarray, "n 144"] = np.ascontiguousarray(rotations, dtype=np.float32).reshape(n, _ROT_FLOATS)
        wrist_c: Float32[ndarray, "n 3"] = np.ascontiguousarray(wrist, dtype=np.float32)
        with self._lock:
            self._betas[:] = betas
            if self.device == "gpu":
                out: Float32[ndarray, "s"] = _pinned(self._runtime, n * self._out_width)
                try:
                    _somafit_mojo.fit_gpu(
                        self._runtime, n, (int(self._betas.ctypes.data), int(rots_c.ctypes.data), int(wrist_c.ctypes.data), int(out.ctypes.data))
                    )
                except Exception:
                    # The runtime drained its streams before raising, unless it says it is unusable: then a copy can still
                    # land in this block, which must never go back to the pool.
                    if not _somafit_mojo.gpu_runtime_usable(self._runtime):
                        _QUARANTINED.append(out)
                    raise
            else:
                out = np.empty(n * self._out_width, dtype=np.float32)
                _somafit_mojo.prepare_identity_cpu(self._runtime)
                _somafit_mojo.fit_chunk_cpu(self._runtime, n, (int(rots_c.ctypes.data), int(wrist_c.ctypes.data), int(out.ctypes.data)))
        fitted: Fitted = _unpack(out, n, self._tables.X)
        # The kernels do not carry NaN reliably: a frame with one NaN input came back from the GPU as 0 mm, inf or NaN from
        # run to run. Such frames come back all NaN, as upstream's do.
        finite: Bool[ndarray, "n"] = np.isfinite(rotations).all(axis=(1, 2, 3)) & np.isfinite(wrist).all(axis=1)
        if not finite.all():
            for field in dataclasses.fields(Fitted):
                values: ndarray | None = getattr(fitted, field.name)
                if values is not None:
                    values[~finite] = np.nan
        return fitted

    def pose_mano(
        self, betas: Float32[ndarray, "c"], rotations: Float32[ndarray, "n 16 3 3"], wrist: Float32[ndarray, "n 3"]
    ) -> tuple[Float32[ndarray, "n 778 3"], Float32[ndarray, "n 21 3"]]:
        """The MANO hands ``fit`` starts from, world metres: 778 vertices and 21 joints (OpenPose order, the fitter's
        ``tips``) per frame, posed by the same device phase (arguments as ``fit``'s). For references and tests."""
        self._check(betas, rotations, wrist)
        n: int = len(rotations)
        rots_c: Float32[ndarray, "n 144"] = np.ascontiguousarray(rotations, dtype=np.float32).reshape(n, _ROT_FLOATS)
        wrist_c: Float32[ndarray, "n 3"] = np.ascontiguousarray(wrist, dtype=np.float32)
        verts: Float32[ndarray, "n 778 3"] = np.empty((n, MANO_VERTICES, 3), dtype=np.float32)
        joints: Float32[ndarray, "n 21 3"] = np.empty((n, MANO_OUT_JOINTS, 3), dtype=np.float32)
        with self._lock:
            self._betas[:] = betas
            if self.device == "gpu":
                _somafit_mojo.pose_mano_gpu(
                    self._runtime,
                    n,
                    (
                        int(self._betas.ctypes.data),
                        int(rots_c.ctypes.data),
                        int(wrist_c.ctypes.data),
                        int(verts.ctypes.data),
                        int(joints.ctypes.data),
                    ),
                )
            else:
                _somafit_mojo.prepare_identity_cpu(self._runtime)
                _somafit_mojo.pose_mano_cpu(self._runtime, n, (int(rots_c.ctypes.data), int(wrist_c.ctypes.data), int(verts.ctypes.data), int(joints.ctypes.data)))
        return verts, joints
