"""The layouts the Python fitter and the kernels share: the host buffers by name, the table counts by name, the GPU
arena's slots and the packed output.

The fitter hands both runtimes one host buffer per name of `HOST_SLOTS`, in that order (a name is a fitter buffer or the
field path of a table, `StaticHandTables.table`; `host_slots()` gives Python the list), and the table counts as a dict by name
(`TableCounts`). The runtimes resolve every buffer they use by name (`HostTables`, `host_slot`), once, when they are
created.

The GPU runtime (`gpu_runtime.mojo`) holds every table of fixed size in one device buffer, the arena: slot k
(`ARENA_SLOTS[k]`, the first names of `HOST_SLOTS`) at a 16-byte aligned offset, slot 0 at the start. Kernels and the
runtime take a slot by name (`slot`). The per-frame buffers are not in the arena: they grow with the frame count.
"""

from std.math import ceildiv
from std.python import PythonObject
from std.utils.static_tuple import StaticTuple

from hand import MANO_OUT_JOINTS, NUM_JOINTS, XLO_VERTS
from math3d import F32Ptr, ImmF32Ptr, ImmI32Ptr, ImmU8Ptr

comptime NUM_IDENTITY_OUT_SLOTS: Int = 13
comptime NUM_GPU_IDENTITY_SLOTS: Int = 51
comptime NUM_ARENA_SLOTS: Int = 76 + NUM_GPU_IDENTITY_SLOTS
comptime ARENA_SLOTS: Array[StaticString, NUM_ARENA_SLOTS] = [
    # The identity's outputs that the frame kernels read: the GPU identity writes them in place; a target whose identity
    # runs on the CPU (the Apple GPU) uploads them from the fitter's host buffers on every fit.
    "rest", "bind", "rbf_val", "rest4", "binv", "bind_lt", "mu", "moments", "restx", "bindx_inv", "bindx_lt", "shaped",
    "mano_J",
    # The frame kernels' static tables, uploaded once.
    "mano_tri", "mano_bary", "rbf_off", "rbf_col", "rbf_chunks.seg", "rbf_chunks.start", "rbf_chunks.length",
    "rs_joint", "rs_seg_off", "rs_vid", "rs_chunks.seg", "rs_chunks.start", "rs_chunks.length", "lvl_joint_off",
    "lvl_joints", "lvl_jrow_off", "lvl_chunk_off", "refit_chunks.seg", "refit_chunks.start", "refit_chunks.length",
    "row_vid", "row_subw", "row_subi", "row_nonw", "row_noni", "row_sw", "dn", "di", "dw", "l8n", "l8i", "l8w", "kept",
    "kept_vids", "bw_off", "bw_v", "bw_w", "bw_chunks.seg", "bw_chunks.start", "bw_chunks.length", "pair_a", "pair_b",
    "binc_off", "binc_pair", "binc_role", "blk_j", "blk_k", "blk_s", "blk_off", "blk_pair", "blk_orient", "blkc_blk",
    "blkc_start", "blkc_len", "pk_rc", "sub_off", "sub_list", "x_lbs_idx", "x_lbs_w", "x_lbs_n", "mano_posedirs_t",
    "mano_weights", "tips",
    # The GPU identity's own tables, inputs and scratch (the last NUM_GPU_IDENTITY_SLOTS): empty where the identity runs
    # on the CPU. `betas` is uploaded on every fit.
    "betas", "mano_v_template", "mano_shapedirs", "mano_J_regressor", "xlo_tri", "xlo_bary", "rest0", "rest0x",
    "tmpl_bind", "tmpl_local", "mid_tmpl.reg_off", "mid_tmpl.reg_col", "mid_tmpl.reg_val", "mid_tmpl.reg_chunks.seg",
    "mid_tmpl.reg_chunks.start", "mid_tmpl.reg_chunks.length", "mid_tmpl.rs_joint", "mid_tmpl.rs_seg_off",
    "mid_tmpl.rs_vid", "mid_tmpl.rs_centered", "mid_tmpl.rs_chunks.seg", "mid_tmpl.rs_chunks.start",
    "mid_tmpl.rs_chunks.length", "mlbs_idx", "mlbs_w", "xlo_tmpl.reg_off", "xlo_tmpl.reg_col", "xlo_tmpl.reg_val",
    "xlo_tmpl.reg_chunks.seg", "xlo_tmpl.reg_chunks.start", "xlo_tmpl.reg_chunks.length", "xlo_tmpl.rs_joint",
    "xlo_tmpl.rs_seg_off", "xlo_tmpl.rs_vid", "xlo_tmpl.rs_centered", "xlo_tmpl.rs_chunks.seg",
    "xlo_tmpl.rs_chunks.start", "xlo_tmpl.rs_chunks.length", "bindx", "pair_v", "pair_w", "pair_chunks.seg",
    "pair_chunks.start", "pair_chunks.length", "r5_v", "r5_w", "r5_chunks.seg", "r5_chunks.start", "r5_chunks.length",
    "rbf_A_off", "rbf_A",
]
"""The arena's slots, in the order the fitter hands their host buffers."""

comptime ArenaTable = StaticTuple[UInt64, NUM_ARENA_SLOTS]
"""Where each arena slot is, passed to a kernel by value: its device address on NVIDIA, its float offset in the arena on
an Apple GPU (`fit_kernels._arena_f32`)."""

comptime GPU_IDENTITY_FROM: Int = NUM_ARENA_SLOTS - NUM_GPU_IDENTITY_SLOTS
"""The first slot only the GPU identity uses."""
comptime ALIGN_FLOATS: Int = 4
"""Arena slots start on 16-byte boundaries."""


@fieldwise_init
struct ArenaSlot(TrivialRegisterPassable):
    """Where one host buffer goes in the arena, and how much of it is copied there."""

    var host: Int
    """The host buffer's address (0: a device-only buffer, nothing to copy)."""
    var copy_bytes: Int
    """Bytes copied from the host buffer: exactly its size, never rounded (0: nothing to copy)."""
    var start: Int
    """The slot's first float in the arena, a multiple of `ALIGN_FLOATS`."""
    var floats: Int
    """Floats the slot holds on the device: the buffer's size rounded up to whole floats (0: not on this target)."""


struct ArenaPlan(Movable):
    """The arena's slots and its size (`plan_arena`)."""

    var slots: List[ArenaSlot]
    var total_floats: Int

    def __init__(out self, var slots: List[ArenaSlot], total_floats: Int):
        self.slots = slots^
        self.total_floats = total_floats


def plan_arena(hosts: List[Int], sizes: List[Int], identity_on_gpu: Bool) -> ArenaPlan:
    """The arena's slots from the host buffers in `ARENA_SLOTS` order (`hosts[k]`: address, 0 for a device-only buffer;
    `sizes[k]`: bytes).

    Only the device side is padded: each slot's start and size are rounded up to whole floats and 16-byte boundaries,
    while the copy reads exactly `sizes[k]` bytes of the host buffer, which has no padding. A slot of the GPU identity
    (from `GPU_IDENTITY_FROM`) is empty unless the identity runs on the GPU."""
    var slots = List[ArenaSlot]()
    var total = 0
    for k in range(len(sizes)):
        var used = identity_on_gpu or k < GPU_IDENTITY_FROM
        var floats = ceildiv(sizes[k], 4) if used else 0
        var copy_bytes = sizes[k] if used and hosts[k] != 0 else 0
        slots.append(ArenaSlot(hosts[k] if copy_bytes > 0 else 0, copy_bytes, total, floats))
        total += ceildiv(max(floats, 1), ALIGN_FLOATS) * ALIGN_FLOATS
    return ArenaPlan(slots^, total)


def _find_slot[name: StaticString]() -> Int:
    comptime for k in range(NUM_ARENA_SLOTS):
        comptime if ARENA_SLOTS[k] == name:
            return k
    return -1


@always_inline
def slot[name: StaticString]() -> Int:
    """The index of arena slot `name`; an unknown name does not compile."""
    comptime k = _find_slot[name]()
    comptime assert k >= 0, "unknown arena slot"
    return k


comptime NUM_CPU_ONLY_SLOTS: Int = 18
comptime CPU_ONLY_SLOTS: Array[StaticString, NUM_CPU_ONLY_SLOTS] = [
    # The CPU's own tables: its identity's CSR offsets (the GPU's identity reads chunk tables instead), its sparse block
    # Cholesky and its contiguous skin groups.
    "pair_off", "r5_off", "chol_diag_slot", "chol_col_off", "chol_col_rows", "chol_col_slots", "chol_row_off",
    "chol_row_cols", "chol_row_slots", "chol_pair_off", "chol_pair_a", "chol_pair_b", "blk_to_chol_slot", "nz_blks",
    "l8_grp_start", "l8_grp_len", "l8_grp_k", "l8_grp_bones",
]
comptime NUM_HOST_SLOTS: Int = NUM_ARENA_SLOTS + NUM_CPU_ONLY_SLOTS
"""The host buffers the fitter hands a runtime: the arena's slots, then the CPU's own tables."""


def _find_host_slot[name: StaticString]() -> Int:
    comptime for k in range(NUM_CPU_ONLY_SLOTS):
        comptime if CPU_ONLY_SLOTS[k] == name:
            return NUM_ARENA_SLOTS + k
    return _find_slot[name]()


@always_inline
def host_slot[name: StaticString]() -> Int:
    """The index of host buffer `name` in `HOST_SLOTS` order; an unknown name does not compile."""
    comptime k = _find_host_slot[name]()
    comptime assert k >= 0, "unknown host slot"
    return k


struct HostTables(Copyable, Movable):
    """The fitter's host buffers, one `(address, bytes)` per `HOST_SLOTS` name, and the Python objects that own them (held
    for as long as a runtime reads the buffers)."""

    var addresses: List[Int]
    var owners: PythonObject

    def __init__(out self, slots: PythonObject, owners: PythonObject) raises:
        if len(slots) != NUM_HOST_SLOTS:
            raise Error(t"somafit: a runtime takes {NUM_HOST_SLOTS} host buffers (host_slots()), got {len(slots)}")
        self.addresses = List[Int]()
        for k in range(NUM_HOST_SLOTS):
            self.addresses.append(Int(py=slots[k][0]))
        self.owners = owners

    @always_inline
    def address[name: StaticString](self) -> Int:
        return self.addresses[host_slot[name]()]

    @always_inline
    def imm_f32[name: StaticString](self) -> ImmF32Ptr:
        return ImmF32Ptr(unsafe_from_address=self.address[name]())

    @always_inline
    def mut_f32[name: StaticString](self) -> F32Ptr:
        return F32Ptr(unsafe_from_address=self.address[name]())

    @always_inline
    def imm_i32[name: StaticString](self) -> ImmI32Ptr:
        return ImmI32Ptr(unsafe_from_address=self.address[name]())

    @always_inline
    def imm_u8[name: StaticString](self) -> ImmU8Ptr:
        return ImmU8Ptr(unsafe_from_address=self.address[name]())


comptime NUM_TABLE_COUNTS: Int = 18


@fieldwise_init
struct TableCounts(TrivialRegisterPassable):
    """The table sizes the kernels take as arguments, by name, from the fitter's `StaticHandTables` (`*_nc`: a chunk
    table's chunk count, `*_nk`: a rotation stage's joints; `m_`/`x_`: the mid and XLO template transfers)."""

    var rbf_nc: Int32
    var rs_nk: Int32
    var rs_nc: Int32
    var nrows: Int32
    var bw_nc: Int32
    var npairs: Int32
    var blkc_n: Int32
    var m_reg_nc: Int32
    var m_rs_nk: Int32
    var m_rs_nc: Int32
    var x_reg_nc: Int32
    var x_rs_nk: Int32
    var x_rs_nc: Int32
    var pair_nc: Int32
    var r5_nc: Int32
    var chol_nblocks: Int32
    var n_nz_blks: Int32
    var l8_ngroups: Int32

    @staticmethod
    def from_py(counts: PythonObject) raises -> Self:
        """From the fitter's dict, by key: a missing key raises (naming it), as does a dict of another size."""
        if len(counts) != NUM_TABLE_COUNTS:
            raise Error(t"somafit: the runtimes take {NUM_TABLE_COUNTS} named table counts, got {len(counts)}: {counts}")
        var c = counts
        return Self(
            rbf_nc=_count(c, "rbf_nc"), rs_nk=_count(c, "rs_nk"), rs_nc=_count(c, "rs_nc"), nrows=_count(c, "nrows"),
            bw_nc=_count(c, "bw_nc"), npairs=_count(c, "npairs"), blkc_n=_count(c, "blkc_n"), m_reg_nc=_count(c, "m_reg_nc"),
            m_rs_nk=_count(c, "m_rs_nk"), m_rs_nc=_count(c, "m_rs_nc"), x_reg_nc=_count(c, "x_reg_nc"),
            x_rs_nk=_count(c, "x_rs_nk"), x_rs_nc=_count(c, "x_rs_nc"), pair_nc=_count(c, "pair_nc"), r5_nc=_count(c, "r5_nc"),
            chol_nblocks=_count(c, "chol_nblocks"), n_nz_blks=_count(c, "n_nz_blks"), l8_ngroups=_count(c, "l8_ngroups"),
        )


def _count(counts: PythonObject, key: StaticString) raises -> Int32:
    return Int32(Int(py=counts[key]))


# The packed output, field-major: field F of frame g (of n_total) starts at out + OUT_F * n_total + g * (its floats per frame).
comptime OUT_ROTATIONS: Int = 0  # 25 x 3 local axis-angle
comptime OUT_ROOT: Int = OUT_ROTATIONS + NUM_JOINTS * 3  # 3
comptime OUT_VERTICES: Int = OUT_ROOT + 3  # XLO_VERTS x 3
comptime OUT_JOINTS: Int = OUT_VERTICES + XLO_VERTS * 3  # 25 x 3
comptime OUT_JOINT_ROTATIONS: Int = OUT_JOINTS + NUM_JOINTS * 3  # 25 x 3 x 3
comptime OUT_FIT_ERROR: Int = OUT_JOINT_ROTATIONS + NUM_JOINTS * 9  # 1
comptime OUT_MANO_JOINTS: Int = OUT_FIT_ERROR + 1  # 21 x 3
comptime OUT_WIDTH: Int = OUT_MANO_JOINTS + MANO_OUT_JOINTS * 3
