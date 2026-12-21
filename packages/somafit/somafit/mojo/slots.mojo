"""Unified buffer slot table (`TableSet`) shared by CPU, NVIDIA GPU and Apple GPU, plus arena layout and output offsets."""

from std.math import ceildiv
from std.python import PythonObject
from std.sys import is_apple_gpu
from std.utils.static_tuple import StaticTuple

from math3d import F32Ptr, ImmF32Ptr, ImmI32Ptr, MANO_OUT_JOINTS, NUM_JOINTS, XLO_VERTS

comptime NUM_ID_OUT_SLOTS: Int = 12
comptime NUM_ARENA_SLOTS: Int = 79
comptime NUM_CPU_ID_SLOTS: Int = 42
comptime TOTAL_SLOTS: Int = NUM_ARENA_SLOTS + NUM_CPU_ID_SLOTS
comptime ALIGN_FLOATS: Int = 4

comptime ARENA_SLOTS: Array[StaticString, NUM_ARENA_SLOTS] = [
    # 0..11: Identity outputs computed on CPU and uploaded to GPU arena once per fit (contiguous prefix of arena)
    "rest",
    "bind",
    "rbf_val",
    "binv",
    "bind_lt",
    "mu",
    "moments",
    "restx",
    "bindx_inv",
    "bindx_lt",
    "shaped",
    "mano_J",
    # 12..81: Frame static tables uploaded once at HandFitter init
    "mano_tri",
    "mano_bary",
    "mano_posedirs_t",
    "mano_weights",
    "tips",
    "rbf_col",
    "rbf_c_seg",
    "rbf_c_start",
    "rbf_c_len",
    "rs_joint",
    "rs_seg_off",
    "rs_vid",
    "rs_c_seg",
    "rs_c_start",
    "rs_c_len",
    "lvl_joint_off",
    "lvl_joints",
    "lvl_jrow_off",
    "lvl_chunk_off",
    "rc_seg",
    "rc_start",
    "rc_len",
    "row_vid",
    "row_subw",
    "row_subi",
    "row_nonw",
    "row_noni",
    "row_sw",
    "bw_v",
    "bw_w",
    "bw_c_seg",
    "bw_c_start",
    "bw_c_len",
    "pair_a",
    "pair_b",
    "binc_off",
    "binc_pair",
    "binc_role",
    "blk_j",
    "blk_k",
    "blk_s",
    "blk_off",
    "blk_pair",
    "blk_orient",
    "blkc_blk",
    "blkc_start",
    "blkc_len",
    "sub_off",
    "sub_list",
    "chol_diag_slot",
    "chol_col_off",
    "chol_col_rows",
    "chol_col_slots",
    "chol_pair_off",
    "chol_pair_a",
    "chol_pair_b",
    "blk_to_chol_slot",
    "dn",
    "di",
    "dw",
    "l8n",
    "l8i",
    "l8w",
    "kept_vids",
    "x_lbs_idx",
    "x_lbs_w",
    "x_lbs_n",
]

comptime CPU_ID_SLOTS: Array[StaticString, NUM_CPU_ID_SLOTS] = [
    # Host-only buffers & static tables used solely by prepare_identity_cpu
    "betas",
    "rest0",
    "rest0x",
    "bindx",
    "mano_v_template",
    "mano_shapedirs",
    "mano_J_regressor",
    "xlo_tri",
    "xlo_bary",
    "tmpl_bind",
    "tmpl_local",
    "rbf_off",
    "m_reg_col",
    "m_reg_val",
    "m_reg_c_seg",
    "m_reg_c_start",
    "m_reg_c_len",
    "m_rs_joint",
    "m_rs_seg_off",
    "m_rs_vid",
    "m_rs_centered",
    "m_rs_c_seg",
    "m_rs_c_start",
    "m_rs_c_len",
    "x_reg_col",
    "x_reg_val",
    "x_reg_c_seg",
    "x_reg_c_start",
    "x_reg_c_len",
    "x_rs_joint",
    "x_rs_seg_off",
    "x_rs_vid",
    "x_rs_centered",
    "x_rs_c_seg",
    "x_rs_c_start",
    "x_rs_c_len",
    "pair_off",
    "pair_v",
    "pair_w",
    "r5_off",
    "r5_v",
    "r5_w",
]

comptime ArenaTable = StaticTuple[UInt64, NUM_ARENA_SLOTS]
comptime HostTable = StaticTuple[UInt64, TOTAL_SLOTS]
comptime NUM_COUNTS: Int = 14
comptime COUNT_NAMES: Array[StaticString, NUM_COUNTS] = [
    "rbf_nc",
    "rs_nk",
    "rs_nc",
    "nrows",
    "bw_nc",
    "npairs",
    "blkc_n",
    "chol_nblocks",
    "m_reg_nc",
    "m_rs_nk",
    "m_rs_nc",
    "x_reg_nc",
    "x_rs_nk",
    "x_rs_nc",
]
comptime TableCounts = StaticTuple[Int32, NUM_COUNTS]


def _find[N: Int, arr: Array[StaticString, N], name: StaticString]() -> Int:
    comptime for k in range(N):
        comptime if arr[k] == name:
            return k
    return -1


@always_inline
def arena_slot[name: StaticString]() -> Int:
    comptime k = _find[NUM_ARENA_SLOTS, ARENA_SLOTS, name]()
    comptime assert k >= 0, "unknown arena slot"
    return k


@always_inline
def host_slot[name: StaticString]() -> Int:
    comptime a = _find[NUM_ARENA_SLOTS, ARENA_SLOTS, name]()
    comptime if a >= 0:
        return a
    else:
        comptime b = _find[NUM_CPU_ID_SLOTS, CPU_ID_SLOTS, name]()
        comptime assert b >= 0, "unknown host slot"
        return NUM_ARENA_SLOTS + b


@always_inline
def count_of[name: StaticString](c: TableCounts) -> Int:
    comptime k = _find[NUM_COUNTS, COUNT_NAMES, name]()
    comptime assert k >= 0, "unknown count"
    return Int(c[k])


def counts_from_py(c: PythonObject) raises -> TableCounts:
    if len(c) != NUM_COUNTS:
        raise Error(t"somafit: expected {NUM_COUNTS} table counts, got {len(c)}")
    var out = TableCounts()
    comptime for k in range(NUM_COUNTS):
        comptime name = COUNT_NAMES[k]
        out[k] = Int32(Int(py=c[name]))
    return out


@fieldwise_init
struct TableSet(TrivialRegisterPassable):
    """Unified pointer lookup for frame phases on CPU (host addrs), NVIDIA (device addrs) and Apple GPU (arena offsets)."""

    var arena: ImmF32Ptr
    var addrs: ArenaTable
    var c: TableCounts

    @always_inline
    def cnt[name: StaticString](self) -> Int:
        return count_of[name](self.c)

    @always_inline
    def f32[name: StaticString](self) -> ImmF32Ptr:
        comptime k = arena_slot[name]()
        comptime if is_apple_gpu():
            return self.arena.unsafe_offset(Int(self.addrs[k]))
        return ImmF32Ptr(unsafe_from_address=Int(self.addrs[k]))

    @always_inline
    def i32[name: StaticString](self) -> ImmI32Ptr:
        return self.f32[name]().unsafe_bitcast[Int32]()


struct HostBuffers(Copyable, Movable):
    var addrs: HostTable
    var owners: PythonObject

    def __init__(out self, slots: PythonObject, owners: PythonObject) raises:
        if len(slots) != TOTAL_SLOTS:
            raise Error(t"somafit: expected {TOTAL_SLOTS} host buffers, got {len(slots)}")
        self.addrs = HostTable()
        for k in range(TOTAL_SLOTS):
            self.addrs[k] = UInt64(Int(py=slots[k][0]))
        self.owners = owners

    def frame_table(self, c: TableCounts) -> TableSet:
        var a = ArenaTable()
        for k in range(NUM_ARENA_SLOTS):
            a[k] = self.addrs[k]
        return TableSet(ImmF32Ptr(unsafe_from_address=16), a, c)

    @always_inline
    def f32[name: StaticString](self) -> ImmF32Ptr:
        return ImmF32Ptr(unsafe_from_address=Int(self.addrs[host_slot[name]()]))

    @always_inline
    def mut_f32[name: StaticString](self) -> F32Ptr:
        return F32Ptr(unsafe_from_address=Int(self.addrs[host_slot[name]()]))

    @always_inline
    def i32[name: StaticString](self) -> ImmI32Ptr:
        return ImmI32Ptr(unsafe_from_address=Int(self.addrs[host_slot[name]()]))


@fieldwise_init
struct ArenaSlot(TrivialRegisterPassable):
    var host: Int
    var copy_bytes: Int
    var start: Int
    var floats: Int


def plan_arena(hosts: List[Int], sizes: List[Int]) -> Tuple[List[ArenaSlot], Int]:
    var out = List[ArenaSlot]()
    var total = 0
    for k in range(len(sizes)):
        var floats = ceildiv(sizes[k], 4)
        var copy_bytes = sizes[k] if hosts[k] != 0 else 0
        out.append(ArenaSlot(hosts[k] if copy_bytes > 0 else 0, copy_bytes, total, floats))
        total += ceildiv(max(floats, 1), ALIGN_FLOATS) * ALIGN_FLOATS
    return (out^, total)


comptime OUT_ROTATIONS: Int = 0
comptime OUT_ROOT: Int = OUT_ROTATIONS + NUM_JOINTS * 3
comptime OUT_VERTICES: Int = OUT_ROOT + 3
comptime OUT_JOINTS: Int = OUT_VERTICES + XLO_VERTS * 3
comptime OUT_JOINT_ROTATIONS: Int = OUT_JOINTS + NUM_JOINTS * 3
comptime OUT_FIT_ERROR: Int = OUT_JOINT_ROTATIONS + NUM_JOINTS * 9
comptime OUT_MANO_JOINTS: Int = OUT_FIT_ERROR + 1
comptime OUT_WIDTH: Int = OUT_MANO_JOINTS + MANO_OUT_JOINTS * 3
