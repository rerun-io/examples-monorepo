"""GPU kernels (one block per frame, W=1) and CPU parallel driver (W=16/8/1 SIMD lanes) calling shared `phases.mojo`."""

from max.algorithm import sync_parallelize
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, global_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.atomic import Atomic, Ordering
from std.math import ceildiv
from std.memory import stack_allocation
from std.utils.static_tuple import StaticTuple

from math3d import (
    BIG_FLOATS,
    KEPT_VERTS,
    LBS_K,
    MANO_JOINTS,
    MANO_OUT_JOINTS,
    MANO_POSE_FEATURES,
    MANO_ROT_FLOATS,
    MANO_VERTS,
    MID_VERTS,
    NPAIR_MAX,
    NUM_DOFS,
    NUM_JOINTS,
    REFIT_LEVEL_JOINTS,
    XLO_VERTS,
    F32Ptr,
    ImmF32Ptr,
    ImmI32Ptr,
    Mat3,
    Mat3f,
    ScratchPtr,
    Vec3,
    Vec3f,
    fk_rt_chain_f,
    kabsch_svd3,
    load_mat3,
    load_vec3,
    load_xf,
    lstore,
    mano_openpose,
    mat3_to_rotvec,
    parent_id,
    store_mat3,
    store_vec3,
    store_xf,
    tet_point,
)
from phases import (
    phase_gn_build,
    phase_gn_solve,
    phase_line_search,
    phase_median_error,
    phase_pose_mano,
    phase_pose_xf,
    phase_refit,
    phase_root_update,
    phase_skel_transfer,
    phase_target_moments,
)
from slots import (
    OUT_FIT_ERROR,
    OUT_JOINTS,
    OUT_JOINT_ROTATIONS,
    OUT_MANO_JOINTS,
    OUT_ROOT,
    OUT_ROTATIONS,
    OUT_VERTICES,
    ArenaTable,
    TableCounts,
    TableSet,
)
from team import Block, Serial, sum_vec3


@inline(.always)
def _mano_out_joint[W: Int, A: AddressSpace](s_J: ScratchPtr[A], s_mano: ScratchPtr[A], tips: ImmI32Ptr, o: Int) -> Vec3[W]:
    var src = mano_openpose(o)
    return load_vec3[W](s_J, src) if src < MANO_JOINTS else load_vec3[W](s_mano, Int(tips[unsafe_offset=src - MANO_JOINTS]))


@inline(.always)
def _pose_mano_block[
    for_fit: Bool
](rots: ImmF32Ptr, wrist: ImmF32Ptr, out_a: F32Ptr, out_b: F32Ptr, arena: ImmF32Ptr, table: ArenaTable, c: TableCounts, n_total: Int, f0: Int):
    var t = TableSet(arena, table, c)
    var f = block_idx.x
    var tid = thread_idx.x
    var s_rot = stack_allocation[MANO_ROT_FLOATS, Float32, address_space=.SHARED]()
    var s_pf = stack_allocation[MANO_POSE_FEATURES, Float32, address_space=.SHARED]()
    var s_A = stack_allocation[MANO_JOINTS * 12, Float32, alignment=16, address_space=.SHARED]()
    var s_J = stack_allocation[MANO_JOINTS * 3, Float32, address_space=.SHARED]()
    var s_mano = stack_allocation[MANO_VERTS * 3, Float32, address_space=.SHARED]()
    var s_red = stack_allocation[24, Float32, address_space=.SHARED]()
    if tid < MANO_ROT_FLOATS:
        s_rot[unsafe_offset=tid] = rots[unsafe_offset=f * MANO_ROT_FLOATS + tid]
    barrier()
    phase_pose_mano[1, Block[256]](Block[256](s_red), t, s_rot, s_pf, s_A, s_J, s_mano)
    var w = load_vec3[1](wrist, f)
    comptime if for_fit:
        var tgt = out_a.unsafe_offset(f * (MID_VERTS * 3))
        var m2m_c = t.i32["mano_tri"]()
        var m2m_b = t.f32["mano_bary"]()
        for i in range(tid, MID_VERTS, 256):
            store_vec3[1](tgt, i, tet_point[1](s_mano, m2m_c, m2m_b, i))
        if tid < MANO_OUT_JOINTS:
            store_vec3[1](
                out_b.unsafe_offset(OUT_MANO_JOINTS * n_total + (f0 + f) * (MANO_OUT_JOINTS * 3)),
                tid,
                _mano_out_joint[1](s_J, s_mano, t.i32["tips"](), tid) + w,
            )
    else:
        var ov = out_a.unsafe_offset(f * (MANO_VERTS * 3))
        for v in range(tid, MANO_VERTS, 256):
            store_vec3[1](ov, v, load_vec3[1](s_mano, v) + w)
        if tid < MANO_OUT_JOINTS:
            store_vec3[1](out_b.unsafe_offset(f * (MANO_OUT_JOINTS * 3)), tid, _mano_out_joint[1](s_J, s_mano, t.i32["tips"](), tid) + w)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256))
def fr_target_kernel(
    rots: ImmF32Ptr,
    wrist: ImmF32Ptr,
    out_target: F32Ptr,
    out_packed: F32Ptr,
    arena: ImmF32Ptr,
    table: ArenaTable,
    c: TableCounts,
    n_total: Int32,
    f0: Int32,
):
    _pose_mano_block[True](rots, wrist, out_target, out_packed, arena, table, c, Int(n_total), Int(f0))


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256))
def mano_pose_kernel(rots: ImmF32Ptr, wrist: ImmF32Ptr, out_verts: F32Ptr, out_joints: F32Ptr, arena: ImmF32Ptr, table: ArenaTable, c: TableCounts):
    _pose_mano_block[False](rots, wrist, out_verts, out_joints, arena, table, c, 0, 0)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256))
def fr_skel_kernel(target: ImmF32Ptr, Rl_out: F32Ptr, root_out: F32Ptr, arena: ImmF32Ptr, table: ArenaTable, c: TableCounts):
    var t = TableSet(arena, table, c)
    var f = block_idx.x
    var tid = thread_idx.x
    var s_jpos = stack_allocation[NUM_JOINTS * 3, Float32, address_space=.SHARED]()
    var s_Hbuf = stack_allocation[NUM_JOINTS * 9, Float32, address_space=.SHARED]()
    var s_Rinit = stack_allocation[NUM_JOINTS * 9, Float32, address_space=.SHARED]()
    var s_Rworld = stack_allocation[NUM_JOINTS * 9, Float32, address_space=.SHARED]()
    var s_red = stack_allocation[24, Float32, address_space=.SHARED]()
    var rest = t.f32["rest"]()
    phase_skel_transfer[1, Block[256], False](
        Block[256](s_red),
        target.unsafe_offset(f * (MID_VERTS * 3)),
        t.i32["rbf_col"](),
        t.f32["rbf_val"](),
        t.cnt["rbf_nc"](),
        t.i32["rbf_c_seg"](),
        t.i32["rbf_c_start"](),
        t.i32["rbf_c_len"](),
        t.cnt["rs_nk"](),
        t.i32["rs_joint"](),
        t.i32["rs_seg_off"](),
        t.i32["rs_vid"](),
        rest,
        t.cnt["rs_nc"](),
        t.i32["rs_c_seg"](),
        t.i32["rs_c_start"](),
        t.i32["rs_c_len"](),
        rest,
        t.f32["bind"](),
        s_jpos,
        s_Hbuf,
        s_Rinit,
        s_Rworld,
    )
    if tid < NUM_JOINTS:
        var R = load_mat3[1](s_Rworld, tid)
        store_mat3[1](Rl_out, f * NUM_JOINTS + tid, R if tid == 0 else load_mat3[1](s_Rworld, parent_id(tid)).tmul(R))
    if tid < 3:
        root_out[unsafe_offset=f * 3 + tid] = s_jpos[unsafe_offset=tid]


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256))
def fr_refit_kernel(target: ImmF32Ptr, Rl_io: F32Ptr, root_io: F32Ptr, arena: ImmF32Ptr, table: ArenaTable, c: TableCounts):
    var t = TableSet(arena, table, c)
    var f = block_idx.x
    var tid = thread_idx.x
    var tgt = target.unsafe_offset(f * (MID_VERTS * 3))
    var s_D = stack_allocation[NUM_JOINTS * 12, Float32, alignment=16, address_space=.SHARED]()
    var s_W = stack_allocation[NUM_JOINTS * 12, Float32, alignment=16, address_space=.SHARED]()
    var s_Rl = stack_allocation[NUM_JOINTS * 9, Float32, address_space=.SHARED]()
    var s_H = stack_allocation[REFIT_LEVEL_JOINTS * 9, Float32, address_space=.SHARED]()
    var s_red = stack_allocation[24, Float32, address_space=.SHARED]()
    var s_root = stack_allocation[3, Float32, address_space=.SHARED]()
    var s_meanT = stack_allocation[3, Float32, address_space=.SHARED]()
    if tid < NUM_JOINTS * 9:
        s_Rl[unsafe_offset=tid] = Rl_io[unsafe_offset=f * (NUM_JOINTS * 9) + tid]
    if tid < 3:
        s_root[unsafe_offset=tid] = root_io[unsafe_offset=f * 3 + tid]
    barrier()
    var team = Block[256](s_red)
    phase_refit[1](team, t, tgt, s_Rl, s_W, s_D, s_H, s_root)
    phase_pose_xf[1](team, s_Rl, t.f32["bind_lt"](), load_vec3[1](s_root, 0), t.f32["binv"](), s_W, s_D)
    var acc = Vec3f.zero()
    for v in range(tid, MID_VERTS, 256):
        acc = acc + load_vec3[1](tgt, v)
    var tot = sum_vec3[1](team, acc)
    if tid == 0:
        store_vec3[1](s_meanT, 0, tot)
    barrier()
    phase_root_update[1](team, t, s_D, s_meanT, s_root)
    if tid < NUM_JOINTS * 9:
        Rl_io[unsafe_offset=f * (NUM_JOINTS * 9) + tid] = s_Rl[unsafe_offset=tid]
    if tid < 3:
        root_io[unsafe_offset=f * 3 + tid] = s_root[unsafe_offset=tid]


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256))
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(2))
def fr_gn_kernel(target: ImmF32Ptr, Rl_io: F32Ptr, root_io: F32Ptr, fit_error_mm: F32Ptr, arena: ImmF32Ptr, table: ArenaTable, c: TableCounts):
    var t = TableSet(arena, table, c)
    var f = block_idx.x
    var tid = thread_idx.x
    var tgt = target.unsafe_offset(f * (MID_VERTS * 3))
    var s_D = stack_allocation[NUM_JOINTS * 12, Float32, alignment=16, address_space=.SHARED]()
    var s_big = stack_allocation[BIG_FLOATS, Float32, alignment=16, address_space=.SHARED]()
    var s_W = stack_allocation[NUM_JOINTS * 12, Float32, alignment=16, address_space=.SHARED]()
    var s_Rl = stack_allocation[NUM_JOINTS * 9, Float32, address_space=.SHARED]()
    var s_Nm = stack_allocation[NUM_JOINTS * 12, Float32, address_space=.SHARED]()
    var s_pairG = stack_allocation[NPAIR_MAX * 15, Float32, address_space=.SHARED]()
    var s_bone = stack_allocation[NUM_JOINTS * 6, Float32, address_space=.SHARED]()
    var s_rhs = stack_allocation[NUM_DOFS, Float32, address_space=.SHARED]()
    var s_delta = stack_allocation[NUM_DOFS, Float32, address_space=.SHARED]()
    var s_red = stack_allocation[48, Float32, address_space=.SHARED]()
    var s_hist = stack_allocation[256, UInt32, address_space=.SHARED]()
    var s_root = stack_allocation[3, Float32, address_space=.SHARED]()
    var s_meanT = stack_allocation[3, Float32, address_space=.SHARED]()
    var s_ints = stack_allocation[4, Int32, address_space=.SHARED]()
    if tid < NUM_JOINTS * 9:
        s_Rl[unsafe_offset=tid] = Rl_io[unsafe_offset=f * (NUM_JOINTS * 9) + tid]
    if tid < 3:
        s_root[unsafe_offset=tid] = root_io[unsafe_offset=f * 3 + tid]
    barrier()
    var team = Block[256](s_red)
    var s_A = s_big
    var s_L = s_big.unsafe_offset(t.cnt["chol_nblocks"]() * 9)
    var s_y = s_L.unsafe_offset(t.cnt["chol_nblocks"]() * 9)
    phase_target_moments[1](team, t, tgt, s_Nm, s_meanT)
    for _ in range(3):
        var rt = load_vec3[1](s_root, 0)
        phase_pose_xf[1](team, s_Rl, t.f32["bind_lt"](), rt, t.f32["binv"](), s_W, s_D)
        phase_gn_build[1](team, t, s_W, s_D, s_Nm, s_pairG, s_bone, s_A, s_rhs)
        phase_gn_solve[1](team, t, s_A, s_L, s_rhs, s_y, s_delta, s_ints)
        phase_line_search[1](team, t, tgt, rt, s_Rl, s_W, s_D, s_delta, s_big)
        phase_pose_xf[1](team, s_Rl, t.f32["bind_lt"](), rt, t.f32["binv"](), s_W, s_D)
        phase_root_update[1](team, t, s_D, s_meanT, s_root)
    phase_pose_xf[1](team, s_Rl, t.f32["bind_lt"](), load_vec3[1](s_root, 0), t.f32["binv"](), s_W, s_D)
    var med = phase_median_error[1](team, t, tgt, s_D, s_big, s_hist, s_ints)
    if tid == 0:
        fit_error_mm[unsafe_offset=f] = med[0]
    if tid < NUM_JOINTS * 9:
        Rl_io[unsafe_offset=f * (NUM_JOINTS * 9) + tid] = s_Rl[unsafe_offset=tid]
    if tid < 3:
        root_io[unsafe_offset=f * 3 + tid] = s_root[unsafe_offset=tid]


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](128))
def fr_out_kernel(
    Rl_in: ImmF32Ptr,
    root_in: ImmF32Ptr,
    wrist: ImmF32Ptr,
    fit_error_mm: ImmF32Ptr,
    out_packed: F32Ptr,
    arena: ImmF32Ptr,
    table: ArenaTable,
    c: TableCounts,
    n_total_i32: Int32,
    f0_i32: Int32,
):
    var t = TableSet(arena, table, c)
    var f = block_idx.x
    var g = Int(f0_i32) + f
    var nt = Int(n_total_i32)
    var tid = thread_idx.x
    var s_Rl = stack_allocation[NUM_JOINTS * 9, Float32, address_space=.SHARED]()
    var s_W = stack_allocation[NUM_JOINTS * 12, Float32, alignment=16, address_space=.SHARED]()
    var s_D = stack_allocation[NUM_JOINTS * 12, Float32, alignment=16, address_space=.SHARED]()
    var s_root = stack_allocation[3, Float32, address_space=.SHARED]()
    for i in range(tid, NUM_JOINTS * 9, 128):
        s_Rl[unsafe_offset=i] = Rl_in[unsafe_offset=f * (NUM_JOINTS * 9) + i]
    if tid < 3:
        var rc = root_in[unsafe_offset=f * 3 + tid] + wrist[unsafe_offset=f * 3 + tid]
        s_root[unsafe_offset=tid] = rc
        out_packed[unsafe_offset=OUT_ROOT * nt + g * 3 + tid] = rc
    barrier()
    if tid < NUM_JOINTS:
        var Wj = fk_rt_chain_f(s_Rl, t.f32["bindx_lt"](), load_vec3[1](s_root, 0), tid)
        store_xf[1](s_W, tid, Wj)
        store_xf[1](s_D, tid, Wj.mul(load_xf[1](t.f32["bindx_inv"](), tid)))
    barrier()
    var restx = t.f32["restx"]()
    var xn = t.i32["x_lbs_n"]()
    var xi = t.i32["x_lbs_idx"]()
    var xw = t.f32["x_lbs_w"]()
    var o_vert = out_packed.unsafe_offset(OUT_VERTICES * nt + g * (XLO_VERTS * 3))
    for v in range(tid, XLO_VERTS, 128):
        var rv = load_vec3[1](restx, v)
        var rec = Vec3f.zero()
        for s in range(Int(xn[unsafe_offset=v])):
            rec = rec + load_xf[1](s_D, Int(xi[unsafe_offset=v * LBS_K + s])).transform(rv).scale(xw[unsafe_offset=v * LBS_K + s])
        store_vec3[1](o_vert, v, rec)
    if tid < NUM_JOINTS:
        var Wj = load_xf[1](s_W, tid)
        store_vec3[1](out_packed.unsafe_offset(OUT_JOINTS * nt + g * (NUM_JOINTS * 3)), tid, Wj.t)
        store_mat3[1](out_packed.unsafe_offset(OUT_JOINT_ROTATIONS * nt + g * (NUM_JOINTS * 9)), tid, Wj.R)
        store_vec3[1](out_packed.unsafe_offset(OUT_ROTATIONS * nt + g * (NUM_JOINTS * 3)), tid, mat3_to_rotvec(load_mat3[1](s_Rl, tid)))
    if tid == 0:
        out_packed[unsafe_offset=OUT_FIT_ERROR * nt + g] = fit_error_mm[unsafe_offset=f]


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256))
def test_kabsch_svd3_kernel(H_in: ImmF32Ptr, R_out: F32Ptr, n_i32: Int32):
    var i = global_idx.x
    if i < Int(n_i32):
        store_mat3[1](R_out, i, kabsch_svd3[1](load_mat3[1](H_in, i)))


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256))
def test_mat3_to_rotvec_kernel(R_in: ImmF32Ptr, rv_out: F32Ptr, n_i32: Int32):
    var i = global_idx.x
    if i < Int(n_i32):
        store_vec3[1](rv_out, i, mat3_to_rotvec(load_mat3[1](R_in, i)))


# ---------------------------------------------------------------- CPU parallel driver (W = 16 / 8 / 1, Serial)


@inline(.always)
def cpu_worker_scratch_floats[W: Int](chol_nblocks: Int) -> Int:
    var base = MANO_VERTS * 3 + MID_VERTS * 3 + NUM_JOINTS * (9 + 12 + 12 + 12 + 6 + 3 + 9 + 9) + NUM_DOFS * 2 + 16
    var union_sz = max(NPAIR_MAX * 15 + (2 * chol_nblocks * 9 + NUM_DOFS), max(BIG_FLOATS, KEPT_VERTS + 64))
    return (base + union_sz) * W + 64


@inline(.always)
def _gather_wrist_rots[W: Int](rots: ImmF32Ptr, wrist: ImmF32Ptr, n_frames: Int, f0: Int, s_rot: F32Ptr) -> Vec3[W]:
    comptime F = SIMD[DType.float32, W]
    var wx = F(0.0)
    var wy = F(0.0)
    var wz = F(0.0)
    comptime for l in range(W):
        var fl = min(f0 + l, n_frames - 1)
        wx[l] = wrist[unsafe_offset=fl * 3]
        wy[l] = wrist[unsafe_offset=fl * 3 + 1]
        wz[l] = wrist[unsafe_offset=fl * 3 + 2]
    for e in range(MANO_ROT_FLOATS):
        var r = F(0.0)
        comptime for l in range(W):
            r[l] = rots[unsafe_offset=min(f0 + l, n_frames - 1) * MANO_ROT_FLOATS + e]
        lstore[W](s_rot, e, r)
    return Vec3[W](wx, wy, wz)


@inline(.always)
def _scatter_vec3[W: Int](dst: F32Ptr, f0: Int, valid: Int, stride: Int, idx: Int, v: Vec3[W]):
    for l in range(valid):
        var o = ((f0 + l) * stride + idx) * 3
        dst[unsafe_offset=o] = v.x[l]
        dst[unsafe_offset=o + 1] = v.y[l]
        dst[unsafe_offset=o + 2] = v.z[l]


@inline(.always)
def _lane_mat3[W: Int](m: Mat3[W], l: Int) -> Mat3f:
    return Mat3f(Vec3f(m.r0.x[l], m.r0.y[l], m.r0.z[l]), Vec3f(m.r1.x[l], m.r1.y[l], m.r1.z[l]), Vec3f(m.r2.x[l], m.r2.y[l], m.r2.z[l]))


def pose_mano_cpu[
    W: Int
](ctx: DeviceContext.CPU, n_threads: Int, t: TableSet, n_frames: Int, rots: ImmF32Ptr, wrist: ImmF32Ptr, out_verts: F32Ptr, out_joints: F32Ptr):
    var groups = ceildiv(n_frames, W)
    var nw = min(groups, n_threads)

    def worker(wid: Int) {imm}:
        var sc = List[Float32](length=(MANO_ROT_FLOATS + MANO_POSE_FEATURES + MANO_JOINTS * 15 + MANO_VERTS * 3) * W, fill=0.0)
        var s_rot = F32Ptr(unsafe_from_address=Int(sc.unsafe_ptr()))
        var s_pf = s_rot.unsafe_offset(MANO_ROT_FLOATS * W)
        var s_A = s_pf.unsafe_offset(MANO_POSE_FEATURES * W)
        var s_J = s_A.unsafe_offset(MANO_JOINTS * 12 * W)
        var s_mano = s_J.unsafe_offset(MANO_JOINTS * 3 * W)
        for g in range(wid, groups, nw):
            var f0 = g * W
            var valid = min(W, n_frames - f0)
            var wv = _gather_wrist_rots[W](rots, wrist, n_frames, f0, s_rot)
            phase_pose_mano[W, Serial](Serial(), t, s_rot, s_pf, s_A, s_J, s_mano)
            for o in range(MANO_OUT_JOINTS):
                _scatter_vec3[W](out_joints, f0, valid, MANO_OUT_JOINTS, o, _mano_out_joint[W](s_J, s_mano, t.i32["tips"](), o) + wv)
            for v in range(MANO_VERTS):
                _scatter_vec3[W](out_verts, f0, valid, MANO_VERTS, v, load_vec3[W](s_mano, v) + wv)
        _ = len(sc)

    sync_parallelize(worker, nw, ctx)


def fit_chunk_cpu[
    W: Int
](ctx: DeviceContext.CPU, n_threads: Int, ws_base: F32Ptr, t: TableSet, n_frames: Int, rots: ImmF32Ptr, wrist: ImmF32Ptr, out_packed: F32Ptr):
    var out_rot = out_packed.unsafe_offset(OUT_ROTATIONS * n_frames)
    var out_root = out_packed.unsafe_offset(OUT_ROOT * n_frames)
    var out_verts = out_packed.unsafe_offset(OUT_VERTICES * n_frames)
    var out_joints = out_packed.unsafe_offset(OUT_JOINTS * n_frames)
    var out_jrots = out_packed.unsafe_offset(OUT_JOINT_ROTATIONS * n_frames)
    var out_err = out_packed.unsafe_offset(OUT_FIT_ERROR * n_frames)
    var out_mano = out_packed.unsafe_offset(OUT_MANO_JOINTS * n_frames)
    var groups = ceildiv(n_frames, W)
    var nw = min(groups, n_threads)
    var per = cpu_worker_scratch_floats[W](t.cnt["chol_nblocks"]())
    var next_group = List[Int64](length=1, fill=0)
    var next_ptr = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(next_group.unsafe_ptr()))

    def worker(wid: Int) {imm}:
        var p = ws_base.unsafe_offset(wid * per)
        var s_mano = p
        p = p.unsafe_offset(MANO_VERTS * 3 * W)
        var s_tgt = p
        p = p.unsafe_offset(MID_VERTS * 3 * W)
        var s_Rl = p
        p = p.unsafe_offset(NUM_JOINTS * 9 * W)
        var s_W = p
        p = p.unsafe_offset(NUM_JOINTS * 12 * W)
        var s_D = p
        p = p.unsafe_offset(NUM_JOINTS * 12 * W)
        var s_Nm = p
        p = p.unsafe_offset(NUM_JOINTS * 12 * W)
        var s_bone = p
        p = p.unsafe_offset(NUM_JOINTS * 6 * W)
        var s_rhs = p
        p = p.unsafe_offset(NUM_DOFS * W)
        var s_delta = p
        p = p.unsafe_offset(NUM_DOFS * W)
        var s_jpos = p
        p = p.unsafe_offset(NUM_JOINTS * 3 * W)
        var s_Rinit = p
        p = p.unsafe_offset(NUM_JOINTS * 9 * W)
        var s_Rworld = p
        p = p.unsafe_offset(NUM_JOINTS * 9 * W)
        var s_root = p
        p = p.unsafe_offset(3 * W)
        var s_meanT = p
        p = p.unsafe_offset(3 * W)
        var s_union = p
        var s_pairG = s_union
        var s_A = s_pairG.unsafe_offset(NPAIR_MAX * 15 * W)
        var s_L = s_A.unsafe_offset(t.cnt["chol_nblocks"]() * 9 * W)
        var s_y = s_L.unsafe_offset(t.cnt["chol_nblocks"]() * 9 * W)
        var s_mrot = s_union
        var s_mpf = s_mrot.unsafe_offset(MANO_ROT_FLOATS * W)
        var s_mA = s_mpf.unsafe_offset(MANO_POSE_FEATURES * W)
        var s_mJ = s_mA.unsafe_offset(MANO_JOINTS * 12 * W)
        var d_i = Array[Int32, 4](fill=0)
        var d_u = Array[UInt32, 4](fill=0)
        var s_ints = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(d_i.unsafe_ptr()))
        var s_hist = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(d_u.unsafe_ptr()))
        var team = Serial()

        while True:
            var g = Int(Atomic[Int64].fetch_add[ordering=Ordering.RELAXED](next_ptr, Int64(1)))
            if g >= groups:
                break
            var f0 = g * W
            var valid = min(W, n_frames - f0)
            var wv = _gather_wrist_rots[W](rots, wrist, n_frames, f0, s_mrot)
            phase_pose_mano[W, Serial](team, t, s_mrot, s_mpf, s_mA, s_mJ, s_mano)
            for o in range(MANO_OUT_JOINTS):
                _scatter_vec3[W](out_mano, f0, valid, MANO_OUT_JOINTS, o, _mano_out_joint[W](s_mJ, s_mano, t.i32["tips"](), o) + wv)
            var m2m_c = t.i32["mano_tri"]()
            var m2m_b = t.f32["mano_bary"]()
            for i in range(MID_VERTS):
                store_vec3[W](s_tgt, i, tet_point[W](s_mano, m2m_c, m2m_b, i))
            var rest = t.f32["rest"]()
            phase_skel_transfer[W, Serial, False](
                team,
                s_tgt,
                t.i32["rbf_col"](),
                t.f32["rbf_val"](),
                t.cnt["rbf_nc"](),
                t.i32["rbf_c_seg"](),
                t.i32["rbf_c_start"](),
                t.i32["rbf_c_len"](),
                t.cnt["rs_nk"](),
                t.i32["rs_joint"](),
                t.i32["rs_seg_off"](),
                t.i32["rs_vid"](),
                rest,
                t.cnt["rs_nc"](),
                t.i32["rs_c_seg"](),
                t.i32["rs_c_start"](),
                t.i32["rs_c_len"](),
                rest,
                t.f32["bind"](),
                s_jpos,
                s_union,
                s_Rinit,
                s_Rworld,
            )
            store_mat3[W](s_Rl, 0, load_mat3[W](s_Rworld, 0))
            for j in range(1, NUM_JOINTS):
                store_mat3[W](s_Rl, j, load_mat3[W](s_Rworld, parent_id(j)).tmul(load_mat3[W](s_Rworld, j)))
            store_vec3[W](s_root, 0, load_vec3[W](s_jpos, 0))
            phase_refit[W](team, t, s_tgt, s_Rl, s_W, s_D, s_union, s_root)
            phase_pose_xf[W](team, s_Rl, t.f32["bind_lt"](), load_vec3[W](s_root, 0), t.f32["binv"](), s_W, s_D)
            phase_target_moments[W](team, t, s_tgt, s_Nm, s_meanT)
            phase_root_update[W](team, t, s_D, s_meanT, s_root)
            for _ in range(3):
                var rt = load_vec3[W](s_root, 0)
                phase_pose_xf[W](team, s_Rl, t.f32["bind_lt"](), rt, t.f32["binv"](), s_W, s_D)
                phase_gn_build[W](team, t, s_W, s_D, s_Nm, s_pairG, s_bone, s_A, s_rhs)
                phase_gn_solve[W](team, t, s_A, s_L, s_rhs, s_y, s_delta, s_ints)
                phase_line_search[W](team, t, s_tgt, rt, s_Rl, s_W, s_D, s_delta, s_union)
                phase_pose_xf[W](team, s_Rl, t.f32["bind_lt"](), rt, t.f32["binv"](), s_W, s_D)
                phase_root_update[W](team, t, s_D, s_meanT, s_root)
            var rf = load_vec3[W](s_root, 0)
            phase_pose_xf[W](team, s_Rl, t.f32["bind_lt"](), rf, t.f32["binv"](), s_W, s_D)
            var med = phase_median_error[W](team, t, s_tgt, s_D, s_union, s_hist, s_ints)
            var world_root = rf + wv
            phase_pose_xf[W](team, s_Rl, t.f32["bindx_lt"](), world_root, t.f32["bindx_inv"](), s_W, s_D)
            var restx = t.f32["restx"]()
            var xn = t.i32["x_lbs_n"]()
            var xi = t.i32["x_lbs_idx"]()
            var xw = t.f32["x_lbs_w"]()
            for v in range(XLO_VERTS):
                var rv = load_vec3[1](restx, v)
                var rec = Vec3[W].zero()
                for s in range(Int(xn[unsafe_offset=v])):
                    rec = rec + load_xf[W](s_D, Int(xi[unsafe_offset=v * LBS_K + s])).transform_scalar(rv.x, rv.y, rv.z).scale(
                        xw[unsafe_offset=v * LBS_K + s]
                    )
                _scatter_vec3[W](out_verts, f0, valid, XLO_VERTS, v, rec)
            for j in range(NUM_JOINTS):
                var Wj = load_xf[W](s_W, j)
                var Rlj = load_mat3[W](s_Rl, j)
                _scatter_vec3[W](out_joints, f0, valid, NUM_JOINTS, j, Wj.t)
                for l in range(valid):
                    store_mat3[1](out_jrots, (f0 + l) * NUM_JOINTS + j, _lane_mat3[W](Wj.R, l))
                    store_vec3[1](out_rot, (f0 + l) * NUM_JOINTS + j, mat3_to_rotvec(_lane_mat3[W](Rlj, l)))
            _scatter_vec3[W](out_root, f0, valid, 1, 0, world_root)
            for l in range(valid):
                out_err[unsafe_offset=f0 + l] = med[l]

    sync_parallelize(worker, nw, ctx)
    _ = len(next_group)


def test_kabsch_svd3_cpu(H_in: ImmF32Ptr, R_out: F32Ptr, n: Int):
    for i in range(n):
        store_mat3[1](R_out, i, kabsch_svd3[1](load_mat3[1](H_in, i)))


def test_mat3_to_rotvec_cpu(R_in: ImmF32Ptr, rv_out: F32Ptr, n: Int):
    for i in range(n):
        store_vec3[1](rv_out, i, mat3_to_rotvec(load_mat3[1](R_in, i)))
