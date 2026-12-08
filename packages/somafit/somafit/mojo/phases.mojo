"""All 8 single-source CPU + GPU pipeline phases parameterized over `[W: Int, T: Team]`."""

from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier, syncwarp
from std.atomic import Atomic, Ordering
from std.math import abs, isfinite, sqrt
from std.memory import bitcast
from std.sys import is_gpu

from math3d import (
    KEPT_VERTS,
    MANO_JOINTS,
    MANO_POSE_FEATURES,
    MANO_VERTS,
    MID_VERTS,
    NUM_DOFS,
    NUM_JOINTS,
    REFIT_K,
    REFIT_LEVELS,
    ImmF32Ptr,
    ImmI32Ptr,
    Mat3,
    SE3,
    ScratchPtr,
    Vec3,
    Vec3f,
    fk_rt_chain_f,
    lload,
    load_mat3,
    load_vec3,
    load_xf,
    lstore,
    parent_id,
    polar_auto_from_cov,
    rodrigues_align_vectors,
    rodrigues_vec_to_mat,
    store_mat3,
    store_vec3,
    store_xf,
)
from slots import TableSet
from team import Team, sum_vec3, warp_sum


@inline(.always)
def _mat_to_arr[W: Int](m: Mat3[W]) -> Array[SIMD[DType.float32, W], 9]:
    return [m.r0.x, m.r0.y, m.r0.z, m.r1.x, m.r1.y, m.r1.z, m.r2.x, m.r2.y, m.r2.z]


@inline(.always)
def phase_pose_mano[
    W: Int, T: Team
](
    team: T,
    t: TableSet,
    s_rot: ScratchPtr[T.ADDR],
    s_pf: ScratchPtr[T.ADDR],
    s_A: ScratchPtr[T.ADDR],
    s_J: ScratchPtr[T.ADDR],
    s_mano: ScratchPtr[T.ADDR],
):
    """Phase 0: MANO FK, pose blend shapes and LBS, centred on the wrist joint."""
    comptime F = SIMD[DType.float32, W]
    var rank = team.rank()
    var shaped = t.f32["shaped"]()
    var mano_J = t.f32["mano_J"]()
    var posedirs_t = t.f32["mano_posedirs_t"]()
    var weights = t.f32["mano_weights"]()

    for f in range(rank, 5, T.SIZE):
        var R0 = load_mat3[W](s_rot, 0)
        var J0 = Vec3[W].splat_v(load_vec3[1](mano_J, 0))
        var G = SE3[W](R0, Vec3[W].zero())
        if f == 0:
            store_xf[W](s_A, 0, SE3[W](R0, -R0.mul_vec(J0)))
            store_vec3[W](s_J, 0, Vec3[W].zero())
        var Jp = J0
        for level in range(3):
            var j = 1 + 3 * f + level
            var Jj = Vec3[W].splat_v(load_vec3[1](mano_J, j))
            G = G.mul(SE3[W](load_mat3[W](s_rot, j), Jj - Jp))
            store_xf[W](s_A, j, SE3[W](G.R, G.t - G.R.mul_vec(Jj)))
            store_vec3[W](s_J, j, G.t)
            Jp = Jj

    for k in range(rank, MANO_POSE_FEATURES, T.SIZE):
        var d = k % 9
        var r = lload[W](s_rot, 9 + k)
        lstore[W](s_pf, k, r - F(1.0) if (d == 0 or d == 4 or d == 8) else r)
    team.sync()

    for i in range(rank, MANO_VERTS * 3, T.SIZE):
        var a0 = F(0.0)
        var a1 = F(0.0)
        var a2 = F(0.0)
        for k in range(0, MANO_POSE_FEATURES, 3):
            a0 += F(posedirs_t[unsafe_offset=(k + 0) * (MANO_VERTS * 3) + i]) * lload[W](s_pf, k + 0)
            a1 += F(posedirs_t[unsafe_offset=(k + 1) * (MANO_VERTS * 3) + i]) * lload[W](s_pf, k + 1)
            a2 += F(posedirs_t[unsafe_offset=(k + 2) * (MANO_VERTS * 3) + i]) * lload[W](s_pf, k + 2)
        lstore[W](s_mano, i, F(shaped[unsafe_offset=i]) + (a0 + a1 + a2))
    team.sync()

    for v in range(rank, MANO_VERTS, T.SIZE):
        var p = load_vec3[W](s_mano, v)
        var R = Mat3[W].zero()
        var tr = Vec3[W].zero()
        for j in range(MANO_JOINTS):
            var wt = weights[unsafe_offset=v * MANO_JOINTS + j]
            if wt != 0.0:
                var A = load_xf[W](s_A, j)
                var ws = F(wt)
                R = R + A.R * ws
                tr = tr + A.t * ws
        store_vec3[W](s_mano, v, SE3[W](R, tr).transform(p))
    team.sync()


@inline(.always)
def phase_pose_xf[
    W: Int, T: Team
](team: T, s_Rl: ScratchPtr[T.ADDR], bind_lt: ImmF32Ptr, root_t: Vec3[W], binv: ImmF32Ptr, s_W: ScratchPtr[T.ADDR], s_D: ScratchPtr[T.ADDR],):
    """World transforms W[25] and skinning deformations D[25] = W @ binv."""
    comptime if is_gpu():
        comptime assert W == 1
        var tid = team.rank()
        if tid < NUM_JOINTS:
            var Wj = fk_rt_chain_f(s_Rl, bind_lt, Vec3f(rebind[Float32](root_t.x), rebind[Float32](root_t.y), rebind[Float32](root_t.z)), tid)
            store_xf[1](s_W, tid, Wj)
            store_xf[1](s_D, tid, Wj.mul(load_xf[1](binv, tid)))
        barrier()
    else:
        var W0 = SE3[W](load_mat3[W](s_Rl, 0), root_t)
        store_xf[W](s_W, 0, W0)
        store_xf[W](s_D, 0, W0.mul(SE3[W].splat(load_xf[1](binv, 0))))
        for j in range(1, NUM_JOINTS):
            var Wj = load_xf[W](s_W, parent_id(j)).mul(SE3[W](load_mat3[W](s_Rl, j), Vec3[W].splat_v(load_vec3[1](bind_lt, j))))
            store_xf[W](s_W, j, Wj)
            store_xf[W](s_D, j, Wj.mul(SE3[W].splat(load_xf[1](binv, j))))


@inline(.always)
def _skel_nchild(j: Int) -> Int:
    return 5 if j == 0 else (0 if (j == 4 or j == 9 or j == 14 or j == 19 or j == 24) else 1)


@inline(.always)
def _skel_child(j: Int, idx: Int) -> Int:
    if j == 0:
        return 1 if idx == 0 else (5 if idx == 1 else (10 if idx == 2 else (15 if idx == 3 else 20)))
    return j + 1


@inline(.always)
def phase_skel_transfer[
    W: Int, T: Team, has_centered: Bool
](
    team: T,
    tgt: Pointer[Float32, _],
    reg_col: ImmI32Ptr,
    reg_val: ImmF32Ptr,
    reg_nc: Int,
    reg_c_seg: ImmI32Ptr,
    reg_c_start: ImmI32Ptr,
    reg_c_len: ImmI32Ptr,
    rs_nk: Int,
    rs_joint: ImmI32Ptr,
    rs_seg_off: ImmI32Ptr,
    rs_vid: ImmI32Ptr,
    rs_centered: ImmF32Ptr,
    rs_nc: Int,
    rs_c_seg: ImmI32Ptr,
    rs_c_start: ImmI32Ptr,
    rs_c_len: ImmI32Ptr,
    rest_c: ImmF32Ptr,
    bind_xf: ImmF32Ptr,
    s_jpos: ScratchPtr[T.ADDR],
    s_Hbuf: ScratchPtr[T.ADDR],
    s_Rinit: ScratchPtr[T.ADDR],
    s_Rworld: ScratchPtr[T.ADDR],
):
    """Phase 1: Joint position CSR regression + 2-stage rotation alignment (single-source CPU & GPU)."""
    comptime F = SIMD[DType.float32, W]
    var tid = team.rank()
    for i in range(tid, NUM_JOINTS * 3, T.SIZE):
        lstore[W](s_jpos, i, F(0.0))
    for i in range(tid, rs_nk * 9, T.SIZE):
        lstore[W](s_Hbuf, i, F(0.0))
    team.sync()

    for c in range(team.warp_id(), reg_nc, T.NWARPS):
        var j = Int(reg_c_seg[unsafe_offset=c])
        var s0 = Int(reg_c_start[unsafe_offset=c])
        var ln = Int(reg_c_len[unsafe_offset=c])
        var acc = Vec3[W].zero()
        for e in range(s0 + team.lane_id(), s0 + ln, T.WARP):
            acc = acc + load_vec3[W](tgt, Int(reg_col[unsafe_offset=e])).scale(reg_val[unsafe_offset=e])
        team.warp_add[3, W](s_jpos, j, [acc.x, acc.y, acc.z])
    team.sync()

    for c in range(team.warp_id(), rs_nc, T.NWARPS):
        var k = Int(rs_c_seg[unsafe_offset=c])
        var s0 = Int(rs_c_start[unsafe_offset=c])
        var ln = Int(rs_c_len[unsafe_offset=c])
        var j = Int(rs_joint[unsafe_offset=k])
        var jp = load_vec3[W](s_jpos, j)
        var bj = load_xf[1](bind_xf, j).t
        var H = Mat3[W].zero()
        for e in range(s0 + team.lane_id(), s0 + ln, T.WARP):
            var v = Int(rs_vid[unsafe_offset=e])
            var bv = load_vec3[1](rs_centered, e) if has_centered else (load_vec3[1](rest_c, v) - bj)
            H.add_outer(load_vec3[W](tgt, v) - jp, Vec3[W].splat_v(bv))
        team.warp_add[9, W](s_Hbuf, k, _mat_to_arr[W](H))
    team.sync()

    for k in range(tid, rs_nk, T.SIZE):
        var j = Int(rs_joint[unsafe_offset=k])
        var H = load_mat3[W](s_Hbuf, k)
        var e0 = Int(rs_seg_off[unsafe_offset=k])
        if Int(rs_seg_off[unsafe_offset=k + 1]) - e0 >= 2:
            var jp = load_vec3[W](s_jpos, j)
            var bj = load_xf[1](bind_xf, j).t
            var v0 = Int(rs_vid[unsafe_offset=e0])
            var v1 = Int(rs_vid[unsafe_offset=e0 + 1])
            var b0 = load_vec3[1](rs_centered, e0) if has_centered else (load_vec3[1](rest_c, v0) - bj)
            var b1 = load_vec3[1](rs_centered, e0 + 1) if has_centered else (load_vec3[1](rest_c, v1) - bj)
            H.add_cross_normal_outer(load_vec3[W](tgt, v0) - jp, load_vec3[W](tgt, v1) - jp, Vec3[W].splat_v(b0), Vec3[W].splat_v(b1))
        store_mat3[W](s_Rinit, j, polar_auto_from_cov[W](H, Mat3[W].eye(), False, 0.05, 1.0e-6))
    team.sync()

    for idx in range(tid, rs_nk, T.SIZE):
        var j = Int(rs_joint[unsafe_offset=idx])
        var Ri = load_mat3[W](s_Rinit, j)
        var bj = load_xf[1](bind_xf, j)
        var nc = _skel_nchild(j)
        var align_R: Mat3[W]
        if nc == 1:
            var ch = _skel_child(j, 0)
            align_R = rodrigues_align_vectors[W](
                load_vec3[W](s_jpos, ch) - load_vec3[W](s_jpos, j), Ri.mul_vec(Vec3[W].splat_v(load_xf[1](bind_xf, ch).t - bj.t))
            )
        else:
            var H = Mat3[W].zero()
            var a0 = Vec3[W].zero()
            var a1 = Vec3[W].zero()
            var b0 = Vec3[W].zero()
            var b1 = Vec3[W].zero()
            var jp = load_vec3[W](s_jpos, j)
            for c in range(nc):
                var ch = _skel_child(j, c)
                var ac = load_vec3[W](s_jpos, ch) - jp
                var bc = Ri.mul_vec(Vec3[W].splat_v(load_xf[1](bind_xf, ch).t - bj.t))
                H.add_outer(ac, bc)
                if c == 0:
                    a0 = ac
                    b0 = bc
                elif c == 1:
                    a1 = ac
                    b1 = bc
            if nc >= 2:
                H.add_cross_normal_outer(a0, a1, b0, b1)
            align_R = polar_auto_from_cov[W](H, Mat3[W].eye(), False, 0.05, 1.0e-6)
        store_mat3[W](s_Rworld, j, align_R.mul(Ri).mul(Mat3[W].splat(bj.R)))
    team.sync()

    for j in range(tid, NUM_JOINTS, T.SIZE):
        if _skel_nchild(j) == 0:
            store_mat3[W](s_Rworld, j, load_mat3[W](s_Rworld, parent_id(j)))
    team.sync()


@inline(.always)
def _refit_row[
    W: Int, A: AddressSpace
](t: TableSet, tgt: Pointer[Float32, _], s_D: ScratchPtr[A], Wj: SE3[W], t_inv: Vec3[W], r: Int) -> Tuple[Vec3[W], Vec3[W]]:
    var nrows = t.cnt["nrows"]()
    var vid = Int(t.i32["row_vid"]()[unsafe_offset=r])
    var rv = load_vec3[1](t.f32["rest"](), vid)
    var q = Vec3[W].zero()
    var c = Vec3[W].zero()
    var rsubw = t.f32["row_subw"]()
    var rsubi = t.i32["row_subi"]()
    var rnonw = t.f32["row_nonw"]()
    var rnoni = t.i32["row_noni"]()
    comptime for s in range(REFIT_K):
        var w = rsubw[unsafe_offset=s * nrows + r]
        if w != 0.0:
            q = q + load_xf[W](s_D, Int(rsubi[unsafe_offset=s * nrows + r])).transform_scalar(rv.x, rv.y, rv.z).scale(w)
        var wn = rnonw[unsafe_offset=s * nrows + r]
        if wn != 0.0:
            c = c + load_xf[W](s_D, Int(rnoni[unsafe_offset=s * nrows + r])).transform_scalar(rv.x, rv.y, rv.z).scale(wn)
    var sw = t.f32["row_sw"]()[unsafe_offset=r]
    return ((load_vec3[W](tgt, vid) - c) - Wj.t.scale(sw), Wj.R.tmul_vec(q) + t_inv.scale(sw))


@inline(.always)
def phase_refit[
    W: Int, T: Team
](
    team: T,
    t: TableSet,
    tgt: Pointer[Float32, _],
    s_Rl: ScratchPtr[T.ADDR],
    s_W: ScratchPtr[T.ADDR],
    s_D: ScratchPtr[T.ADDR],
    s_H: ScratchPtr[T.ADDR],
    s_root: ScratchPtr[T.ADDR],
):
    """Phase 2: 5-level hierarchical analytical refit (single-source CPU & GPU)."""
    comptime F = SIMD[DType.float32, W]
    var tid = team.rank()
    var lvl_joff = t.i32["lvl_joint_off"]()
    var lvl_joints = t.i32["lvl_joints"]()
    var lvl_jrow = t.i32["lvl_jrow_off"]()
    var lvl_coff = t.i32["lvl_chunk_off"]()
    var rc_seg = t.i32["rc_seg"]()
    var rc_start = t.i32["rc_start"]()
    var rc_len = t.i32["rc_len"]()

    for lvl in range(REFIT_LEVELS):
        phase_pose_xf[W](team, s_Rl, t.f32["bind_lt"](), load_vec3[W](s_root, 0), t.f32["binv"](), s_W, s_D)
        var g0 = Int(lvl_joff[unsafe_offset=lvl])
        var ng = Int(lvl_joff[unsafe_offset=lvl + 1]) - g0
        for i in range(tid, ng * 9, T.SIZE):
            lstore[W](s_H, i, F(0.0))
        team.sync()

        for c in range(Int(lvl_coff[unsafe_offset=lvl]) + team.warp_id(), Int(lvl_coff[unsafe_offset=lvl + 1]), T.NWARPS):
            var g = Int(rc_seg[unsafe_offset=c])
            var s0 = Int(rc_start[unsafe_offset=c])
            var ln = Int(rc_len[unsafe_offset=c])
            var Wj = load_xf[W](s_W, Int(lvl_joints[unsafe_offset=g]))
            var t_inv = -Wj.R.tmul_vec(Wj.t)
            var H = Mat3[W].zero()
            for r in range(s0 + team.lane_id(), s0 + ln, T.WARP):
                var pair = _refit_row[W](t, tgt, s_D, Wj, t_inv, r)
                H.add_outer(pair[0], pair[1])
            team.warp_add[9, W](s_H, g - g0, _mat_to_arr[W](H))
        team.sync()

        for jl in range(tid, ng, T.SIZE):
            var g = g0 + jl
            var j = Int(lvl_joints[unsafe_offset=g])
            var r0 = Int(lvl_jrow[unsafe_offset=g])
            var Hk = load_mat3[W](s_H, jl)
            var Wj = load_xf[W](s_W, j)
            if Int(lvl_jrow[unsafe_offset=g + 1]) - r0 >= 2:
                var t_inv = -Wj.R.tmul_vec(Wj.t)
                var p0 = _refit_row[W](t, tgt, s_D, Wj, t_inv, r0)
                var p1 = _refit_row[W](t, tgt, s_D, Wj, t_inv, r0 + 1)
                Hk.add_cross_normal_outer(p0[0], p1[0], p0[1], p1[1])
            var Rnew = polar_auto_from_cov[W](Hk, Wj.R, True, 0.05, 0.02)
            var p = parent_id(j)
            store_mat3[W](s_Rl, j, Rnew if p == j else load_xf[W](s_W, p).R.tmul(Rnew))
        team.sync()


@inline(.always)
def phase_root_update[W: Int, T: Team](team: T, t: TableSet, s_D: ScratchPtr[T.ADDR], s_meanT: ScratchPtr[T.ADDR], s_root: ScratchPtr[T.ADDR]):
    """Exact O(25) root translation update."""
    if team.rank() == 0:
        var id_mu = t.f32["mu"]()
        var cur = Vec3[W].zero()
        for a in range(NUM_JOINTS):
            var Da = load_xf[W](s_D, a)
            cur = (
                cur
                + Da.R.mul_vec(Vec3[W].splat(id_mu[unsafe_offset=a * 4], id_mu[unsafe_offset=a * 4 + 1], id_mu[unsafe_offset=a * 4 + 2]))
                + Da.t.scale(id_mu[unsafe_offset=a * 4 + 3])
            )
        store_vec3[W](s_root, 0, load_vec3[W](s_root, 0) + (load_vec3[W](s_meanT, 0) - cur).scale(1.0 / Float32(MID_VERTS)))
    team.sync()


@inline(.always)
def phase_target_moments[W: Int, T: Team](team: T, t: TableSet, tgt: Pointer[Float32, _], s_Nm: ScratchPtr[T.ADDR], s_meanT: ScratchPtr[T.ADDR]):
    """Phase 3: Per-bone target moments Nm[25, 12] and sum_v tgt[v] (single-source CPU & GPU)."""
    comptime F = SIMD[DType.float32, W]
    var tid = team.rank()
    for i in range(tid, NUM_JOINTS * 12, T.SIZE):
        lstore[W](s_Nm, i, F(0.0))
    team.sync()

    var rest = t.f32["rest"]()
    var bw_v = t.i32["bw_v"]()
    var bw_w = t.f32["bw_w"]()
    var seg = t.i32["bw_c_seg"]()
    var start = t.i32["bw_c_start"]()
    var clen = t.i32["bw_c_len"]()
    for c in range(team.warp_id(), t.cnt["bw_nc"](), T.NWARPS):
        var a = Int(seg[unsafe_offset=c])
        var s0 = Int(start[unsafe_offset=c])
        var ln = Int(clen[unsafe_offset=c])
        var m = Mat3[W].zero()
        var t1 = Vec3[W].zero()
        for e in range(s0 + team.lane_id(), s0 + ln, T.WARP):
            var v = Int(bw_v[unsafe_offset=e])
            var wtv = load_vec3[W](tgt, v).scale(bw_w[unsafe_offset=e])
            t1 = t1 + wtv
            m.add_outer(Vec3[W].splat_v(load_vec3[1](rest, v)), wtv)
        team.warp_add[12, W](s_Nm, a, [m.r0.x, m.r0.y, m.r0.z, m.r1.x, m.r1.y, m.r1.z, m.r2.x, m.r2.y, m.r2.z, t1.x, t1.y, t1.z])

    var acc = Vec3[W].zero()
    for v in range(tid, MID_VERTS, T.SIZE):
        acc = acc + load_vec3[W](tgt, v)
    var tot = sum_vec3[W](team, acc)
    if tid == 0:
        store_vec3[W](s_meanT, 0, tot)
    team.sync()


@inline(.always)
def phase_gn_build[
    W: Int, T: Team
](
    team: T,
    t: TableSet,
    s_W: ScratchPtr[T.ADDR],
    s_D: ScratchPtr[T.ADDR],
    s_Nm: ScratchPtr[T.ADDR],
    s_pairG: ScratchPtr[T.ADDR],
    s_bone: ScratchPtr[T.ADDR],
    s_A: ScratchPtr[T.ADDR],
    s_rhs: ScratchPtr[T.ADDR],
):
    """Phase 4: Exact 75x75 JtJ (139 sparse children-first 3x3 blocks, 1.1x diag) and Jte (single-source CPU & GPU)."""
    comptime F = SIMD[DType.float32, W]
    var tid = team.rank()
    for i in range(tid, t.cnt["chol_nblocks"]() * 9, T.SIZE):
        lstore[W](s_A, i, F(0.0))

    var id_mom = t.f32["moments"]()
    var pair_a = t.i32["pair_a"]()
    var pair_b = t.i32["pair_b"]()
    for p in range(tid, t.cnt["npairs"](), T.SIZE):
        var b = p * 10
        var m0 = F(id_mom[unsafe_offset=b + 0])
        var m1 = F(id_mom[unsafe_offset=b + 1])
        var m2 = F(id_mom[unsafe_offset=b + 2])
        var m3 = F(id_mom[unsafe_offset=b + 3])
        var m4 = F(id_mom[unsafe_offset=b + 4])
        var m5 = F(id_mom[unsafe_offset=b + 5])
        var m6 = F(id_mom[unsafe_offset=b + 6])
        var m7 = F(id_mom[unsafe_offset=b + 7])
        var m8 = F(id_mom[unsafe_offset=b + 8])
        var m9 = F(id_mom[unsafe_offset=b + 9])
        var Da = load_xf[W](s_D, Int(pair_a[unsafe_offset=p]))
        var Db = load_xf[W](s_D, Int(pair_b[unsafe_offset=p]))
        var mv = Vec3[W](m3, m6, m8)
        var Y = Da.R.mul(Mat3[W](Vec3[W](m0, m1, m2), Vec3[W](m1, m4, m5), Vec3[W](m2, m5, m7)))
        Y.add_outer(Da.t, mv)
        var y3 = Da.R.mul_vec(mv) + Da.t * m9
        var G = Y.mul_t(Db.R)
        G.add_outer(y3, Db.t)
        var dbm = Db.R.mul_vec(mv) + Db.t * m9
        var o = p * 5
        store_vec3[W](s_pairG, o + 0, G.r0)
        store_vec3[W](s_pairG, o + 1, G.r1)
        store_vec3[W](s_pairG, o + 2, G.r2)
        store_vec3[W](s_pairG, o + 3, y3)
        store_vec3[W](s_pairG, o + 4, dbm)
    team.sync()

    var binc_off = t.i32["binc_off"]()
    var binc_pair = t.i32["binc_pair"]()
    var binc_role = t.i32["binc_role"]()
    for a in range(tid, NUM_JOINTS, T.SIZE):
        var Da = load_xf[W](s_D, a)
        var nb = a * 4
        var Nm = Mat3[W](load_vec3[W](s_Nm, nb), load_vec3[W](s_Nm, nb + 1), load_vec3[W](s_Nm, nb + 2))
        var nt = load_vec3[W](s_Nm, nb + 3)
        var DN = Da.R.mul(Nm)
        var bn = Da.t.cross(nt)
        var tk = Vec3[W](DN.r1.z - DN.r2.y + bn.x, DN.r2.x - DN.r0.z + bn.y, DN.r0.y - DN.r1.x + bn.z)
        var ng = nt
        for e in range(Int(binc_off[unsafe_offset=a]), Int(binc_off[unsafe_offset=a + 1])):
            var go = Int(binc_pair[unsafe_offset=e]) * 5
            var role = Int(binc_role[unsafe_offset=e])
            if role == 2:
                ng = ng - load_vec3[W](s_pairG, go + 3)
            else:
                var g0 = load_vec3[W](s_pairG, go)
                var g1 = load_vec3[W](s_pairG, go + 1)
                var g2 = load_vec3[W](s_pairG, go + 2)
                var ax = Vec3[W](g1.z - g2.y, g2.x - g0.z, g0.y - g1.x)
                if role == 0:
                    tk = tk - ax
                    ng = ng - load_vec3[W](s_pairG, go + 4)
                else:
                    tk = tk + ax
                    ng = ng - load_vec3[W](s_pairG, go + 3)
        store_vec3[W](s_bone, a * 2, tk)
        store_vec3[W](s_bone, a * 2 + 1, ng)

    var blk_j = t.i32["blk_j"]()
    var blk_k = t.i32["blk_k"]()
    var blk_s = t.f32["blk_s"]()
    var blk_off = t.i32["blk_off"]()
    var blk_pair = t.i32["blk_pair"]()
    var blk_orient = t.i32["blk_orient"]()
    var blkc_blk = t.i32["blkc_blk"]()
    var blkc_start = t.i32["blkc_start"]()
    var blkc_len = t.i32["blkc_len"]()
    var b2s = t.i32["blk_to_chol_slot"]()
    for ch in range(tid, t.cnt["blkc_n"](), T.SIZE):
        var bk = Int(blkc_blk[unsafe_offset=ch])
        var e0 = Int(blkc_start[unsafe_offset=ch])
        var e1 = e0 + Int(blkc_len[unsafe_offset=ch])
        var j = Int(blk_j[unsafe_offset=bk])
        var k = Int(blk_k[unsafe_offset=bk])
        var Tm = Mat3[W].zero()
        var u = Vec3[W].zero()
        var ut = Vec3[W].zero()
        for e in range(e0, e1):
            var go = Int(blk_pair[unsafe_offset=e]) * 5
            var G = Mat3[W](load_vec3[W](s_pairG, go), load_vec3[W](s_pairG, go + 1), load_vec3[W](s_pairG, go + 2))
            var v0 = load_vec3[W](s_pairG, go + 3)
            var v1 = load_vec3[W](s_pairG, go + 4)
            if Int(blk_orient[unsafe_offset=e]) == 0:
                Tm = Tm + G
                u = u + v0
                ut = ut + v1
            else:
                Tm = Tm + G.T()
                u = u + v1
                ut = ut + v0
        var s = F(blk_s[unsafe_offset=bk]) if e0 == Int(blk_off[unsafe_offset=bk]) else F(0.0)
        var cj = load_xf[W](s_W, j).t
        var ck = load_xf[W](s_W, k).t
        var S = Tm
        S.add_outer(-u, ck)
        S.add_outer(-cj, ut)
        S.add_outer(cj * s, ck)
        var B = Mat3[W].eye() * (S.r0.x + S.r1.y + S.r2.z) - S.T()
        team.atomic_add[9, W](s_A, Int(b2s[unsafe_offset=bk]), _mat_to_arr[W](B))
    team.sync()

    var dslot = t.i32["chol_diag_slot"]()
    var sub_off = t.i32["sub_off"]()
    var sub_list = t.i32["sub_list"]()
    for j in range(tid, NUM_JOINTS, T.SIZE):
        var ds = Int(dslot[unsafe_offset=j])
        var D = load_mat3[W](s_A, ds)
        D.r0.x = D.r0.x * F(1.1)
        D.r1.y = D.r1.y * F(1.1)
        D.r2.z = D.r2.z * F(1.1)
        store_mat3[W](s_A, ds, D)
        var phi = Vec3[W].zero()
        var psi = Vec3[W].zero()
        for e in range(Int(sub_off[unsafe_offset=j]), Int(sub_off[unsafe_offset=j + 1])):
            var a = Int(sub_list[unsafe_offset=e])
            phi = phi + load_vec3[W](s_bone, a * 2)
            psi = psi + load_vec3[W](s_bone, a * 2 + 1)
        store_vec3[W](s_rhs, j, phi - load_xf[W](s_W, j).t.cross(psi))
    team.sync()


@inline(.always)
def phase_gn_solve[
    W: Int, T: Team
](
    team: T,
    t: TableSet,
    s_A: ScratchPtr[T.ADDR],
    s_L: ScratchPtr[T.ADDR],
    s_rhs: ScratchPtr[T.ADDR],
    s_y: ScratchPtr[T.ADDR],
    s_delta: ScratchPtr[T.ADDR],
    s_ints: MutPointer[Int32, _, address_space=T.ADDR],
):
    """Phase 5: Single-source 139-block children-first sparse 3x3 Cholesky (fused forward solve, warp back-solve)."""
    comptime F = SIMD[DType.float32, W]
    var tid = team.rank()
    var dslot = t.i32["chol_diag_slot"]()
    var col_off = t.i32["chol_col_off"]()
    var col_rows = t.i32["chol_col_rows"]()
    var col_slots = t.i32["chol_col_slots"]()
    var pair_off = t.i32["chol_pair_off"]()
    var pair_a = t.i32["chol_pair_a"]()
    var pair_b = t.i32["chol_pair_b"]()
    var dampings: Array[Float32, 5] = [0.0, 1.0e-6, 1.0e-4, 1.0e-2, 1.0]

    var diag_raw = F(0.0)
    var diag_scale = F(1.1920929e-7)
    var have_scale = False
    var solved = SIMD[DType.bool, W](fill=False)

    for d_it in range(5):
        var damp = dampings[d_it]
        if d_it > 0 and not have_scale:
            var diag_sum = F(0.0)
            for p in range(NUM_JOINTS):
                var D = load_mat3[W](s_A, Int(dslot[unsafe_offset=p]))
                diag_sum += abs(D.r0.x) + abs(D.r1.y) + abs(D.r2.z)
            diag_raw = diag_sum * F(1.0 / Float32(NUM_DOFS))
            diag_scale = max(diag_raw, F(1.1920929e-7))
            have_scale = True
        var can_try = (~solved) & (SIMD[DType.bool, W](fill=True) if damp == 0.0 else diag_raw.gt(1.1920929e-7))
        if not can_try.reduce_or():
            break
        var add_d = diag_scale * F(damp)
        var ok = SIMD[DType.bool, W](fill=True)

        for p in range(tid, NUM_JOINTS, T.SIZE):
            store_vec3[W](s_y, p, load_vec3[W](s_rhs, 24 - p))
        team.sync()

        for pj in range(NUM_JOINTS):
            var ds = Int(dslot[unsafe_offset=pj])
            var c0 = Int(col_off[unsafe_offset=pj])
            var c1 = Int(col_off[unsafe_offset=pj + 1])
            var ypj = Vec3[W].zero()
            if tid == 0 or c0 + tid < c1:
                var D = load_mat3[W](s_A, ds)
                D.r0.x += add_d
                D.r1.y += add_d
                D.r2.z += add_d
                for e in range(Int(pair_off[unsafe_offset=ds]), Int(pair_off[unsafe_offset=ds + 1])):
                    var L = load_mat3[W](s_L, Int(pair_a[unsafe_offset=e]))
                    D = D - L.mul_t(L)
                var g0 = D.r0.x.gt(0.0) & isfinite(D.r0.x)
                ok = ok & g0
                var inv0 = F(1.0) / sqrt(g0.select(D.r0.x, F(1.0)))
                var l10 = D.r1.x * inv0
                var l20 = D.r2.x * inv0
                var d11 = D.r1.y - l10 * l10
                var g1 = d11.gt(0.0) & isfinite(d11)
                ok = ok & g1
                var inv1 = F(1.0) / sqrt(g1.select(d11, F(1.0)))
                var l21 = (D.r2.y - l20 * l10) * inv1
                var d22 = D.r2.z - l20 * l20 - l21 * l21
                var g2 = d22.gt(0.0) & isfinite(d22)
                ok = ok & g2
                var inv2 = F(1.0) / sqrt(g2.select(d22, F(1.0)))
                var vy = load_vec3[W](s_y, pj)
                var y0 = vy.x * inv0
                var y1 = (vy.y - l10 * y0) * inv1
                var y2 = (vy.z - l20 * y0 - l21 * y1) * inv2
                ypj = Vec3[W](y0, y1, y2)
                if tid == 0:
                    store_mat3[W](s_L, ds, Mat3[W](Vec3[W](inv0, F(0.0), F(0.0)), Vec3[W](l10, inv1, F(0.0)), Vec3[W](l20, l21, inv2)))
                for ce in range(c0 + tid, c1, T.SIZE):
                    var s = Int(col_slots[unsafe_offset=ce])
                    var B = load_mat3[W](s_A, s)
                    for e in range(Int(pair_off[unsafe_offset=s]), Int(pair_off[unsafe_offset=s + 1])):
                        B = B - load_mat3[W](s_L, Int(pair_a[unsafe_offset=e])).mul_t(load_mat3[W](s_L, Int(pair_b[unsafe_offset=e])))
                    var o0 = B.r0.x * inv0
                    var o1 = (B.r0.y - l10 * o0) * inv1
                    var o2 = (B.r0.z - l20 * o0 - l21 * o1) * inv2
                    var o3 = B.r1.x * inv0
                    var o4 = (B.r1.y - l10 * o3) * inv1
                    var o5 = (B.r1.z - l20 * o3 - l21 * o4) * inv2
                    var o6 = B.r2.x * inv0
                    var o7 = (B.r2.y - l10 * o6) * inv1
                    var o8 = (B.r2.z - l20 * o6 - l21 * o7) * inv2
                    var Ls = Mat3[W](Vec3[W](o0, o1, o2), Vec3[W](o3, o4, o5), Vec3[W](o6, o7, o8))
                    store_mat3[W](s_L, s, Ls)
                    var pi = Int(col_rows[unsafe_offset=ce])
                    store_vec3[W](s_y, pi, load_vec3[W](s_y, pi) - Ls.mul_vec(ypj))
            team.sync()
            if tid == 0:
                store_vec3[W](s_y, pj, ypj)

        comptime if is_gpu():
            comptime assert W == 1
            if tid < 32:
                syncwarp()
                for p_rev in range(NUM_JOINTS):
                    var pj = 24 - p_rev
                    var sub = Vec3f.zero()
                    for ce in range(Int(col_off[unsafe_offset=pj]) + tid, Int(col_off[unsafe_offset=pj + 1]), 32):
                        sub = sub + load_mat3[1](s_L, Int(col_slots[unsafe_offset=ce])).tmul_vec(load_vec3[1](s_y, Int(col_rows[unsafe_offset=ce])))
                    var sx = warp_sum(sub.x)
                    var sy = warp_sum(sub.y)
                    var sz = warp_sum(sub.z)
                    if tid == 0:
                        var v = load_vec3[1](s_y, pj) - Vec3f(sx, sy, sz)
                        var Ld = load_mat3[1](s_L, Int(dslot[unsafe_offset=pj]))
                        var x2 = v.z * Ld.r2.z
                        var x1 = (v.y - Ld.r2.y * x2) * Ld.r1.y
                        var x0 = (v.x - Ld.r2.x * x2 - Ld.r1.x * x1) * Ld.r0.x
                        ok = ok & isfinite(x0) & isfinite(x1) & isfinite(x2)
                        store_vec3[1](s_y, pj, Vec3f(x0, x1, x2))
                    syncwarp()
                if tid == 0:
                    s_ints[unsafe_offset=0] = Int32(1 if (can_try & ok).reduce_and() else 0)
            barrier()
            if s_ints[unsafe_offset=0] != 0:
                if tid < NUM_JOINTS:
                    store_vec3[1](s_delta, 24 - tid, load_vec3[1](s_y, tid))
                solved = SIMD[DType.bool, W](fill=True)
                barrier()
                break
        else:
            for p_rev in range(NUM_JOINTS):
                var pj = 24 - p_rev
                var v = load_vec3[W](s_y, pj)
                for ce in range(Int(col_off[unsafe_offset=pj]), Int(col_off[unsafe_offset=pj + 1])):
                    v = v - load_mat3[W](s_L, Int(col_slots[unsafe_offset=ce])).tmul_vec(load_vec3[W](s_y, Int(col_rows[unsafe_offset=ce])))
                var Ld = load_mat3[W](s_L, Int(dslot[unsafe_offset=pj]))
                var x2 = v.z * Ld.r2.z
                var x1 = (v.y - Ld.r2.y * x2) * Ld.r1.y
                var x0 = (v.x - Ld.r2.x * x2 - Ld.r1.x * x1) * Ld.r0.x
                ok = ok & isfinite(x0) & isfinite(x1) & isfinite(x2)
                store_vec3[W](s_y, pj, Vec3[W](x0, x1, x2))
            var take = can_try & ok
            if take.reduce_or():
                var had = solved.reduce_or()
                for pj in range(NUM_JOINTS):
                    var j = 24 - pj
                    var prev = load_vec3[W](s_delta, j) if had else Vec3[W].zero()
                    store_vec3[W](s_delta, j, Vec3[W].select(take, load_vec3[W](s_y, pj), prev))
                solved = solved | take
            if solved.reduce_and():
                break

    var still_bad = ~solved
    if still_bad.reduce_or():
        if tid == 0:
            var has_scale = diag_raw.gt(1.1920929e-7)
            for pj in range(NUM_JOINTS):
                var j = 24 - pj
                var D = load_mat3[W](s_A, Int(dslot[unsafe_offset=pj]))
                var r = load_vec3[W](s_rhs, j)
                var f0 = r.x / abs(D.r0.x).gt(1.1920929e-7).select(D.r0.x, diag_scale)
                var f1 = r.y / abs(D.r1.y).gt(1.1920929e-7).select(D.r1.y, diag_scale)
                var f2 = r.z / abs(D.r2.z).gt(1.1920929e-7).select(D.r2.z, diag_scale)
                var fb = Vec3[W](
                    (has_scale & isfinite(f0)).select(f0, F(0.0)),
                    (has_scale & isfinite(f1)).select(f1, F(0.0)),
                    (has_scale & isfinite(f2)).select(f2, F(0.0)),
                )
                store_vec3[W](s_delta, j, Vec3[W].select(still_bad, fb, load_vec3[W](s_delta, j)))
        team.sync()


@inline(.always)
def phase_line_search[
    W: Int, T: Team
](
    team: T,
    t: TableSet,
    tgt: Pointer[Float32, _],
    root_t: Vec3[W],
    s_Rl: ScratchPtr[T.ADDR],
    s_W: ScratchPtr[T.ADDR],
    s_D: ScratchPtr[T.ADDR],
    s_delta: ScratchPtr[T.ADDR],
    s_big: ScratchPtr[T.ADDR],
):
    """Phase 6: Single-source 5-way backtracking line search (dense pre-step vs 4 top-8 candidates)."""
    comptime F = SIMD[DType.float32, W]
    var tid = team.rank()
    var alphas: Array[Float32, 4] = [1.0, 0.5, 0.25, 0.125]
    var s_Rlc = s_big
    var s_Dc = s_big.unsafe_offset((4 * NUM_JOINTS * 9) * W)
    var s_Wtmp = s_Dc.unsafe_offset((4 * NUM_JOINTS * 12) * W)

    for idx in range(tid, 4 * NUM_JOINTS, T.SIZE):
        var ca = idx // NUM_JOINTS
        var j = idx - ca * NUM_JOINTS
        var Rn = rodrigues_vec_to_mat[W](load_vec3[W](s_delta, j).scale(alphas[ca])).mul(load_xf[W](s_W, j).R)
        var p = parent_id(j)
        store_mat3[W](s_Rlc, idx, Rn if p == j else load_xf[W](s_W, p).R.tmul(Rn))
    team.sync()

    var bind_lt = t.f32["bind_lt"]()
    var binv = t.f32["binv"]()
    comptime if is_gpu():
        comptime assert W == 1
        var rt = Vec3f(rebind[Float32](root_t.x), rebind[Float32](root_t.y), rebind[Float32](root_t.z))
        for idx in range(tid, 4 * NUM_JOINTS, T.SIZE):
            var ca = idx // NUM_JOINTS
            var j = idx - ca * NUM_JOINTS
            store_xf[1](s_Dc, idx, fk_rt_chain_f(s_Rlc.unsafe_offset(ca * NUM_JOINTS * 9), bind_lt, rt, j).mul(load_xf[1](binv, j)))
        barrier()
    else:
        for ca in range(4):
            phase_pose_xf[W](
                team, s_Rlc.unsafe_offset((ca * NUM_JOINTS * 9) * W), bind_lt, root_t, binv, s_Wtmp, s_Dc.unsafe_offset((ca * NUM_JOINTS * 12) * W)
            )

    var rest = t.f32["rest"]()
    var dn = t.i32["dn"]()
    var di = t.i32["di"]()
    var dw = t.f32["dw"]()
    var l8n = t.i32["l8n"]()
    var l8i = t.i32["l8i"]()
    var l8w = t.f32["l8w"]()
    var d0 = s_Dc
    var d1 = s_Dc.unsafe_offset((NUM_JOINTS * 12) * W)
    var d2 = s_Dc.unsafe_offset((2 * NUM_JOINTS * 12) * W)
    var d3 = s_Dc.unsafe_offset((3 * NUM_JOINTS * 12) * W)
    var ep = F(0.0)
    var e0 = F(0.0)
    var e1 = F(0.0)
    var e2 = F(0.0)
    var e3 = F(0.0)
    for v in range(tid, MID_VERTS, T.SIZE):
        var rv = load_vec3[1](rest, v)
        var tv = load_vec3[W](tgt, v)
        var rp = Vec3[W].zero()
        for s in range(Int(dn[unsafe_offset=v])):
            rp = rp + load_xf[W](s_D, Int(di[unsafe_offset=s * MID_VERTS + v])).transform_scalar(rv.x, rv.y, rv.z).scale(
                dw[unsafe_offset=s * MID_VERTS + v]
            )
        ep += (tv - rp).norm()
        var r0 = Vec3[W].zero()
        var r1 = Vec3[W].zero()
        var r2 = Vec3[W].zero()
        var r3 = Vec3[W].zero()
        for s in range(Int(l8n[unsafe_offset=v])):
            var wt = l8w[unsafe_offset=s * MID_VERTS + v]
            var bi = Int(l8i[unsafe_offset=s * MID_VERTS + v])
            r0 = r0 + load_xf[W](d0, bi).transform_scalar(rv.x, rv.y, rv.z).scale(wt)
            r1 = r1 + load_xf[W](d1, bi).transform_scalar(rv.x, rv.y, rv.z).scale(wt)
            r2 = r2 + load_xf[W](d2, bi).transform_scalar(rv.x, rv.y, rv.z).scale(wt)
            r3 = r3 + load_xf[W](d3, bi).transform_scalar(rv.x, rv.y, rv.z).scale(wt)
        e0 += (tv - r0).norm()
        e1 += (tv - r1).norm()
        e2 += (tv - r2).norm()
        e3 += (tv - r3).norm()

    var totals = team.sum_arr[5, W]([ep, e0, e1, e2, e3])
    var best_e = totals[0]
    for ca in range(4):
        var imp = totals[ca + 1].lt(best_e)
        if imp.reduce_or():
            best_e = imp.select(totals[ca + 1], best_e)
            for j in range(tid, NUM_JOINTS, T.SIZE):
                store_mat3[W](s_Rl, j, Mat3[W].select(imp, load_mat3[W](s_Rlc, ca * NUM_JOINTS + j), load_mat3[W](s_Rl, j)))
    team.sync()


@inline(.always)
def phase_median_error[
    W: Int, T: Team
](
    team: T,
    t: TableSet,
    tgt: Pointer[Float32, _],
    s_D: ScratchPtr[T.ADDR],
    s_big: ScratchPtr[T.ADDR],
    s_hist: MutPointer[UInt32, _, address_space=T.ADDR],
    s_ints: MutPointer[Int32, _, address_space=T.ADDR],
) -> SIMD[DType.float32, W]:
    """Phase 7: Exact median per-vertex top-8 LBS error (mm) over the 2,821 kept mid vertices."""
    var tid = team.rank()
    var s_ev = s_big.unsafe_bitcast[UInt32]()
    var rest = t.f32["rest"]()
    var kept_vids = t.i32["kept_vids"]()
    var l8n = t.i32["l8n"]()
    var l8i = t.i32["l8i"]()
    var l8w = t.f32["l8w"]()

    for i in range(tid, KEPT_VERTS, T.SIZE):
        var v = Int(kept_vids[unsafe_offset=i])
        var rv = load_vec3[1](rest, v)
        var rec = Vec3[W].zero()
        for s in range(Int(l8n[unsafe_offset=v])):
            rec = rec + load_xf[W](s_D, Int(l8i[unsafe_offset=s * MID_VERTS + v])).transform_scalar(rv.x, rv.y, rv.z).scale(
                l8w[unsafe_offset=s * MID_VERTS + v]
            )
        var bits = bitcast[DType.uint32, W]((load_vec3[W](tgt, v) - rec).norm())
        comptime if W == 1:
            s_ev[unsafe_offset=i] = bits[0]
        else:
            s_ev.unsafe_offset(i * W).unsafe_store(bits)

    comptime if is_gpu():
        comptime assert W == 1
        if tid == 0:
            s_ints[unsafe_offset=0] = 0
            s_ints[unsafe_offset=1] = Int32(KEPT_VERTS // 2)
        barrier()
        for pass_idx in range(4):
            var shift = UInt32(24 - pass_idx * 8)
            var pmask: UInt32 = UInt32(0) if pass_idx == 0 else ~((UInt32(1) << (shift + UInt32(8))) - UInt32(1))
            var cur = UInt32(s_ints[unsafe_offset=0])
            s_hist[unsafe_offset=tid] = UInt32(0)
            barrier()
            for i in range(tid, KEPT_VERTS, 256):
                var val = s_ev[unsafe_offset=i]
                if (val & pmask) == cur:
                    _ = Atomic[UInt32, scope="block"].fetch_add[ordering=Ordering.RELAXED](
                        s_hist.unsafe_offset(Int((val >> shift) & UInt32(0xFF))), UInt32(1)
                    )
            barrier()
            if tid == 0:
                var rem = Int(s_ints[unsafe_offset=1])
                var acc = 0
                for bkt in range(256):
                    var c = Int(s_hist[unsafe_offset=bkt])
                    if acc + c > rem:
                        s_ints[unsafe_offset=0] = Int32(cur | (UInt32(bkt) << shift))
                        s_ints[unsafe_offset=1] = Int32(rem - acc)
                        break
                    acc += c
            barrier()
        return SIMD[DType.float32, W](bitcast[.float32](UInt32(s_ints[unsafe_offset=0])) * 1000.0)
    else:
        var out_mm = SIMD[DType.float32, W](0.0)
        var hist = Array[Int32, 256](fill=0)
        for l in range(W):
            var cur = UInt32(0)
            var rem = KEPT_VERTS // 2
            for pass_idx in range(4):
                var shift = UInt32(24 - pass_idx * 8)
                var pmask: UInt32 = UInt32(0) if pass_idx == 0 else ~((UInt32(1) << (shift + UInt32(8))) - UInt32(1))
                for b in range(256):
                    hist[b] = 0
                for i in range(KEPT_VERTS):
                    var val = s_ev[unsafe_offset=i * W + l]
                    if (val & pmask) == cur:
                        hist[Int((val >> shift) & UInt32(0xFF))] += 1
                var acc = 0
                for b in range(256):
                    var c = Int(hist[b])
                    if acc + c > rem:
                        cur = cur | (UInt32(b) << shift)
                        rem -= acc
                        break
                    acc += c
            out_mm[l] = bitcast[.float32](cur) * 1000.0
        return out_mm
