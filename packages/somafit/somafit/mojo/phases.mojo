"""Shared single-source CPU + GPU pipeline phases parameterized over `[W: Int, T: Team]`: MANO posing, the skeleton
transfer, the refit and the target moments (the normal equations: `normal_equations.mojo`; the line search:
`line_search.mojo`; the fit error: `median_error.mojo`).

Every phase runs on:
- GPU with `W = 1`, `T = Block[256]`, scratch in `AddressSpace.SHARED`, and
- CPU with `W = 16` (8 on macOS, 1 in tests), `T = Serial`, scratch in `AddressSpace.GENERIC`.
"""

from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.atomic import Atomic, Ordering
from std.sys import is_gpu

from hand import MANO_JOINTS, MANO_POSE_FEATURES, MANO_VERTS, MID_VERTS, NUM_JOINTS, REFIT_K, REFIT_LEVELS, fk_rt_chain_f, fk_xf_25_serial, parent_id
from math3d import (
    SE3,
    ImmF32Ptr,
    ImmI32Ptr,
    Mat3,
    Mat3f,
    SE3f,
    ScratchPtr,
    Vec3,
    Vec3f,
    lload,
    load_mat3,
    load_vec3,
    load_xf,
    lstore,
    polar_auto_from_cov,
    rodrigues_align_vectors,
    store_mat3,
    store_vec3,
    store_xf,
    xf_apply4_f,
)
from team import Team, warp_reduce_sum_f


# ---------------------------------------------------------------- Phase 0: MANO posed from its parameters


@inline(.always)
def phase_pose_mano[W: Int, T: Team](
    team: T,
    s_rot: ScratchPtr[T.ADDR],
    shaped: ImmF32Ptr,
    mano_J: ImmF32Ptr,
    posedirs_t: ImmF32Ptr,
    weights: ImmF32Ptr,
    s_pf: ScratchPtr[T.ADDR],
    s_A: ScratchPtr[T.ADDR],
    s_J: ScratchPtr[T.ADDR],
    s_mano: ScratchPtr[T.ADDR],
):
    """MANO posed from its 16 joint rotations as simplecv's MANOLayerNP poses it, centred on the wrist joint.

    `s_rot` holds the 16 row-major rotations (joint 0 the wrist's world rotation, the others relative to their parent);
    `shaped` and `mano_J` the identity's shaped vertices and rest joints. Pose blend shapes on the shaped vertices
    (`posedirs_t`, feature-major, times R - I of the 15 finger joints), then linear blend skinning with the joint
    transforms of the kinematic chain. Out: the skinning transforms `s_A` (3x4 rows, `store_xf`), the posed joints
    `s_J` and the posed vertices `s_mano`, all relative to the posed wrist joint. Ends synchronised.
    """
    comptime F = SIMD[DType.float32, W]
    var rank = team.rank()

    # 1. Forward kinematics, one finger chain per rank (5 chains of 3 joints); the root turns about the wrist joint, which
    #    stays at the origin. A_j = G_j with its translation moved so that A_j applied to a rest point skins it.
    for f in range(rank, 5, T.SIZE):
        var R0 = load_mat3[W](s_rot, 0)
        var J0 = Vec3[W].splat(mano_J[unsafe_offset=0], mano_J[unsafe_offset=1], mano_J[unsafe_offset=2])
        var G = SE3[W](R0, Vec3[W].zero())
        if f == 0:
            var rj0 = R0.mul_vec(J0)
            store_xf[W](s_A, 0, SE3[W](R0, Vec3[W](-rj0.x, -rj0.y, -rj0.z)))
            store_vec3[W](s_J, 0, Vec3[W].zero())
        var Jp = J0
        for level in range(3):
            var j = 1 + 3 * f + level
            var Jj = Vec3[W].splat(mano_J[unsafe_offset=j * 3 + 0], mano_J[unsafe_offset=j * 3 + 1], mano_J[unsafe_offset=j * 3 + 2])
            G = G.mul(SE3[W](load_mat3[W](s_rot, j), Jj - Jp))
            store_xf[W](s_A, j, SE3[W](G.R, G.t - G.R.mul_vec(Jj)))
            store_vec3[W](s_J, j, G.t)
            Jp = Jj

    # 2. Pose features: R - I of the finger joints.
    for k in range(rank, MANO_POSE_FEATURES, T.SIZE):
        var d = k % 9
        var r = lload[W](s_rot, 9 + k)
        if d == 0 or d == 4 or d == 8:
            r = r - F(1.0)
        lstore[W](s_pf, k, r)
    team.sync()

    # 3. Pose blend shapes, one vertex coordinate per rank (three partial sums: one per row of a rotation).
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

    # 4. Linear blend skinning in place: the weighted sum of the joint transforms, applied to the blended vertex.
    for v in range(rank, MANO_VERTS, T.SIZE):
        var p = load_vec3[W](s_mano, v)
        var R = Mat3[W].zero()
        var t = Vec3[W].zero()
        for j in range(MANO_JOINTS):
            var wt = weights[unsafe_offset=v * MANO_JOINTS + j]
            if wt != 0.0:
                var A = load_xf[W](s_A, j)
                var ws = F(wt)
                R = Mat3[W](
                    R.m0 + A.R.m0 * ws, R.m1 + A.R.m1 * ws, R.m2 + A.R.m2 * ws,
                    R.m3 + A.R.m3 * ws, R.m4 + A.R.m4 * ws, R.m5 + A.R.m5 * ws,
                    R.m6 + A.R.m6 * ws, R.m7 + A.R.m7 * ws, R.m8 + A.R.m8 * ws,
                )
                t = t + A.t * ws
        store_vec3[W](s_mano, v, SE3[W](R, t).transform(p))
    team.sync()


# ---------------------------------------------------------------- Shared FK in 3x4 row-major layout


@inline(.always)
def phase_pose_xf[W: Int, T: Team](
    team: T,
    s_Rl: ScratchPtr[T.ADDR],
    bind_lt: ImmF32Ptr,
    root_t: Vec3[W],
    binv: ImmF32Ptr,
    s_W: ScratchPtr[T.ADDR],
    s_D: ScratchPtr[T.ADDR],
):
    """Compute world transforms W[25, 12] and skinning deformations D[25, 12] = W @ binv."""
    comptime if is_gpu():
        comptime assert W == 1
        var tid = team.rank()
        if tid < NUM_JOINTS:
            var rt = Vec3f(rebind[Float32](root_t.x), rebind[Float32](root_t.y), rebind[Float32](root_t.z))
            var Wj = fk_rt_chain_f(s_Rl, bind_lt, rt, tid)
            store_xf[1](s_W, tid, Wj)
            store_xf[1](s_D, tid, Wj.mul(load_xf[1](binv, tid)))
        barrier()
    else:
        fk_xf_25_serial[W](
            rebind[ScratchPtr[AddressSpace.GENERIC]](s_Rl),
            bind_lt,
            root_t,
            binv,
            rebind[ScratchPtr[AddressSpace.GENERIC]](s_W),
            rebind[ScratchPtr[AddressSpace.GENERIC]](s_D),
        )


# ---------------------------------------------------------------- Phase 1: Skeleton transfer (template & per-frame)


@inline(.always)
def _skel_nchild(j: Int) -> Int:
    if j == 0:
        return 5
    if j == 4 or j == 9 or j == 14 or j == 19 or j == 24:
        return 0
    return 1


@inline(.always)
def _skel_child(j: Int, idx: Int) -> Int:
    if j == 0:
        if idx == 0:
            return 1
        if idx == 1:
            return 5
        if idx == 2:
            return 10
        if idx == 3:
            return 15
        return 20
    return j + 1


@inline(.always)
def phase_skel_transfer[W: Int, T: Team, has_centered: Bool](
    team: T,
    tgt: Pointer[Float32, _],
    reg_off: ImmI32Ptr,
    reg_col: ImmI32Ptr,
    reg_val: ImmF32Ptr,
    reg_nchunks: Int,
    reg_c_seg: ImmI32Ptr,
    reg_c_start: ImmI32Ptr,
    reg_c_len: ImmI32Ptr,
    rs_nk: Int,
    rs_joint: ImmI32Ptr,
    rs_seg_off: ImmI32Ptr,
    rs_vid: ImmI32Ptr,
    rs_centered: ImmF32Ptr,
    rs_nchunks: Int,
    rs_c_seg: ImmI32Ptr,
    rs_c_start: ImmI32Ptr,
    rs_c_len: ImmI32Ptr,
    rest_for_centering: ImmF32Ptr,
    bind_xf: ImmF32Ptr,
    s_jpos: ScratchPtr[T.ADDR],
    s_Hbuf: ScratchPtr[T.ADDR],
    s_Rinit: ScratchPtr[T.ADDR],
    s_Rworld: ScratchPtr[T.ADDR],
):
    """Joint position CSR regression + 2-stage rotation alignment -> s_jpos[25, 3] and s_Rworld[25, 9]."""
    comptime F = SIMD[DType.float32, W]
    var tid = team.rank()

    comptime if is_gpu():
        comptime assert W == 1
        var lane = tid & 31
        var w = tid >> 5
        var nwarps = T.SIZE >> 5
        for i in range(tid, NUM_JOINTS * 3, T.SIZE):
            s_jpos[unsafe_offset=i] = 0.0
        for i in range(tid, rs_nk * 9, T.SIZE):
            s_Hbuf[unsafe_offset=i] = 0.0
        barrier()

        for c in range(w, reg_nchunks, nwarps):
            var j = Int(reg_c_seg[unsafe_offset=c])
            var s0 = Int(reg_c_start[unsafe_offset=c])
            var ln = Int(reg_c_len[unsafe_offset=c])
            var ax: Float32 = 0.0
            var ay: Float32 = 0.0
            var az: Float32 = 0.0
            for e in range(s0 + lane, s0 + ln, 32):
                var wt = reg_val[unsafe_offset=e]
                var v = Int(reg_col[unsafe_offset=e])
                ax += wt * tgt[unsafe_offset=v * 3 + 0]
                ay += wt * tgt[unsafe_offset=v * 3 + 1]
                az += wt * tgt[unsafe_offset=v * 3 + 2]
            ax = warp_reduce_sum_f(ax)
            ay = warp_reduce_sum_f(ay)
            az = warp_reduce_sum_f(az)
            if lane == 0:
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_jpos.unsafe_offset(j * 3 + 0), ax)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_jpos.unsafe_offset(j * 3 + 1), ay)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_jpos.unsafe_offset(j * 3 + 2), az)
        barrier()

        for c in range(w, rs_nchunks, nwarps):
            var k = Int(rs_c_seg[unsafe_offset=c])
            var s0 = Int(rs_c_start[unsafe_offset=c])
            var ln = Int(rs_c_len[unsafe_offset=c])
            var j = Int(rs_joint[unsafe_offset=k])
            var jp = load_vec3[1](s_jpos, j)
            var bj = Vec3f(
                bind_xf[unsafe_offset=j * 12 + 3],
                bind_xf[unsafe_offset=j * 12 + 7],
                bind_xf[unsafe_offset=j * 12 + 11],
            )
            var H = Mat3f.zero()
            for e in range(s0 + lane, s0 + ln, 32):
                var v = Int(rs_vid[unsafe_offset=e])
                var a = load_vec3[1](tgt, v) - jp
                var bv: Vec3f
                comptime if has_centered:
                    bv = load_vec3[1](rs_centered, e)
                else:
                    bv = load_vec3[1](rest_for_centering, v) - bj
                H.add_outer(a, bv)
            H.m0 = warp_reduce_sum_f(H.m0)
            H.m1 = warp_reduce_sum_f(H.m1)
            H.m2 = warp_reduce_sum_f(H.m2)
            H.m3 = warp_reduce_sum_f(H.m3)
            H.m4 = warp_reduce_sum_f(H.m4)
            H.m5 = warp_reduce_sum_f(H.m5)
            H.m6 = warp_reduce_sum_f(H.m6)
            H.m7 = warp_reduce_sum_f(H.m7)
            H.m8 = warp_reduce_sum_f(H.m8)
            if lane == 0:
                var base = k * 9
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Hbuf.unsafe_offset(base + 0), H.m0)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Hbuf.unsafe_offset(base + 1), H.m1)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Hbuf.unsafe_offset(base + 2), H.m2)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Hbuf.unsafe_offset(base + 3), H.m3)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Hbuf.unsafe_offset(base + 4), H.m4)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Hbuf.unsafe_offset(base + 5), H.m5)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Hbuf.unsafe_offset(base + 6), H.m6)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Hbuf.unsafe_offset(base + 7), H.m7)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Hbuf.unsafe_offset(base + 8), H.m8)
        barrier()

        if tid < rs_nk:
            var k = tid
            var j = Int(rs_joint[unsafe_offset=k])
            var H = load_mat3[1](s_Hbuf, k)
            var e0 = Int(rs_seg_off[unsafe_offset=k])
            var cnt = Int(rs_seg_off[unsafe_offset=k + 1]) - e0
            if cnt >= 2:
                var jp = load_vec3[1](s_jpos, j)
                var bj = Vec3f(
                    bind_xf[unsafe_offset=j * 12 + 3],
                    bind_xf[unsafe_offset=j * 12 + 7],
                    bind_xf[unsafe_offset=j * 12 + 11],
                )
                var v0 = Int(rs_vid[unsafe_offset=e0])
                var v1 = Int(rs_vid[unsafe_offset=e0 + 1])
                var a0 = load_vec3[1](tgt, v0) - jp
                var a1 = load_vec3[1](tgt, v1) - jp
                var b0: Vec3f
                var b1: Vec3f
                comptime if has_centered:
                    b0 = load_vec3[1](rs_centered, e0)
                    b1 = load_vec3[1](rs_centered, e0 + 1)
                else:
                    b0 = load_vec3[1](rest_for_centering, v0) - bj
                    b1 = load_vec3[1](rest_for_centering, v1) - bj
                H.add_cross_normal_outer(a0, a1, b0, b1)
            store_mat3[1](s_Rinit, j, polar_auto_from_cov[1](H, Mat3f.eye(), False, 0.05, 1.0e-6))
        barrier()
    else:
        for j in range(NUM_JOINTS):
            var e0 = Int(reg_off[unsafe_offset=j])
            var e1 = Int(reg_off[unsafe_offset=j + 1])
            var acc = Vec3[W].zero()
            for e in range(e0, e1):
                var wt = reg_val[unsafe_offset=e]
                var v = Int(reg_col[unsafe_offset=e])
                acc = acc + load_vec3[W](tgt, v).scale(wt)
            store_vec3[W](s_jpos, j, acc)

        for k in range(rs_nk):
            var j = Int(rs_joint[unsafe_offset=k])
            var e0 = Int(rs_seg_off[unsafe_offset=k])
            var e1 = Int(rs_seg_off[unsafe_offset=k + 1])
            var jp = load_vec3[W](s_jpos, j)
            var bj = Vec3f(
                bind_xf[unsafe_offset=j * 12 + 3],
                bind_xf[unsafe_offset=j * 12 + 7],
                bind_xf[unsafe_offset=j * 12 + 11],
            )
            var H = Mat3[W].zero()
            for e in range(e0, e1):
                var v = Int(rs_vid[unsafe_offset=e])
                var a = load_vec3[W](tgt, v) - jp
                var bv_s: Vec3f
                comptime if has_centered:
                    bv_s = load_vec3[1](rs_centered, e)
                else:
                    bv_s = load_vec3[1](rest_for_centering, v) - bj
                H.add_outer(a, Vec3[W].splat_v(bv_s))
            if e1 - e0 >= 2:
                var v0 = Int(rs_vid[unsafe_offset=e0])
                var v1 = Int(rs_vid[unsafe_offset=e0 + 1])
                var a0 = load_vec3[W](tgt, v0) - jp
                var a1 = load_vec3[W](tgt, v1) - jp
                var b0_s: Vec3f
                var b1_s: Vec3f
                comptime if has_centered:
                    b0_s = load_vec3[1](rs_centered, e0)
                    b1_s = load_vec3[1](rs_centered, e0 + 1)
                else:
                    b0_s = load_vec3[1](rest_for_centering, v0) - bj
                    b1_s = load_vec3[1](rest_for_centering, v1) - bj
                H.add_cross_normal_outer(a0, a1, Vec3[W].splat_v(b0_s), Vec3[W].splat_v(b1_s))
            store_mat3[W](s_Rinit, j, polar_auto_from_cov[W](H, Mat3[W].eye(), False, 0.05, 1.0e-6))

    # Stage 2: child alignment (100% shared [W, T]!)
    for idx in range(tid, rs_nk, T.SIZE):
        var j = Int(rs_joint[unsafe_offset=idx])
        var Ri = load_mat3[W](s_Rinit, j)
        var bj_xf = load_xf[1](bind_xf, j)
        var nc = _skel_nchild(j)
        var align_R: Mat3[W]
        if nc == 1:
            var ch = _skel_child(j, 0)
            var bch = load_xf[1](bind_xf, ch)
            var orig = Vec3[W].splat_v(bch.t - bj_xf.t)
            var src = Ri.mul_vec(orig)
            var tv = load_vec3[W](s_jpos, ch) - load_vec3[W](s_jpos, j)
            align_R = rodrigues_align_vectors[W](tv, src)
        else:
            var H = Mat3[W].zero()
            var a0 = Vec3[W].zero()
            var a1 = Vec3[W].zero()
            var b0 = Vec3[W].zero()
            var b1 = Vec3[W].zero()
            var jp = load_vec3[W](s_jpos, j)
            for c in range(nc):
                var ch = _skel_child(j, c)
                var bch = load_xf[1](bind_xf, ch)
                var ac = load_vec3[W](s_jpos, ch) - jp
                var bc = Ri.mul_vec(Vec3[W].splat_v(bch.t - bj_xf.t))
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
        store_mat3[W](s_Rworld, j, align_R.mul(Ri).mul(Mat3[W].splat(bj_xf.R)))
    team.sync()

    # Copy parent rotation to the 5 unskinned end joints (4, 9, 14, 19, 24)
    for j in range(tid, NUM_JOINTS, T.SIZE):
        if _skel_nchild(j) == 0:
            store_mat3[W](s_Rworld, j, load_mat3[W](s_Rworld, parent_id(j)))
    team.sync()


# ---------------------------------------------------------------- Phase 2: 5-level analytical refit + O(25) root update


@inline(.always)
def _refit_row_gpu(
    rest4: ImmF32Ptr,
    tgt: Pointer[Float32, _],
    s_D: ScratchPtr[AddressSpace.SHARED],
    Wj: SE3f,
    t_inv: Vec3f,
    row_vid: ImmI32Ptr,
    row_subw: ImmF32Ptr,
    row_subi: ImmI32Ptr,
    row_nonw: ImmF32Ptr,
    row_noni: ImmI32Ptr,
    row_sw: ImmF32Ptr,
    nrows: Int,
    r: Int,
) -> Tuple[Vec3f, Vec3f]:
    """Compute (tgt_v, src_v) for one refit row on GPU using float4 loads on rest4 and D."""
    var vid = Int(row_vid[unsafe_offset=r])
    var x4 = rest4.unsafe_offset(vid * 4).unsafe_load[width=4]()
    var x = x4[0]
    var y = x4[1]
    var z = x4[2]
    var q = Vec3f.zero()
    var c = Vec3f.zero()
    comptime for s in range(REFIT_K):
        var w = row_subw[unsafe_offset=s * nrows + r]
        if w != 0.0:
            q = q + xf_apply4_f(s_D, Int(row_subi[unsafe_offset=s * nrows + r]), x, y, z) * w
        var wn = row_nonw[unsafe_offset=s * nrows + r]
        if wn != 0.0:
            c = c + xf_apply4_f(s_D, Int(row_noni[unsafe_offset=s * nrows + r]), x, y, z) * wn
    var sw = row_sw[unsafe_offset=r]
    var src = Wj.R.tmul_vec(q) + t_inv * sw
    var tv = load_vec3[1](tgt, vid)
    var tgt_v = (tv - c) - Wj.t * sw
    return (tgt_v, src)


@inline(.always)
def phase_refit[W: Int, T: Team](
    team: T,
    tgt: Pointer[Float32, _],
    rest: ImmF32Ptr,
    rest4: ImmF32Ptr,
    binv: ImmF32Ptr,
    bind_lt: ImmF32Ptr,
    lvl_joint_off: ImmI32Ptr,
    lvl_joints: ImmI32Ptr,
    lvl_jrow_off: ImmI32Ptr,
    lvl_chunk_off: ImmI32Ptr,
    rc_seg: ImmI32Ptr,
    rc_start: ImmI32Ptr,
    rc_len: ImmI32Ptr,
    row_vid: ImmI32Ptr,
    row_subw: ImmF32Ptr,
    row_subi: ImmI32Ptr,
    row_nonw: ImmF32Ptr,
    row_noni: ImmI32Ptr,
    row_sw: ImmF32Ptr,
    nrows: Int,
    s_Rl: ScratchPtr[T.ADDR],
    s_W: ScratchPtr[T.ADDR],
    s_D: ScratchPtr[T.ADDR],
    s_H: ScratchPtr[T.ADDR],
    s_root_t: ScratchPtr[T.ADDR],
):
    """5-level hierarchical analytical refit."""
    var tid = team.rank()

    for lvl in range(REFIT_LEVELS):
        var root_t = load_vec3[W](s_root_t, 0)
        phase_pose_xf[W](team, s_Rl, bind_lt, root_t, binv, s_W, s_D)

        var g0 = Int(lvl_joint_off[unsafe_offset=lvl])
        var ng = Int(lvl_joint_off[unsafe_offset=lvl + 1]) - g0

        comptime if is_gpu():
            comptime assert W == 1 and T.ADDR == AddressSpace.SHARED
            var lane = tid & 31
            var w = tid >> 5
            var nwarps = T.SIZE >> 5
            var s_Ds = rebind[ScratchPtr[AddressSpace.SHARED]](s_D)

            for i in range(tid, ng * 9, T.SIZE):
                s_H[unsafe_offset=i] = 0.0
            barrier()

            var c0 = Int(lvl_chunk_off[unsafe_offset=lvl])
            var c1 = Int(lvl_chunk_off[unsafe_offset=lvl + 1])
            for c in range(c0 + w, c1, nwarps):
                var g = Int(rc_seg[unsafe_offset=c])
                var s0 = Int(rc_start[unsafe_offset=c])
                var ln = Int(rc_len[unsafe_offset=c])
                var j = Int(lvl_joints[unsafe_offset=g])
                var Wj = load_xf[1](s_W, j)
                var t_inv = Wj.R.tmul_vec(Wj.t) * Float32(-1.0)
                var H = Mat3f.zero()
                for r in range(s0 + lane, s0 + ln, 32):
                    var pair = _refit_row_gpu(
                        rest4, tgt, s_Ds, Wj, t_inv, row_vid, row_subw, row_subi, row_nonw, row_noni, row_sw, nrows, r
                    )
                    H.add_outer(pair[0], pair[1])
                H.m0 = warp_reduce_sum_f(H.m0)
                H.m1 = warp_reduce_sum_f(H.m1)
                H.m2 = warp_reduce_sum_f(H.m2)
                H.m3 = warp_reduce_sum_f(H.m3)
                H.m4 = warp_reduce_sum_f(H.m4)
                H.m5 = warp_reduce_sum_f(H.m5)
                H.m6 = warp_reduce_sum_f(H.m6)
                H.m7 = warp_reduce_sum_f(H.m7)
                H.m8 = warp_reduce_sum_f(H.m8)
                if lane == 0:
                    var base = (g - g0) * 9
                    _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_H.unsafe_offset(base + 0), H.m0)
                    _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_H.unsafe_offset(base + 1), H.m1)
                    _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_H.unsafe_offset(base + 2), H.m2)
                    _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_H.unsafe_offset(base + 3), H.m3)
                    _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_H.unsafe_offset(base + 4), H.m4)
                    _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_H.unsafe_offset(base + 5), H.m5)
                    _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_H.unsafe_offset(base + 6), H.m6)
                    _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_H.unsafe_offset(base + 7), H.m7)
                    _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_H.unsafe_offset(base + 8), H.m8)
            barrier()

            if tid < ng:
                var g = g0 + tid
                var j = Int(lvl_joints[unsafe_offset=g])
                var r0 = Int(lvl_jrow_off[unsafe_offset=g])
                var cnt = Int(lvl_jrow_off[unsafe_offset=g + 1]) - r0
                var Hk = load_mat3[1](s_H, tid)
                var Wj = load_xf[1](s_W, j)
                var t_inv = Wj.R.tmul_vec(Wj.t) * Float32(-1.0)
                if cnt >= 2:
                    var p0 = _refit_row_gpu(
                        rest4, tgt, s_Ds, Wj, t_inv, row_vid, row_subw, row_subi, row_nonw, row_noni, row_sw, nrows, r0
                    )
                    var p1 = _refit_row_gpu(
                        rest4, tgt, s_Ds, Wj, t_inv, row_vid, row_subw, row_subi, row_nonw, row_noni, row_sw, nrows, r0 + 1
                    )
                    Hk.add_cross_normal_outer(p0[0], p1[0], p0[1], p1[1])
                var Rnew = polar_auto_from_cov[1](Hk, Wj.R, True, 0.05, 0.02)
                var p = parent_id(j)
                if p == j:
                    store_mat3[1](s_Rl, j, Rnew)
                else:
                    store_mat3[1](s_Rl, j, load_xf[1](s_W, p).R.tmul(Rnew))
            barrier()
        else:
            for jl in range(ng):
                var g = g0 + jl
                var j = Int(lvl_joints[unsafe_offset=g])
                var r0 = Int(lvl_jrow_off[unsafe_offset=g])
                var r1 = Int(lvl_jrow_off[unsafe_offset=g + 1])
                var Wj = load_xf[W](s_W, j)
                var Rj = Wj.R
                var pj = Wj.t
                var t_inv = Rj.tmul_vec(pj).scale(-1.0)
                var H = Mat3[W].zero()
                var tgt0 = Vec3[W].zero()
                var src0 = Vec3[W].zero()
                var tgt1 = Vec3[W].zero()
                var src1 = Vec3[W].zero()
                for r in range(r0, r1):
                    var vid = Int(row_vid[unsafe_offset=r])
                    var bx = rest[unsafe_offset=vid * 3 + 0]
                    var by = rest[unsafe_offset=vid * 3 + 1]
                    var bz = rest[unsafe_offset=vid * 3 + 2]
                    var q = Vec3[W].zero()
                    var c_acc = Vec3[W].zero()
                    comptime for s in range(REFIT_K):
                        var wt = row_subw[unsafe_offset=s * nrows + r]
                        if wt != 0.0:
                            q = q + load_xf[W](s_D, Int(row_subi[unsafe_offset=s * nrows + r])).transform_scalar(bx, by, bz).scale(wt)
                        var wn = row_nonw[unsafe_offset=s * nrows + r]
                        if wn != 0.0:
                            c_acc = c_acc + load_xf[W](s_D, Int(row_noni[unsafe_offset=s * nrows + r])).transform_scalar(bx, by, bz).scale(wn)
                    var sw = row_sw[unsafe_offset=r]
                    var src = Rj.tmul_vec(q) + t_inv.scale(sw)
                    var tv = load_vec3[W](tgt, vid)
                    var tgt_v = (tv - c_acc) - pj.scale(sw)
                    H.add_outer(tgt_v, src)
                    if r == r0:
                        tgt0 = tgt_v
                        src0 = src
                    elif r == r0 + 1:
                        tgt1 = tgt_v
                        src1 = src
                if r1 - r0 >= 2:
                    H.add_cross_normal_outer(tgt0, tgt1, src0, src1)
                var Rnew = polar_auto_from_cov[W](H, Rj, True, 0.05, 0.02)
                var p = parent_id(j)
                if p == j:
                    store_mat3[W](s_Rl, j, Rnew)
                else:
                    store_mat3[W](s_Rl, j, load_xf[W](s_W, p).R.tmul(Rnew))


@inline(.always)
def phase_root_update_moments[W: Int, T: Team](
    team: T,
    id_mu: ImmF32Ptr,
    s_D: ScratchPtr[T.ADDR],
    s_meanT: ScratchPtr[T.ADDR],
    s_root_t: ScratchPtr[T.ADDR],
):
    """Exact O(25) root translation update: root_t += (sum_v tgt - sum_a D_a @ mu_a) / V."""
    if team.rank() == 0:
        var cur = Vec3[W].zero()
        for a in range(NUM_JOINTS):
            var mx = id_mu[unsafe_offset=a * 4 + 0]
            var my = id_mu[unsafe_offset=a * 4 + 1]
            var mz = id_mu[unsafe_offset=a * 4 + 2]
            var mw = id_mu[unsafe_offset=a * 4 + 3]
            var Da = load_xf[W](s_D, a)
            cur = cur + Da.R.mul_vec(Vec3[W].splat(mx, my, mz)) + Da.t.scale(mw)
        var invV: Float32 = 1.0 / Float32(MID_VERTS)
        var meanT = load_vec3[W](s_meanT, 0)
        var root_t = load_vec3[W](s_root_t, 0)
        store_vec3[W](s_root_t, 0, root_t + (meanT - cur).scale(invV))
    team.sync()


# ---------------------------------------------------------------- Phase 3: Once-per-frame target moments Nm[25, 12] + meanT[3]


@inline(.always)
def phase_target_moments[W: Int, T: Team](
    team: T,
    tgt: Pointer[Float32, _],
    rest: ImmF32Ptr,
    bw_off: ImmI32Ptr,
    bw_v: ImmI32Ptr,
    bw_w: ImmF32Ptr,
    bw_nchunks: Int,
    bw_c_seg: ImmI32Ptr,
    bw_c_start: ImmI32Ptr,
    bw_c_len: ImmI32Ptr,
    s_Nm: ScratchPtr[T.ADDR],
    s_meanT: ScratchPtr[T.ADDR],
):
    """Compute per-bone target moments Nm[25, 12] = [sum W r t^T (9), sum W t (3)] and sum_v tgt[v]."""
    var tid = team.rank()
    comptime if is_gpu():
        comptime assert W == 1
        var lane = tid & 31
        var w = tid >> 5
        var nwarps = T.SIZE >> 5
        for i in range(tid, NUM_JOINTS * 12, T.SIZE):
            s_Nm[unsafe_offset=i] = 0.0
        barrier()

        for c in range(w, bw_nchunks, nwarps):
            var a = Int(bw_c_seg[unsafe_offset=c])
            var s0 = Int(bw_c_start[unsafe_offset=c])
            var ln = Int(bw_c_len[unsafe_offset=c])
            var m0: Float32 = 0.0
            var m1: Float32 = 0.0
            var m2: Float32 = 0.0
            var m3: Float32 = 0.0
            var m4: Float32 = 0.0
            var m5: Float32 = 0.0
            var m6: Float32 = 0.0
            var m7: Float32 = 0.0
            var m8: Float32 = 0.0
            var t0: Float32 = 0.0
            var t1: Float32 = 0.0
            var t2: Float32 = 0.0
            for e in range(s0 + lane, s0 + ln, 32):
                var v = Int(bw_v[unsafe_offset=e])
                var wt = bw_w[unsafe_offset=e]
                var rx = rest[unsafe_offset=v * 3 + 0]
                var ry = rest[unsafe_offset=v * 3 + 1]
                var rz = rest[unsafe_offset=v * 3 + 2]
                var tx = tgt[unsafe_offset=v * 3 + 0]
                var ty = tgt[unsafe_offset=v * 3 + 1]
                var tz = tgt[unsafe_offset=v * 3 + 2]
                var wtx = wt * tx
                var wty = wt * ty
                var wtz = wt * tz
                m0 += rx * wtx
                m1 += rx * wty
                m2 += rx * wtz
                m3 += ry * wtx
                m4 += ry * wty
                m5 += ry * wtz
                m6 += rz * wtx
                m7 += rz * wty
                m8 += rz * wtz
                t0 += wtx
                t1 += wty
                t2 += wtz
            m0 = warp_reduce_sum_f(m0)
            m1 = warp_reduce_sum_f(m1)
            m2 = warp_reduce_sum_f(m2)
            m3 = warp_reduce_sum_f(m3)
            m4 = warp_reduce_sum_f(m4)
            m5 = warp_reduce_sum_f(m5)
            m6 = warp_reduce_sum_f(m6)
            m7 = warp_reduce_sum_f(m7)
            m8 = warp_reduce_sum_f(m8)
            t0 = warp_reduce_sum_f(t0)
            t1 = warp_reduce_sum_f(t1)
            t2 = warp_reduce_sum_f(t2)
            if lane == 0:
                var base = a * 12
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Nm.unsafe_offset(base + 0), m0)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Nm.unsafe_offset(base + 1), m1)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Nm.unsafe_offset(base + 2), m2)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Nm.unsafe_offset(base + 3), m3)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Nm.unsafe_offset(base + 4), m4)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Nm.unsafe_offset(base + 5), m5)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Nm.unsafe_offset(base + 6), m6)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Nm.unsafe_offset(base + 7), m7)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Nm.unsafe_offset(base + 8), m8)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Nm.unsafe_offset(base + 9), t0)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Nm.unsafe_offset(base + 10), t1)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_Nm.unsafe_offset(base + 11), t2)
    else:
        for a in range(NUM_JOINTS):
            var e0 = Int(bw_off[unsafe_offset=a])
            var e1 = Int(bw_off[unsafe_offset=a + 1])
            var m = Mat3[W].zero()
            var t1 = Vec3[W].zero()
            for e in range(e0, e1):
                var v = Int(bw_v[unsafe_offset=e])
                var wt = bw_w[unsafe_offset=e]
                var wtv = load_vec3[W](tgt, v).scale(wt)
                var rx = rest[unsafe_offset=v * 3 + 0]
                var ry = rest[unsafe_offset=v * 3 + 1]
                var rz = rest[unsafe_offset=v * 3 + 2]
                t1 = t1 + wtv
                m.m0 += wtv.x * rx
                m.m1 += wtv.y * rx
                m.m2 += wtv.z * rx
                m.m3 += wtv.x * ry
                m.m4 += wtv.y * ry
                m.m5 += wtv.z * ry
                m.m6 += wtv.x * rz
                m.m7 += wtv.y * rz
                m.m8 += wtv.z * rz
            var base = a * 12
            lstore[W](s_Nm, base + 0, m.m0)
            lstore[W](s_Nm, base + 1, m.m1)
            lstore[W](s_Nm, base + 2, m.m2)
            lstore[W](s_Nm, base + 3, m.m3)
            lstore[W](s_Nm, base + 4, m.m4)
            lstore[W](s_Nm, base + 5, m.m5)
            lstore[W](s_Nm, base + 6, m.m6)
            lstore[W](s_Nm, base + 7, m.m7)
            lstore[W](s_Nm, base + 8, m.m8)
            lstore[W](s_Nm, base + 9, t1.x)
            lstore[W](s_Nm, base + 10, t1.y)
            lstore[W](s_Nm, base + 11, t1.z)

    # Sum of target vertices for O(25) root translation updates
    var acc = Vec3[W].zero()
    for v in range(tid, MID_VERTS, T.SIZE):
        acc = acc + load_vec3[W](tgt, v)
    var s_tot = team.sum_vec3[W](acc)
    if tid == 0:
        store_vec3[W](s_meanT, 0, s_tot)
    team.sync()
