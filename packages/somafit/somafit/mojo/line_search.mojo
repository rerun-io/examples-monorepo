"""Phase 6, single-source for CPU and GPU (`[W: Int, T: Team]`, as `phases.mojo`): the 5-way backtracking line search
along the Gauss-Newton step."""

from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.sys import is_gpu

from hand import LBS_K, MID_VERTS, NUM_JOINTS, fk_rt_chain_f, fk_xf_25_serial, parent_id
from math3d import (
    ImmF32Ptr,
    ImmI32Ptr,
    Mat3,
    ScratchPtr,
    Vec3,
    Vec3f,
    lload,
    load_mat3,
    load_vec3,
    load_xf,
    rodrigues_vec_to_mat,
    store_mat3,
    store_xf,
    xf_apply4_f,
)
from team import Team, warp_reduce_sum_f


# ---------------------------------------------------------------- Phase 6: 5-way backtracking line search


@inline(.always)
def phase_line_search[W: Int, T: Team](
    team: T,
    tgt: Pointer[Float32, _],
    rest: ImmF32Ptr,
    rest4: ImmF32Ptr,
    binv: ImmF32Ptr,
    bind_lt: ImmF32Ptr,
    dn: ImmI32Ptr,
    di: ImmI32Ptr,
    dw: ImmF32Ptr,
    l8n: ImmI32Ptr,
    l8i: ImmI32Ptr,
    l8w: ImmF32Ptr,
    l8_ngroups: Int,
    l8_grp_start: ImmI32Ptr,
    l8_grp_len: ImmI32Ptr,
    l8_grp_k: ImmI32Ptr,
    l8_grp_bones: ImmI32Ptr,
    root_t: Vec3[W],
    s_Rl: ScratchPtr[T.ADDR],
    s_W: ScratchPtr[T.ADDR],
    s_D: ScratchPtr[T.ADDR],
    s_delta: ScratchPtr[T.ADDR],
    s_big: ScratchPtr[T.ADDR],
    s_red: ScratchPtr[T.ADDR],
    s_ints: MutPointer[Int32, _, address_space=T.ADDR],
):
    """Single-pass 5-way line search: pre-step dense error vs 4 top-8 alpha candidates (1, 0.5, 0.25, 0.125)."""
    comptime F = SIMD[DType.float32, W]
    var tid = team.rank()
    var alphas: Array[Float32, 4] = [1.0, 0.5, 0.25, 0.125]

    var s_Rlc = s_big  # 4 * 25 * 9 * W
    var s_Dc = s_big.unsafe_offset((4 * NUM_JOINTS * 9) * W)  # 4 * 25 * 12 * W

    comptime if is_gpu():
        comptime assert W == 1 and T.ADDR == AddressSpace.SHARED
        var rt = Vec3f(rebind[Float32](root_t.x), rebind[Float32](root_t.y), rebind[Float32](root_t.z))
        # Build all 100 candidate local rotations in 1 round (threads 0..99)
        for idx in range(tid, 4 * NUM_JOINTS, T.SIZE):
            var ca = idx // NUM_JOINTS
            var j = idx - ca * NUM_JOINTS
            var alpha = alphas[ca]
            var wv = Vec3f(
                alpha * s_delta[unsafe_offset=j * 3 + 0],
                alpha * s_delta[unsafe_offset=j * 3 + 1],
                alpha * s_delta[unsafe_offset=j * 3 + 2],
            )
            var dR = rodrigues_vec_to_mat[1](wv)
            var Rn = dR.mul(load_xf[1](s_W, j).R)
            var p = parent_id(j)
            var Rloc = Rn if p == j else load_xf[1](s_W, p).R.tmul(Rn)
            store_mat3[1](s_Rlc, idx, Rloc)
        barrier()

        # Parallel FK + D for all 100 (ca, j) pairs (threads 0..99)
        for idx in range(tid, 4 * NUM_JOINTS, T.SIZE):
            var ca = idx // NUM_JOINTS
            var j = idx - ca * NUM_JOINTS
            var Wc = fk_rt_chain_f(s_Rlc.unsafe_offset(ca * NUM_JOINTS * 9), bind_lt, rt, j)
            store_xf[1](s_Dc, idx, Wc.mul(load_xf[1](binv, j)))
        barrier()

        # Single vertex pass: read rest4[v] and S[v] ONCE for pre-step dense + 4 top-8 candidates!
        var d0 = s_Dc
        var d1 = s_Dc.unsafe_offset(1 * NUM_JOINTS * 12)
        var d2 = s_Dc.unsafe_offset(2 * NUM_JOINTS * 12)
        var d3 = s_Dc.unsafe_offset(3 * NUM_JOINTS * 12)
        var e_pre: Float32 = 0.0
        var e0: Float32 = 0.0
        var e1: Float32 = 0.0
        var e2: Float32 = 0.0
        var e3: Float32 = 0.0
        for v in range(tid, MID_VERTS, T.SIZE):
            var x4 = rest4.unsafe_offset(v * 4).unsafe_load[width=4]()
            var x = x4[0]
            var y = x4[1]
            var z = x4[2]
            var tv = load_vec3[1](tgt, v)

            var rp = Vec3f.zero()
            var nd = Int(dn[unsafe_offset=v])
            for s in range(nd):
                var wt = dw[unsafe_offset=s * MID_VERTS + v]
                var bi = Int(di[unsafe_offset=s * MID_VERTS + v])
                rp = rp + xf_apply4_f(s_D, bi, x, y, z) * wt
            e_pre += (tv - rp).norm()

            var r0 = Vec3f.zero()
            var r1 = Vec3f.zero()
            var r2 = Vec3f.zero()
            var r3 = Vec3f.zero()
            var n8 = Int(l8n[unsafe_offset=v])
            for s in range(n8):
                var wt = l8w[unsafe_offset=s * MID_VERTS + v]
                var bi = Int(l8i[unsafe_offset=s * MID_VERTS + v])
                r0 = r0 + xf_apply4_f(d0, bi, x, y, z) * wt
                r1 = r1 + xf_apply4_f(d1, bi, x, y, z) * wt
                r2 = r2 + xf_apply4_f(d2, bi, x, y, z) * wt
                r3 = r3 + xf_apply4_f(d3, bi, x, y, z) * wt
            e0 += (tv - r0).norm()
            e1 += (tv - r1).norm()
            e2 += (tv - r2).norm()
            e3 += (tv - r3).norm()

        var w = tid >> 5
        var lane = tid & 31
        e_pre = warp_reduce_sum_f(e_pre)
        e0 = warp_reduce_sum_f(e0)
        e1 = warp_reduce_sum_f(e1)
        e2 = warp_reduce_sum_f(e2)
        e3 = warp_reduce_sum_f(e3)
        if lane == 0:
            s_red[unsafe_offset=w * 5 + 0] = e_pre
            s_red[unsafe_offset=w * 5 + 1] = e0
            s_red[unsafe_offset=w * 5 + 2] = e1
            s_red[unsafe_offset=w * 5 + 3] = e2
            s_red[unsafe_offset=w * 5 + 4] = e3
        barrier()

        if tid == 0:
            var totals = Array[Float32, 5](fill=0.0)
            comptime for m in range(5):
                var acc: Float32 = 0.0
                comptime for wi in range(8):
                    acc += s_red[unsafe_offset=wi * 5 + m]
                totals[m] = acc
            var best_e = totals[0]
            var best_idx: Int32 = -1
            comptime for a_it in range(4):
                if totals[a_it + 1] < best_e:
                    best_e = totals[a_it + 1]
                    best_idx = Int32(a_it)
            s_ints[unsafe_offset=0] = best_idx
        barrier()

        var best_idx = Int(s_ints[unsafe_offset=0])
        if best_idx >= 0 and tid < NUM_JOINTS:
            store_mat3[1](s_Rl, tid, load_mat3[1](s_Rlc, best_idx * NUM_JOINTS + tid))
        barrier()
    else:
        # CPU: build 4 candidate Rlc & Dc (using spare W buffer after Dc)
        var s_Wtmp = s_Dc.unsafe_offset((4 * NUM_JOINTS * 12) * W)
        var s_Rlc_g = rebind[ScratchPtr[AddressSpace.GENERIC]](s_Rlc)
        var s_Dc_g = rebind[ScratchPtr[AddressSpace.GENERIC]](s_Dc)
        var s_Wtmp_g = rebind[ScratchPtr[AddressSpace.GENERIC]](s_Wtmp)

        for a_it in range(4):
            var alpha = alphas[a_it]
            var rtry = s_Rlc_g.unsafe_offset((a_it * NUM_JOINTS * 9) * W)
            var dtry = s_Dc_g.unsafe_offset((a_it * NUM_JOINTS * 12) * W)
            for j in range(NUM_JOINTS):
                var wv = Vec3[W](
                    lload[W](s_delta, j * 3 + 0) * F(alpha),
                    lload[W](s_delta, j * 3 + 1) * F(alpha),
                    lload[W](s_delta, j * 3 + 2) * F(alpha),
                )
                var dR = rodrigues_vec_to_mat[W](wv)
                var Rn = dR.mul(load_xf[W](s_W, j).R)
                var p = parent_id(j)
                var Rloc = Rn if p == j else load_xf[W](s_W, p).R.tmul(Rn)
                store_mat3[W](rtry, j, Rloc)
            fk_xf_25_serial[W](rtry, bind_lt, root_t, binv, s_Wtmp_g, dtry)

        # Pre-step dense error (s_D is 19 KB -> 100% L1-resident; keeps ZMM register pressure low)
        var e_pre = F(0.0)
        for v in range(MID_VERTS):
            var bx = rest[unsafe_offset=v * 3 + 0]
            var by = rest[unsafe_offset=v * 3 + 1]
            var bz = rest[unsafe_offset=v * 3 + 2]
            var rp = Vec3[W].zero()
            var nd = Int(dn[unsafe_offset=v])
            for s in range(nd):
                var wt = dw[unsafe_offset=s * MID_VERTS + v]
                var bi = Int(di[unsafe_offset=s * MID_VERTS + v])
                rp = rp + load_xf[W](s_D, bi).transform_scalar(bx, by, bz).scale(wt)
            e_pre += (load_vec3[W](tgt, v) - rp).norm()

        # 4-way candidate top-8 error grouped by bone set (loads bone transforms once per group!)
        var d0 = s_Dc_g
        var d1 = s_Dc_g.unsafe_offset((1 * NUM_JOINTS * 12) * W)
        var d2 = s_Dc_g.unsafe_offset((2 * NUM_JOINTS * 12) * W)
        var d3 = s_Dc_g.unsafe_offset((3 * NUM_JOINTS * 12) * W)
        var e0 = F(0.0)
        var e1 = F(0.0)
        var e2 = F(0.0)
        var e3 = F(0.0)
        for g in range(l8_ngroups):
            var v0 = Int(l8_grp_start[unsafe_offset=g])
            var v1 = v0 + Int(l8_grp_len[unsafe_offset=g])
            var k = Int(l8_grp_k[unsafe_offset=g])
            var b0 = Int(l8_grp_bones[unsafe_offset=g * LBS_K + 0])
            if k == 1:
                var D0_0 = load_xf[W](d0, b0)
                var D1_0 = load_xf[W](d1, b0)
                var D2_0 = load_xf[W](d2, b0)
                var D3_0 = load_xf[W](d3, b0)
                for v in range(v0, v1):
                    var bx = rest[unsafe_offset=v * 3 + 0]
                    var by = rest[unsafe_offset=v * 3 + 1]
                    var bz = rest[unsafe_offset=v * 3 + 2]
                    var tv = load_vec3[W](tgt, v)
                    var w0 = l8w[unsafe_offset=v]
                    e0 += (tv - D0_0.transform_scalar(bx, by, bz).scale(w0)).norm()
                    e1 += (tv - D1_0.transform_scalar(bx, by, bz).scale(w0)).norm()
                    e2 += (tv - D2_0.transform_scalar(bx, by, bz).scale(w0)).norm()
                    e3 += (tv - D3_0.transform_scalar(bx, by, bz).scale(w0)).norm()
            elif k == 2:
                var b1 = Int(l8_grp_bones[unsafe_offset=g * LBS_K + 1])
                var D0_0 = load_xf[W](d0, b0)
                var D0_1 = load_xf[W](d0, b1)
                var D1_0 = load_xf[W](d1, b0)
                var D1_1 = load_xf[W](d1, b1)
                var D2_0 = load_xf[W](d2, b0)
                var D2_1 = load_xf[W](d2, b1)
                var D3_0 = load_xf[W](d3, b0)
                var D3_1 = load_xf[W](d3, b1)
                for v in range(v0, v1):
                    var bx = rest[unsafe_offset=v * 3 + 0]
                    var by = rest[unsafe_offset=v * 3 + 1]
                    var bz = rest[unsafe_offset=v * 3 + 2]
                    var tv = load_vec3[W](tgt, v)
                    var w0 = l8w[unsafe_offset=v]
                    var w1 = l8w[unsafe_offset=MID_VERTS + v]
                    e0 += (tv - (D0_0.transform_scalar(bx, by, bz).scale(w0) + D0_1.transform_scalar(bx, by, bz).scale(w1))).norm()
                    e1 += (tv - (D1_0.transform_scalar(bx, by, bz).scale(w0) + D1_1.transform_scalar(bx, by, bz).scale(w1))).norm()
                    e2 += (tv - (D2_0.transform_scalar(bx, by, bz).scale(w0) + D2_1.transform_scalar(bx, by, bz).scale(w1))).norm()
                    e3 += (tv - (D3_0.transform_scalar(bx, by, bz).scale(w0) + D3_1.transform_scalar(bx, by, bz).scale(w1))).norm()
            elif k == 3:
                var b1 = Int(l8_grp_bones[unsafe_offset=g * LBS_K + 1])
                var b2 = Int(l8_grp_bones[unsafe_offset=g * LBS_K + 2])
                var D0_0 = load_xf[W](d0, b0)
                var D0_1 = load_xf[W](d0, b1)
                var D0_2 = load_xf[W](d0, b2)
                var D1_0 = load_xf[W](d1, b0)
                var D1_1 = load_xf[W](d1, b1)
                var D1_2 = load_xf[W](d1, b2)
                var D2_0 = load_xf[W](d2, b0)
                var D2_1 = load_xf[W](d2, b1)
                var D2_2 = load_xf[W](d2, b2)
                var D3_0 = load_xf[W](d3, b0)
                var D3_1 = load_xf[W](d3, b1)
                var D3_2 = load_xf[W](d3, b2)
                for v in range(v0, v1):
                    var bx = rest[unsafe_offset=v * 3 + 0]
                    var by = rest[unsafe_offset=v * 3 + 1]
                    var bz = rest[unsafe_offset=v * 3 + 2]
                    var tv = load_vec3[W](tgt, v)
                    var w0 = l8w[unsafe_offset=v]
                    var w1 = l8w[unsafe_offset=MID_VERTS + v]
                    var w2 = l8w[unsafe_offset=2 * MID_VERTS + v]
                    e0 += (tv - (D0_0.transform_scalar(bx, by, bz).scale(w0) + D0_1.transform_scalar(bx, by, bz).scale(w1) + D0_2.transform_scalar(bx, by, bz).scale(w2))).norm()
                    e1 += (tv - (D1_0.transform_scalar(bx, by, bz).scale(w0) + D1_1.transform_scalar(bx, by, bz).scale(w1) + D1_2.transform_scalar(bx, by, bz).scale(w2))).norm()
                    e2 += (tv - (D2_0.transform_scalar(bx, by, bz).scale(w0) + D2_1.transform_scalar(bx, by, bz).scale(w1) + D2_2.transform_scalar(bx, by, bz).scale(w2))).norm()
                    e3 += (tv - (D3_0.transform_scalar(bx, by, bz).scale(w0) + D3_1.transform_scalar(bx, by, bz).scale(w1) + D3_2.transform_scalar(bx, by, bz).scale(w2))).norm()
            else:
                for v in range(v0, v1):
                    var bx = rest[unsafe_offset=v * 3 + 0]
                    var by = rest[unsafe_offset=v * 3 + 1]
                    var bz = rest[unsafe_offset=v * 3 + 2]
                    var tv = load_vec3[W](tgt, v)
                    var r0 = Vec3[W].zero()
                    var r1 = Vec3[W].zero()
                    var r2 = Vec3[W].zero()
                    var r3 = Vec3[W].zero()
                    for s in range(k):
                        var wt = l8w[unsafe_offset=s * MID_VERTS + v]
                        var bi = Int(l8_grp_bones[unsafe_offset=g * LBS_K + s])
                        r0 = r0 + load_xf[W](d0, bi).transform_scalar(bx, by, bz).scale(wt)
                        r1 = r1 + load_xf[W](d1, bi).transform_scalar(bx, by, bz).scale(wt)
                        r2 = r2 + load_xf[W](d2, bi).transform_scalar(bx, by, bz).scale(wt)
                        r3 = r3 + load_xf[W](d3, bi).transform_scalar(bx, by, bz).scale(wt)
                    e0 += (tv - r0).norm()
                    e1 += (tv - r1).norm()
                    e2 += (tv - r2).norm()
                    e3 += (tv - r3).norm()

        var best_e = e_pre
        var errs: Array[F, 4] = [e0, e1, e2, e3]
        for a_it in range(4):
            var imp = errs[a_it].lt(best_e)
            if imp.reduce_or():
                best_e = imp.select(errs[a_it], best_e)
                for j in range(NUM_JOINTS):
                    store_mat3[W](s_Rl, j, Mat3[W].select(imp, load_mat3[W](s_Rlc_g, a_it * NUM_JOINTS + j), load_mat3[W](s_Rl, j)))
