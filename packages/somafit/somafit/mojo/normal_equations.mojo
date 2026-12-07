"""The Gauss-Newton normal equations and their solve, single-source for CPU and GPU (`[W: Int, T: Team]`, as
`phases.mojo`): Phase 4 assembles the exact pair-moment normal equations into 3x3 joint blocks; Phase 5 solves them with
a block LDL^T on the GPU (one frame per block) and the children-first 139-block sparse Cholesky on the CPU (W frames in
SIMD lanes)."""

from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from max.gpu.sync import barrier, syncwarp
from std.atomic import Atomic, Ordering
from std.math import abs, isfinite, sqrt
from std.sys import is_gpu

from hand import APACK, NBLK, NUM_DOFS, NUM_JOINTS
from math3d import (
    ImmF32Ptr,
    ImmI32Ptr,
    ImmU16Ptr,
    Mat3,
    Mat3f,
    ScratchPtr,
    Vec3,
    Vec3f,
    inv3_spd_f,
    lload,
    load_mat3,
    load_vec3,
    load_xf,
    lstore,
    store_mat3,
    store_vec3,
)
from team import Team, warp_xor_sum_f


@inline(.always)
def bcol(j: Int) -> Int:
    """Column-major packed lower block triangle offset of block column j (0..24)."""
    return j * NUM_JOINTS - (j * (j - 1)) // 2


@inline(.always)
def pidx(r: Int, c: Int) -> Int:
    """Index of lower-triangle entry (r, c) (r >= c) in packed 3x3 column-major block storage."""
    var i = r // 3
    var j = c // 3
    return 9 * (bcol(j) + i - j) + 3 * (r - 3 * i) + (c - 3 * j)




# ---------------------------------------------------------------- Phase 4: Exact pair-moment GN normal equations


@inline(.always)
def phase_gn_build[W: Int, T: Team](
    team: T,
    id_moments: ImmF32Ptr,
    npairs: Int,
    pair_a: ImmI32Ptr,
    pair_b: ImmI32Ptr,
    binc_off: ImmI32Ptr,
    binc_pair: ImmI32Ptr,
    binc_role: ImmI32Ptr,
    blk_j: ImmI32Ptr,
    blk_k: ImmI32Ptr,
    blk_s: ImmF32Ptr,
    blk_off: ImmI32Ptr,
    blk_pair: ImmI32Ptr,
    blk_orient: ImmI32Ptr,
    blkc_n: Int,
    blkc_blk: ImmI32Ptr,
    blkc_start: ImmI32Ptr,
    blkc_len: ImmI32Ptr,
    sub_off: ImmI32Ptr,
    sub_list: ImmI32Ptr,
    # CPU sparse Cholesky mapping (unused on GPU)
    nz_blks: ImmI32Ptr,
    n_nz_blks: Int,
    blk_to_chol_slot: ImmI32Ptr,
    chol_nblocks: Int,
    # Scratch
    s_W: ScratchPtr[T.ADDR],
    s_D: ScratchPtr[T.ADDR],
    s_Nm: ScratchPtr[T.ADDR],
    s_pairG: ScratchPtr[T.ADDR],
    s_bone: ScratchPtr[T.ADDR],
    s_A: ScratchPtr[T.ADDR],
    s_rhs: ScratchPtr[T.ADDR],
    damping_add: Float32,
):
    """Build exact 75x75 JtJ (1.1x diag) and Jte via O(npairs) 10-moments and block gather."""
    comptime F = SIMD[DType.float32, W]
    var tid = team.rank()

    comptime if is_gpu():
        for i in range(tid, APACK, T.SIZE):
            s_A[unsafe_offset=i] = 0.0
    else:
        for i in range(chol_nblocks * 9):
            lstore[W](s_A, i, F(0.0))

    # 1. Per-pair G_ab = D_a M_ab D_b^T (9), D_a m_ab (3), D_b m_ab (3) — 100% shared [W, T]!
    for p in range(tid, npairs, T.SIZE):
        var m0 = F(id_moments[unsafe_offset=p * 10 + 0])
        var m1 = F(id_moments[unsafe_offset=p * 10 + 1])
        var m2 = F(id_moments[unsafe_offset=p * 10 + 2])
        var m3 = F(id_moments[unsafe_offset=p * 10 + 3])
        var m4 = F(id_moments[unsafe_offset=p * 10 + 4])
        var m5 = F(id_moments[unsafe_offset=p * 10 + 5])
        var m6 = F(id_moments[unsafe_offset=p * 10 + 6])
        var m7 = F(id_moments[unsafe_offset=p * 10 + 7])
        var m8 = F(id_moments[unsafe_offset=p * 10 + 8])
        var m9 = F(id_moments[unsafe_offset=p * 10 + 9])

        var Da = load_xf[W](s_D, Int(pair_a[unsafe_offset=p]))
        var Db = load_xf[W](s_D, Int(pair_b[unsafe_offset=p]))

        # Y = Da (3x4) @ M (4x4 symmetric) -> 3x4
        var y00 = Da.R.m0 * m0 + Da.R.m1 * m1 + Da.R.m2 * m2 + Da.t.x * m3
        var y01 = Da.R.m0 * m1 + Da.R.m1 * m4 + Da.R.m2 * m5 + Da.t.x * m6
        var y02 = Da.R.m0 * m2 + Da.R.m1 * m5 + Da.R.m2 * m7 + Da.t.x * m8
        var y03 = Da.R.m0 * m3 + Da.R.m1 * m6 + Da.R.m2 * m8 + Da.t.x * m9

        var y10 = Da.R.m3 * m0 + Da.R.m4 * m1 + Da.R.m5 * m2 + Da.t.y * m3
        var y11 = Da.R.m3 * m1 + Da.R.m4 * m4 + Da.R.m5 * m5 + Da.t.y * m6
        var y12 = Da.R.m3 * m2 + Da.R.m4 * m5 + Da.R.m5 * m7 + Da.t.y * m8
        var y13 = Da.R.m3 * m3 + Da.R.m4 * m6 + Da.R.m5 * m8 + Da.t.y * m9

        var y20 = Da.R.m6 * m0 + Da.R.m7 * m1 + Da.R.m8 * m2 + Da.t.z * m3
        var y21 = Da.R.m6 * m1 + Da.R.m7 * m4 + Da.R.m8 * m5 + Da.t.z * m6
        var y22 = Da.R.m6 * m2 + Da.R.m7 * m5 + Da.R.m8 * m7 + Da.t.z * m8
        var y23 = Da.R.m6 * m3 + Da.R.m7 * m6 + Da.R.m8 * m8 + Da.t.z * m9

        var base = p * 15
        lstore[W](s_pairG, base + 0, y00 * Db.R.m0 + y01 * Db.R.m1 + y02 * Db.R.m2 + y03 * Db.t.x)
        lstore[W](s_pairG, base + 1, y00 * Db.R.m3 + y01 * Db.R.m4 + y02 * Db.R.m5 + y03 * Db.t.y)
        lstore[W](s_pairG, base + 2, y00 * Db.R.m6 + y01 * Db.R.m7 + y02 * Db.R.m8 + y03 * Db.t.z)
        lstore[W](s_pairG, base + 3, y10 * Db.R.m0 + y11 * Db.R.m1 + y12 * Db.R.m2 + y13 * Db.t.x)
        lstore[W](s_pairG, base + 4, y10 * Db.R.m3 + y11 * Db.R.m4 + y12 * Db.R.m5 + y13 * Db.t.y)
        lstore[W](s_pairG, base + 5, y10 * Db.R.m6 + y11 * Db.R.m7 + y12 * Db.R.m8 + y13 * Db.t.z)
        lstore[W](s_pairG, base + 6, y20 * Db.R.m0 + y21 * Db.R.m1 + y22 * Db.R.m2 + y23 * Db.t.x)
        lstore[W](s_pairG, base + 7, y20 * Db.R.m3 + y21 * Db.R.m4 + y22 * Db.R.m5 + y23 * Db.t.y)
        lstore[W](s_pairG, base + 8, y20 * Db.R.m6 + y21 * Db.R.m7 + y22 * Db.R.m8 + y23 * Db.t.z)
        lstore[W](s_pairG, base + 9, y03)
        lstore[W](s_pairG, base + 10, y13)
        lstore[W](s_pairG, base + 11, y23)
        lstore[W](s_pairG, base + 12, Db.R.m0 * m3 + Db.R.m1 * m6 + Db.R.m2 * m8 + Db.t.x * m9)
        lstore[W](s_pairG, base + 13, Db.R.m3 * m3 + Db.R.m4 * m6 + Db.R.m5 * m8 + Db.t.y * m9)
        lstore[W](s_pairG, base + 14, Db.R.m6 * m3 + Db.R.m7 * m6 + Db.R.m8 * m8 + Db.t.z * m9)
    team.sync()

    # 2. Per-bone torque/force contributions for Jte — 100% shared [W, T]!
    for a in range(tid, NUM_JOINTS, T.SIZE):
        var Da = load_xf[W](s_D, a)
        var nb = a * 12
        var n0 = lload[W](s_Nm, nb + 0)
        var n1 = lload[W](s_Nm, nb + 1)
        var n2 = lload[W](s_Nm, nb + 2)
        var n3 = lload[W](s_Nm, nb + 3)
        var n4 = lload[W](s_Nm, nb + 4)
        var n5 = lload[W](s_Nm, nb + 5)
        var n6 = lload[W](s_Nm, nb + 6)
        var n7 = lload[W](s_Nm, nb + 7)
        var n8 = lload[W](s_Nm, nb + 8)
        var nt = Vec3[W](lload[W](s_Nm, nb + 9), lload[W](s_Nm, nb + 10), lload[W](s_Nm, nb + 11))

        var x1 = Da.R.m0 * n1 + Da.R.m1 * n4 + Da.R.m2 * n7
        var x2 = Da.R.m0 * n2 + Da.R.m1 * n5 + Da.R.m2 * n8
        var x3 = Da.R.m3 * n0 + Da.R.m4 * n3 + Da.R.m5 * n6
        var x5 = Da.R.m3 * n2 + Da.R.m4 * n5 + Da.R.m5 * n8
        var x6 = Da.R.m6 * n0 + Da.R.m7 * n3 + Da.R.m8 * n6
        var x7 = Da.R.m6 * n1 + Da.R.m7 * n4 + Da.R.m8 * n7

        var bn = Da.t.cross(nt)
        var tk = Vec3[W](x5 - x7 + bn.x, x6 - x2 + bn.y, x1 - x3 + bn.z)
        var ng = nt

        var e0 = Int(binc_off[unsafe_offset=a])
        var e1 = Int(binc_off[unsafe_offset=a + 1])
        for e in range(e0, e1):
            var gb = Int(binc_pair[unsafe_offset=e]) * 15
            var role = Int(binc_role[unsafe_offset=e])
            if role == 2:
                ng = Vec3[W](
                    ng.x - lload[W](s_pairG, gb + 9),
                    ng.y - lload[W](s_pairG, gb + 10),
                    ng.z - lload[W](s_pairG, gb + 11),
                )
            else:
                var ax_x = lload[W](s_pairG, gb + 5) - lload[W](s_pairG, gb + 7)
                var ax_y = lload[W](s_pairG, gb + 6) - lload[W](s_pairG, gb + 2)
                var ax_z = lload[W](s_pairG, gb + 1) - lload[W](s_pairG, gb + 3)
                if role == 0:
                    tk = Vec3[W](tk.x - ax_x, tk.y - ax_y, tk.z - ax_z)
                    ng = Vec3[W](
                        ng.x - lload[W](s_pairG, gb + 12),
                        ng.y - lload[W](s_pairG, gb + 13),
                        ng.z - lload[W](s_pairG, gb + 14),
                    )
                else:
                    tk = Vec3[W](tk.x + ax_x, tk.y + ax_y, tk.z + ax_z)
                    ng = Vec3[W](
                        ng.x - lload[W](s_pairG, gb + 9),
                        ng.y - lload[W](s_pairG, gb + 10),
                        ng.z - lload[W](s_pairG, gb + 11),
                    )
        lstore[W](s_bone, a * 6 + 0, tk.x)
        lstore[W](s_bone, a * 6 + 1, tk.y)
        lstore[W](s_bone, a * 6 + 2, tk.z)
        lstore[W](s_bone, a * 6 + 3, ng.x)
        lstore[W](s_bone, a * 6 + 4, ng.y)
        lstore[W](s_bone, a * 6 + 5, ng.z)

    # 3. Assemble JtJ 3x3 blocks
    comptime if is_gpu():
        comptime assert W == 1
        for ch in range(tid, blkc_n, T.SIZE):
            var bk = Int(blkc_blk[unsafe_offset=ch])
            var e0 = Int(blkc_start[unsafe_offset=ch])
            var e1 = e0 + Int(blkc_len[unsafe_offset=ch])
            var j = Int(blk_j[unsafe_offset=bk])
            var k = Int(blk_k[unsafe_offset=bk])
            var Tm = Mat3f.zero()
            var u = Vec3f.zero()
            var ut = Vec3f.zero()
            for e in range(e0, e1):
                var gb = Int(blk_pair[unsafe_offset=e]) * 15
                var g0 = s_pairG[unsafe_offset=gb + 0]
                var g1 = s_pairG[unsafe_offset=gb + 1]
                var g2 = s_pairG[unsafe_offset=gb + 2]
                var g3 = s_pairG[unsafe_offset=gb + 3]
                var g4 = s_pairG[unsafe_offset=gb + 4]
                var g5 = s_pairG[unsafe_offset=gb + 5]
                var g6 = s_pairG[unsafe_offset=gb + 6]
                var g7 = s_pairG[unsafe_offset=gb + 7]
                var g8 = s_pairG[unsafe_offset=gb + 8]
                var g9 = s_pairG[unsafe_offset=gb + 9]
                var g10 = s_pairG[unsafe_offset=gb + 10]
                var g11 = s_pairG[unsafe_offset=gb + 11]
                var g12 = s_pairG[unsafe_offset=gb + 12]
                var g13 = s_pairG[unsafe_offset=gb + 13]
                var g14 = s_pairG[unsafe_offset=gb + 14]
                if Int(blk_orient[unsafe_offset=e]) == 0:
                    Tm.m0 += g0
                    Tm.m1 += g1
                    Tm.m2 += g2
                    Tm.m3 += g3
                    Tm.m4 += g4
                    Tm.m5 += g5
                    Tm.m6 += g6
                    Tm.m7 += g7
                    Tm.m8 += g8
                    u = Vec3f(u.x + g9, u.y + g10, u.z + g11)
                    ut = Vec3f(ut.x + g12, ut.y + g13, ut.z + g14)
                else:
                    Tm.m0 += g0
                    Tm.m1 += g3
                    Tm.m2 += g6
                    Tm.m3 += g1
                    Tm.m4 += g4
                    Tm.m5 += g7
                    Tm.m6 += g2
                    Tm.m7 += g5
                    Tm.m8 += g8
                    u = Vec3f(u.x + g12, u.y + g13, u.z + g14)
                    ut = Vec3f(ut.x + g9, ut.y + g10, ut.z + g11)

            var s: Float32 = blk_s[unsafe_offset=bk] if e0 == Int(blk_off[unsafe_offset=bk]) else Float32(0.0)
            var cj = Vec3f(s_W[unsafe_offset=j * 12 + 3], s_W[unsafe_offset=j * 12 + 7], s_W[unsafe_offset=j * 12 + 11])
            var ck = Vec3f(s_W[unsafe_offset=k * 12 + 3], s_W[unsafe_offset=k * 12 + 7], s_W[unsafe_offset=k * 12 + 11])
            var s00 = Tm.m0 - u.x * ck.x - cj.x * ut.x + s * cj.x * ck.x
            var s01 = Tm.m1 - u.x * ck.y - cj.x * ut.y + s * cj.x * ck.y
            var s02 = Tm.m2 - u.x * ck.z - cj.x * ut.z + s * cj.x * ck.z
            var s10 = Tm.m3 - u.y * ck.x - cj.y * ut.x + s * cj.y * ck.x
            var s11 = Tm.m4 - u.y * ck.y - cj.y * ut.y + s * cj.y * ck.y
            var s12 = Tm.m5 - u.y * ck.z - cj.y * ut.z + s * cj.y * ck.z
            var s20 = Tm.m6 - u.z * ck.x - cj.z * ut.x + s * cj.z * ck.x
            var s21 = Tm.m7 - u.z * ck.y - cj.z * ut.y + s * cj.z * ck.y
            var s22 = Tm.m8 - u.z * ck.z - cj.z * ut.z + s * cj.z * ck.z
            var tr = s00 + s11 + s22
            if j < k:
                # JtJ[3k+n, 3j+m] = tr*delta_mn - S[n, m] -> stored at block (k, j)
                var base = 9 * (bcol(j) + k - j)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_A.unsafe_offset(base + 0), tr - s00)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_A.unsafe_offset(base + 1), -s01)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_A.unsafe_offset(base + 2), -s02)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_A.unsafe_offset(base + 3), -s10)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_A.unsafe_offset(base + 4), tr - s11)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_A.unsafe_offset(base + 5), -s12)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_A.unsafe_offset(base + 6), -s20)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_A.unsafe_offset(base + 7), -s21)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_A.unsafe_offset(base + 8), tr - s22)
            else:
                var base = 9 * bcol(j)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_A.unsafe_offset(base + 0), tr - s00)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_A.unsafe_offset(base + 1), -s10)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_A.unsafe_offset(base + 2), -s20)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_A.unsafe_offset(base + 3), -s01)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_A.unsafe_offset(base + 4), tr - s11)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_A.unsafe_offset(base + 5), -s21)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_A.unsafe_offset(base + 6), -s02)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_A.unsafe_offset(base + 7), -s12)
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_A.unsafe_offset(base + 8), tr - s22)
        barrier()
    else:
        # CPU: assemble only the 137 non-empty blocks directly into 139-slot children-first sparse lower triangle!
        for nz_i in range(n_nz_blks):
            var bk = Int(nz_blks[unsafe_offset=nz_i])
            var slot = Int(blk_to_chol_slot[unsafe_offset=bk])
            var j = Int(blk_j[unsafe_offset=bk])
            var k = Int(blk_k[unsafe_offset=bk])
            var e0 = Int(blk_off[unsafe_offset=bk])
            var e1 = Int(blk_off[unsafe_offset=bk + 1])
            var Tm = Mat3[W].zero()
            var u = Vec3[W].zero()
            var ut = Vec3[W].zero()
            for e in range(e0, e1):
                var gb = Int(blk_pair[unsafe_offset=e]) * 15
                var g0 = lload[W](s_pairG, gb + 0)
                var g1 = lload[W](s_pairG, gb + 1)
                var g2 = lload[W](s_pairG, gb + 2)
                var g3 = lload[W](s_pairG, gb + 3)
                var g4 = lload[W](s_pairG, gb + 4)
                var g5 = lload[W](s_pairG, gb + 5)
                var g6 = lload[W](s_pairG, gb + 6)
                var g7 = lload[W](s_pairG, gb + 7)
                var g8 = lload[W](s_pairG, gb + 8)
                var g9 = lload[W](s_pairG, gb + 9)
                var g10 = lload[W](s_pairG, gb + 10)
                var g11 = lload[W](s_pairG, gb + 11)
                var g12 = lload[W](s_pairG, gb + 12)
                var g13 = lload[W](s_pairG, gb + 13)
                var g14 = lload[W](s_pairG, gb + 14)
                if Int(blk_orient[unsafe_offset=e]) == 0:
                    Tm.m0 += g0
                    Tm.m1 += g1
                    Tm.m2 += g2
                    Tm.m3 += g3
                    Tm.m4 += g4
                    Tm.m5 += g5
                    Tm.m6 += g6
                    Tm.m7 += g7
                    Tm.m8 += g8
                    u = Vec3[W](u.x + g9, u.y + g10, u.z + g11)
                    ut = Vec3[W](ut.x + g12, ut.y + g13, ut.z + g14)
                else:
                    Tm.m0 += g0
                    Tm.m1 += g3
                    Tm.m2 += g6
                    Tm.m3 += g1
                    Tm.m4 += g4
                    Tm.m5 += g7
                    Tm.m6 += g2
                    Tm.m7 += g5
                    Tm.m8 += g8
                    u = Vec3[W](u.x + g12, u.y + g13, u.z + g14)
                    ut = Vec3[W](ut.x + g9, ut.y + g10, ut.z + g11)
            var s = F(blk_s[unsafe_offset=bk])
            var cj = load_xf[W](s_W, j).t
            var ck = load_xf[W](s_W, k).t
            var s00 = Tm.m0 - u.x * ck.x - cj.x * ut.x + s * cj.x * ck.x
            var s01 = Tm.m1 - u.x * ck.y - cj.x * ut.y + s * cj.x * ck.y
            var s02 = Tm.m2 - u.x * ck.z - cj.x * ut.z + s * cj.x * ck.z
            var s10 = Tm.m3 - u.y * ck.x - cj.y * ut.x + s * cj.y * ck.x
            var s11 = Tm.m4 - u.y * ck.y - cj.y * ut.y + s * cj.y * ck.y
            var s12 = Tm.m5 - u.y * ck.z - cj.y * ut.z + s * cj.y * ck.z
            var s20 = Tm.m6 - u.z * ck.x - cj.z * ut.x + s * cj.z * ck.x
            var s21 = Tm.m7 - u.z * ck.y - cj.z * ut.y + s * cj.z * ck.y
            var s22 = Tm.m8 - u.z * ck.z - cj.z * ut.z + s * cj.z * ck.z
            var tr = s00 + s11 + s22
            # A_perm[pi=24-j, pj=24-k][m, n] = JtJ[3j+m, 3k+n] = tr*delta_mn - S[n, m]
            var d00 = (tr - s00) * F(1.1) if j == k else (tr - s00)
            var d11 = (tr - s11) * F(1.1) if j == k else (tr - s11)
            var d22 = (tr - s22) * F(1.1) if j == k else (tr - s22)
            store_mat3[W](s_A, slot, Mat3[W](d00, -s10, -s20, -s01, d11, -s21, -s02, -s12, d22))

    # 4. Assemble rhs (Jte) via subtree sums — 100% shared [W, T]!
    for j in range(tid, NUM_JOINTS, T.SIZE):
        var phi = Vec3[W].zero()
        var psi = Vec3[W].zero()
        var e0 = Int(sub_off[unsafe_offset=j])
        var e1 = Int(sub_off[unsafe_offset=j + 1])
        for e in range(e0, e1):
            var a = Int(sub_list[unsafe_offset=e])
            phi = Vec3[W](
                phi.x + lload[W](s_bone, a * 6 + 0),
                phi.y + lload[W](s_bone, a * 6 + 1),
                phi.z + lload[W](s_bone, a * 6 + 2),
            )
            psi = Vec3[W](
                psi.x + lload[W](s_bone, a * 6 + 3),
                psi.y + lload[W](s_bone, a * 6 + 4),
                psi.z + lload[W](s_bone, a * 6 + 5),
            )
        var cj = load_xf[W](s_W, j).t
        var r = phi - cj.cross(psi)
        lstore[W](s_rhs, j * 3 + 0, r.x)
        lstore[W](s_rhs, j * 3 + 1, r.y)
        lstore[W](s_rhs, j * 3 + 2, r.z)

    comptime if is_gpu():
        if tid < NUM_DOFS:
            var idx = pidx(tid, tid)
            s_A[unsafe_offset=idx] = s_A[unsafe_offset=idx] * Float32(1.1) + damping_add
        barrier()


# ---------------------------------------------------------------- Phase 5: 3x3 Block LDL^T (GPU) / 139-Block Sparse Cholesky (CPU)


@inline(.always)
def phase_gn_solve_gpu_once(
    pk_rc: ImmU16Ptr,
    s_A: ScratchPtr[AddressSpace.SHARED],
    s_rhs: ScratchPtr[AddressSpace.SHARED],
    s_delta: ScratchPtr[AddressSpace.SHARED],
    s_Dinv: ScratchPtr[AddressSpace.SHARED],
    s_ints: MutPointer[Int32, _, address_space=AddressSpace.SHARED],
    tid: Int,
) -> Bool:
    """In-place 3x3 block LDL^T solve on GPU (25 barriers total, all 256 threads active)."""
    var lane = tid & 31
    var w = tid >> 5
    if tid < NUM_DOFS:
        s_delta[unsafe_offset=tid] = s_rhs[unsafe_offset=tid]
    if tid == 0:
        s_ints[unsafe_offset=0] = 0
    barrier()

    for k in range(NUM_JOINTS):
        var piv = load_mat3[1](s_A, bcol(k))
        var inv_res = inv3_spd_f(piv)
        if not inv_res[0]:
            if tid == 0:
                s_ints[unsafe_offset=0] = 1
            break
        var Di = inv_res[1]
        if tid == 0:
            store_mat3[1](s_Dinv, k, Di)

        # Forward solve: y_i -= A_ik D_k^-1 y_k
        var yk = Vec3f(s_delta[unsafe_offset=k * 3 + 0], s_delta[unsafe_offset=k * 3 + 1], s_delta[unsafe_offset=k * 3 + 2])
        var dy = Di.mul_vec(yk)
        for i in range(k + 1 + tid, NUM_JOINTS, 256):
            var Aik = load_mat3[1](s_A, bcol(k) + i - k)
            var sub = Aik.mul_vec(dy)
            s_delta[unsafe_offset=i * 3 + 0] -= sub.x
            s_delta[unsafe_offset=i * 3 + 1] -= sub.y
            s_delta[unsafe_offset=i * 3 + 2] -= sub.z

        # Parallel trailing 3x3 block update
        for b in range(bcol(k + 1) + tid, NBLK, 256):
            var rc = Int(pk_rc[unsafe_offset=b])
            var bi = rc & 255
            var bj = rc >> 8
            var Aik = load_mat3[1](s_A, bcol(k) + bi - k)
            var Ajk = load_mat3[1](s_A, bcol(k) + bj - k)
            var L = Aik.mul(Di)
            var Aij = load_mat3[1](s_A, b)
            # Aij -= L @ Ajk^T
            Aij.m0 -= L.m0 * Ajk.m0 + L.m1 * Ajk.m1 + L.m2 * Ajk.m2
            Aij.m1 -= L.m0 * Ajk.m3 + L.m1 * Ajk.m4 + L.m2 * Ajk.m5
            Aij.m2 -= L.m0 * Ajk.m6 + L.m1 * Ajk.m7 + L.m2 * Ajk.m8
            Aij.m3 -= L.m3 * Ajk.m0 + L.m4 * Ajk.m1 + L.m5 * Ajk.m2
            Aij.m4 -= L.m3 * Ajk.m3 + L.m4 * Ajk.m4 + L.m5 * Ajk.m5
            Aij.m5 -= L.m3 * Ajk.m6 + L.m4 * Ajk.m7 + L.m5 * Ajk.m8
            Aij.m6 -= L.m6 * Ajk.m0 + L.m7 * Ajk.m1 + L.m8 * Ajk.m2
            Aij.m7 -= L.m6 * Ajk.m3 + L.m7 * Ajk.m4 + L.m8 * Ajk.m5
            Aij.m8 -= L.m6 * Ajk.m6 + L.m7 * Ajk.m7 + L.m8 * Ajk.m8
            store_mat3[1](s_A, b, Aij)
        barrier()

    if s_ints[unsafe_offset=0] != 0:
        barrier()
        return False

    # Back substitution on warp 0 (25 steps)
    if w == 0:
        for kk in range(NUM_JOINTS):
            var k = NUM_JOINTS - 1 - kk
            var sx: Float32 = 0.0
            var sy: Float32 = 0.0
            var sz: Float32 = 0.0
            for i in range(k + 1 + lane, NUM_JOINTS, 32):
                var Aik = load_mat3[1](s_A, bcol(k) + i - k)
                var xi = Vec3f(s_delta[unsafe_offset=i * 3 + 0], s_delta[unsafe_offset=i * 3 + 1], s_delta[unsafe_offset=i * 3 + 2])
                var p = Aik.tmul_vec(xi)
                sx += p.x
                sy += p.y
                sz += p.z
            sx = warp_xor_sum_f(sx)
            sy = warp_xor_sum_f(sy)
            sz = warp_xor_sum_f(sz)
            var Di = load_mat3[1](s_Dinv, k)
            var yv = Vec3f(
                s_delta[unsafe_offset=k * 3 + 0] - sx,
                s_delta[unsafe_offset=k * 3 + 1] - sy,
                s_delta[unsafe_offset=k * 3 + 2] - sz,
            )
            syncwarp()
            if lane == 0:
                store_vec3[1](s_delta, k, Di.mul_vec(yv))
            syncwarp()
    barrier()

    if tid < NUM_DOFS and not isfinite(s_delta[unsafe_offset=tid]):
        s_ints[unsafe_offset=0] = 1
    barrier()
    var ok = s_ints[unsafe_offset=0] == 0
    barrier()
    return ok


@inline(.always)
def phase_gn_solve_cpu_sparse[W: Int](
    chol_nblocks: Int,
    chol_diag_slot: ImmI32Ptr,
    chol_col_off: ImmI32Ptr,
    chol_col_rows: ImmI32Ptr,
    chol_col_slots: ImmI32Ptr,
    chol_row_off: ImmI32Ptr,
    chol_row_cols: ImmI32Ptr,
    chol_row_slots: ImmI32Ptr,
    chol_pair_off: ImmI32Ptr,
    chol_pair_a: ImmI32Ptr,
    chol_pair_b: ImmI32Ptr,
    s_A: ScratchPtr[AddressSpace.GENERIC],
    s_L: ScratchPtr[AddressSpace.GENERIC],
    s_rhs: ScratchPtr[AddressSpace.GENERIC],
    s_y: ScratchPtr[AddressSpace.GENERIC],
    s_delta: ScratchPtr[AddressSpace.GENERIC],
):
    """139-block children-first sparse 3x3 Cholesky in SIMD[f32, W] with per-lane damping cascade."""
    comptime F = SIMD[DType.float32, W]
    var dampings: Array[Float32, 5] = [0.0, 1.0e-6, 1.0e-4, 1.0e-2, 1.0]

    var diag_sum = F(0.0)
    for p in range(NUM_JOINTS):
        var ds = Int(chol_diag_slot[unsafe_offset=p])
        var D = load_mat3[W](s_A, ds)
        diag_sum += abs(D.m0) + abs(D.m4) + abs(D.m8)
    var diag_raw = diag_sum * F(1.0 / Float32(NUM_DOFS))
    var diag_scale = max(diag_raw, F(1.1920929e-7))

    var solved = SIMD[DType.bool, W](fill=False)
    for d_it in range(5):
        var damp = dampings[d_it]
        var can_try = (~solved) & (SIMD[DType.bool, W](fill=True) if damp == 0.0 else diag_raw.gt(1.1920929e-7))
        if not can_try.reduce_or():
            break
        var add_d = diag_scale * F(damp)
        var ok = SIMD[DType.bool, W](fill=True)

        # Factorize all 25 block columns (children-first, 139 sparse blocks total)
        for pj in range(NUM_JOINTS):
            var ds = Int(chol_diag_slot[unsafe_offset=pj])
            var D = load_mat3[W](s_A, ds)
            D.m0 += add_d
            D.m4 += add_d
            D.m8 += add_d
            var pe0 = Int(chol_pair_off[unsafe_offset=ds])
            var pe1 = Int(chol_pair_off[unsafe_offset=ds + 1])
            for e in range(pe0, pe1):
                var sa = Int(chol_pair_a[unsafe_offset=e])
                var L = load_mat3[W](s_L, sa)
                # D -= L @ L^T (only lower triangle of D needed)
                D.m0 -= L.m0 * L.m0 + L.m1 * L.m1 + L.m2 * L.m2
                D.m3 -= L.m3 * L.m0 + L.m4 * L.m1 + L.m5 * L.m2
                D.m4 -= L.m3 * L.m3 + L.m4 * L.m4 + L.m5 * L.m5
                D.m6 -= L.m6 * L.m0 + L.m7 * L.m1 + L.m8 * L.m2
                D.m7 -= L.m6 * L.m3 + L.m7 * L.m4 + L.m8 * L.m5
                D.m8 -= L.m6 * L.m6 + L.m7 * L.m7 + L.m8 * L.m8

            var g0 = D.m0.gt(0.0) & isfinite(D.m0)
            ok = ok & g0
            var l00 = sqrt(g0.select(D.m0, F(1.0)))
            var inv0 = F(1.0) / l00
            var l10 = D.m3 * inv0
            var l20 = D.m6 * inv0
            var d11 = D.m4 - l10 * l10
            var g1 = d11.gt(0.0) & isfinite(d11)
            ok = ok & g1
            var l11 = sqrt(g1.select(d11, F(1.0)))
            var inv1 = F(1.0) / l11
            var l21 = (D.m7 - l20 * l10) * inv1
            var d22 = D.m8 - l20 * l20 - l21 * l21
            var g2 = d22.gt(0.0) & isfinite(d22)
            ok = ok & g2
            var l22 = sqrt(g2.select(d22, F(1.0)))
            var inv2 = F(1.0) / l22
            # Store inv diagonals in (m0, m4, m8) and lower off-diagonals in (m3, m6, m7)
            store_mat3[W](s_L, ds, Mat3[W](inv0, F(0.0), F(0.0), l10, inv1, F(0.0), l20, l21, inv2))

            var ce0 = Int(chol_col_off[unsafe_offset=pj])
            var ce1 = Int(chol_col_off[unsafe_offset=pj + 1])
            for ce in range(ce0, ce1):
                var s = Int(chol_col_slots[unsafe_offset=ce])
                var B = load_mat3[W](s_A, s)
                var spe0 = Int(chol_pair_off[unsafe_offset=s])
                var spe1 = Int(chol_pair_off[unsafe_offset=s + 1])
                for e in range(spe0, spe1):
                    var La = load_mat3[W](s_L, Int(chol_pair_a[unsafe_offset=e]))
                    var Lb = load_mat3[W](s_L, Int(chol_pair_b[unsafe_offset=e]))
                    # B -= La @ Lb^T
                    B.m0 -= La.m0 * Lb.m0 + La.m1 * Lb.m1 + La.m2 * Lb.m2
                    B.m1 -= La.m0 * Lb.m3 + La.m1 * Lb.m4 + La.m2 * Lb.m5
                    B.m2 -= La.m0 * Lb.m6 + La.m1 * Lb.m7 + La.m2 * Lb.m8
                    B.m3 -= La.m3 * Lb.m0 + La.m4 * Lb.m1 + La.m5 * Lb.m2
                    B.m4 -= La.m3 * Lb.m3 + La.m4 * Lb.m4 + La.m5 * Lb.m5
                    B.m5 -= La.m3 * Lb.m6 + La.m4 * Lb.m7 + La.m5 * Lb.m8
                    B.m6 -= La.m6 * Lb.m0 + La.m7 * Lb.m1 + La.m8 * Lb.m2
                    B.m7 -= La.m6 * Lb.m3 + La.m7 * Lb.m4 + La.m8 * Lb.m5
                    B.m8 -= La.m6 * Lb.m6 + La.m7 * Lb.m7 + La.m8 * Lb.m8
                # Solve L_s @ L_jj^T = B
                var o0 = B.m0 * inv0
                var o1 = (B.m1 - l10 * o0) * inv1
                var o2 = (B.m2 - l20 * o0 - l21 * o1) * inv2
                var o3 = B.m3 * inv0
                var o4 = (B.m4 - l10 * o3) * inv1
                var o5 = (B.m5 - l20 * o3 - l21 * o4) * inv2
                var o6 = B.m6 * inv0
                var o7 = (B.m7 - l10 * o6) * inv1
                var o8 = (B.m8 - l20 * o6 - l21 * o7) * inv2
                store_mat3[W](s_L, s, Mat3[W](o0, o1, o2, o3, o4, o5, o6, o7, o8))

        # Forward solve L y = rhs_perm (pi = 0..24, j = 24 - pi)
        for pi in range(NUM_JOINTS):
            var j = 24 - pi
            var v = Vec3[W](lload[W](s_rhs, j * 3 + 0), lload[W](s_rhs, j * 3 + 1), lload[W](s_rhs, j * 3 + 2))
            var re0 = Int(chol_row_off[unsafe_offset=pi])
            var re1 = Int(chol_row_off[unsafe_offset=pi + 1])
            for re in range(re0, re1):
                var pk = Int(chol_row_cols[unsafe_offset=re])
                var Ls = load_mat3[W](s_L, Int(chol_row_slots[unsafe_offset=re]))
                v = v - Ls.mul_vec(load_vec3[W](s_y, pk))
            var Ld = load_mat3[W](s_L, Int(chol_diag_slot[unsafe_offset=pi]))
            var y0 = v.x * Ld.m0
            var y1 = (v.y - Ld.m3 * y0) * Ld.m4
            var y2 = (v.z - Ld.m6 * y0 - Ld.m7 * y1) * Ld.m8
            store_vec3[W](s_y, pi, Vec3[W](y0, y1, y2))

        # Backward solve L^T x = y (pj = 24..0)
        for p_rev in range(NUM_JOINTS):
            var pj = 24 - p_rev
            var v = load_vec3[W](s_y, pj)
            var ce0 = Int(chol_col_off[unsafe_offset=pj])
            var ce1 = Int(chol_col_off[unsafe_offset=pj + 1])
            for ce in range(ce0, ce1):
                var pi = Int(chol_col_rows[unsafe_offset=ce])
                var Ls = load_mat3[W](s_L, Int(chol_col_slots[unsafe_offset=ce]))
                v = v - Ls.tmul_vec(load_vec3[W](s_y, pi))
            var Ld = load_mat3[W](s_L, Int(chol_diag_slot[unsafe_offset=pj]))
            var x2 = v.z * Ld.m8
            var x1 = (v.y - Ld.m7 * x2) * Ld.m4
            var x0 = (v.x - Ld.m6 * x2 - Ld.m3 * x1) * Ld.m0
            ok = ok & isfinite(x0) & isfinite(x1) & isfinite(x2)
            store_vec3[W](s_y, pj, Vec3[W](x0, x1, x2))

        var take = can_try & ok
        if take.reduce_or():
            for pj in range(NUM_JOINTS):
                var j = 24 - pj
                var xv = load_vec3[W](s_y, pj)
                var px = lload[W](s_delta, j * 3 + 0) if solved.reduce_or() else F(0.0)
                var py = lload[W](s_delta, j * 3 + 1) if solved.reduce_or() else F(0.0)
                var pz = lload[W](s_delta, j * 3 + 2) if solved.reduce_or() else F(0.0)
                lstore[W](s_delta, j * 3 + 0, take.select(xv.x, px))
                lstore[W](s_delta, j * 3 + 1, take.select(xv.y, py))
                lstore[W](s_delta, j * 3 + 2, take.select(xv.z, pz))
            solved = solved | take
        if solved.reduce_and():
            break

    var still_bad = ~solved
    if still_bad.reduce_or():
        var has_scale = diag_raw.gt(1.1920929e-7)
        for pj in range(NUM_JOINTS):
            var j = 24 - pj
            var D = load_mat3[W](s_A, Int(chol_diag_slot[unsafe_offset=pj]))
            var d0 = abs(D.m0).gt(1.1920929e-7).select(D.m0, diag_scale)
            var d1 = abs(D.m4).gt(1.1920929e-7).select(D.m4, diag_scale)
            var d2 = abs(D.m8).gt(1.1920929e-7).select(D.m8, diag_scale)
            var f0 = lload[W](s_rhs, j * 3 + 0) / d0
            var f1 = lload[W](s_rhs, j * 3 + 1) / d1
            var f2 = lload[W](s_rhs, j * 3 + 2) / d2
            var v0 = (has_scale & isfinite(f0)).select(f0, F(0.0))
            var v1 = (has_scale & isfinite(f1)).select(f1, F(0.0))
            var v2 = (has_scale & isfinite(f2)).select(f2, F(0.0))
            lstore[W](s_delta, j * 3 + 0, still_bad.select(v0, lload[W](s_delta, j * 3 + 0)))
            lstore[W](s_delta, j * 3 + 1, still_bad.select(v1, lload[W](s_delta, j * 3 + 1)))
            lstore[W](s_delta, j * 3 + 2, still_bad.select(v2, lload[W](s_delta, j * 3 + 2)))
