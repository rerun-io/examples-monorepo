"""The identity on the CPU: what one MANO shape fixes before any frame is fitted (`prepare_identity_cpu`): MANO shaped and
carried to the fit and output levels, the template skeleton transfers and reposes, the inverse bind frames, the pair and
root moments and the 25 RBF regressors (float32 Householder QR + Cholesky). The CPU fitter runs it on every fit; the
Apple GPU runtime too (`gpu_runtime.mojo`: its threadgroup memory cannot hold `id_rbf_kernel`)."""

from max.algorithm import sync_parallelize
from max.gpu.host import DeviceContext
from std.math import copysign, rsqrt, sqrt

from hand import LBS_K, MANO_JOINTS, MANO_VERTS, MID_VERTS, NUM_BETAS, NUM_JOINTS, RBF_MAX_N, XLO_VERTS, local_xf, parent_id
from math3d import F32Ptr, ImmF32Ptr, ImmI32Ptr, SE3f, Vec3f, load_mat3, load_vec3, load_xf, store_vec3, store_xf, tet_point
from phases import phase_skel_transfer
from slots import HostTables, TableCounts
from team import Serial


comptime CPU_RBF_STRIDE: Int = RBF_MAX_N  # 320 (divisible by 16 for AVX-512)
comptime CPU_RBF_PER_JOINT: Int = CPU_RBF_STRIDE * CPU_RBF_STRIDE + 20 * CPU_RBF_STRIDE  # 18 * S needed + margin


@fieldwise_init
struct CpuIdentityTables(TrivialRegisterPassable):
    """What `prepare_identity_cpu` reads and writes: the betas, the MANO and template tables, the identity buffers."""

    var betas: ImmF32Ptr
    var vt: ImmF32Ptr
    var sd: ImmF32Ptr
    var wreg: ImmF32Ptr
    var m2m_c: ImmI32Ptr
    var m2m_b: ImmF32Ptr
    var m2x_c: ImmI32Ptr
    var m2x_b: ImmF32Ptr
    var shaped: F32Ptr
    var rest0: F32Ptr
    var rest0x: F32Ptr
    var tmpl_bind: ImmF32Ptr
    var tmpl_local: ImmF32Ptr
    var m_reg_off: ImmI32Ptr
    var m_reg_col: ImmI32Ptr
    var m_reg_val: ImmF32Ptr
    var m_rs_nk: Int
    var m_rs_joint: ImmI32Ptr
    var m_rs_seg_off: ImmI32Ptr
    var m_rs_vid: ImmI32Ptr
    var m_rs_centered: ImmF32Ptr
    var mlbs_idx: ImmI32Ptr
    var mlbs_w: ImmF32Ptr
    var rest_out: F32Ptr
    var bind_out: F32Ptr
    var x_reg_off: ImmI32Ptr
    var x_reg_col: ImmI32Ptr
    var x_reg_val: ImmF32Ptr
    var x_rs_nk: Int
    var x_rs_joint: ImmI32Ptr
    var x_rs_seg_off: ImmI32Ptr
    var x_rs_vid: ImmI32Ptr
    var x_rs_centered: ImmF32Ptr
    var xlbs_idx: ImmI32Ptr
    var xlbs_w: ImmF32Ptr
    var restx_out: F32Ptr
    var bindx_out: F32Ptr
    var npairs: Int
    var pair_off: ImmI32Ptr
    var pair_v: ImmI32Ptr
    var pair_w: ImmF32Ptr
    var r5_off: ImmI32Ptr
    var r5_v: ImmI32Ptr
    var r5_w: ImmF32Ptr
    var binv_out: F32Ptr
    var bind_lt_out: F32Ptr
    var bindx_inv_out: F32Ptr
    var bindx_lt_out: F32Ptr
    var moments_out: F32Ptr
    var mu_out: F32Ptr
    var rbf_off: ImmI32Ptr
    var rbf_col: ImmI32Ptr
    var rbf_val_out: F32Ptr
    var mano_J: F32Ptr

    @staticmethod
    def from_host(h: HostTables, c: TableCounts) -> Self:
        """Each field from the host buffer of its name (`slots.HOST_SLOTS`) and the counts of their names."""
        return Self(
            betas=h.imm_f32["betas"](),
            vt=h.imm_f32["mano_v_template"](),
            sd=h.imm_f32["mano_shapedirs"](),
            wreg=h.imm_f32["mano_J_regressor"](),
            m2m_c=h.imm_i32["mano_tri"](),
            m2m_b=h.imm_f32["mano_bary"](),
            m2x_c=h.imm_i32["xlo_tri"](),
            m2x_b=h.imm_f32["xlo_bary"](),
            shaped=h.mut_f32["shaped"](),
            rest0=h.mut_f32["rest0"](),
            rest0x=h.mut_f32["rest0x"](),
            tmpl_bind=h.imm_f32["tmpl_bind"](),
            tmpl_local=h.imm_f32["tmpl_local"](),
            m_reg_off=h.imm_i32["mid_tmpl.reg_off"](),
            m_reg_col=h.imm_i32["mid_tmpl.reg_col"](),
            m_reg_val=h.imm_f32["mid_tmpl.reg_val"](),
            m_rs_nk=Int(c.m_rs_nk),
            m_rs_joint=h.imm_i32["mid_tmpl.rs_joint"](),
            m_rs_seg_off=h.imm_i32["mid_tmpl.rs_seg_off"](),
            m_rs_vid=h.imm_i32["mid_tmpl.rs_vid"](),
            m_rs_centered=h.imm_f32["mid_tmpl.rs_centered"](),
            mlbs_idx=h.imm_i32["mlbs_idx"](),
            mlbs_w=h.imm_f32["mlbs_w"](),
            rest_out=h.mut_f32["rest"](),
            bind_out=h.mut_f32["bind"](),
            x_reg_off=h.imm_i32["xlo_tmpl.reg_off"](),
            x_reg_col=h.imm_i32["xlo_tmpl.reg_col"](),
            x_reg_val=h.imm_f32["xlo_tmpl.reg_val"](),
            x_rs_nk=Int(c.x_rs_nk),
            x_rs_joint=h.imm_i32["xlo_tmpl.rs_joint"](),
            x_rs_seg_off=h.imm_i32["xlo_tmpl.rs_seg_off"](),
            x_rs_vid=h.imm_i32["xlo_tmpl.rs_vid"](),
            x_rs_centered=h.imm_f32["xlo_tmpl.rs_centered"](),
            xlbs_idx=h.imm_i32["x_lbs_idx"](),
            xlbs_w=h.imm_f32["x_lbs_w"](),
            restx_out=h.mut_f32["restx"](),
            bindx_out=h.mut_f32["bindx"](),
            npairs=Int(c.npairs),
            pair_off=h.imm_i32["pair_off"](),
            pair_v=h.imm_i32["pair_v"](),
            pair_w=h.imm_f32["pair_w"](),
            r5_off=h.imm_i32["r5_off"](),
            r5_v=h.imm_i32["r5_v"](),
            r5_w=h.imm_f32["r5_w"](),
            binv_out=h.mut_f32["binv"](),
            bind_lt_out=h.mut_f32["bind_lt"](),
            bindx_inv_out=h.mut_f32["bindx_inv"](),
            bindx_lt_out=h.mut_f32["bindx_lt"](),
            moments_out=h.mut_f32["moments"](),
            mu_out=h.mut_f32["mu"](),
            rbf_off=h.imm_i32["rbf_off"](),
            rbf_col=h.imm_i32["rbf_col"](),
            rbf_val_out=h.mut_f32["rbf_val"](),
            mano_J=h.mut_f32["mano_J"](),
        )


def _template_skel_repose_cpu(
    rest0: ImmF32Ptr,
    src_mesh: ImmF32Ptr,
    nv: Int,
    tmpl_bind: ImmF32Ptr,
    tmpl_local: ImmF32Ptr,
    reg_off: ImmI32Ptr,
    reg_col: ImmI32Ptr,
    reg_val: ImmF32Ptr,
    rs_nk: Int,
    rs_joint: ImmI32Ptr,
    rs_seg_off: ImmI32Ptr,
    rs_vid: ImmI32Ptr,
    rs_centered: ImmF32Ptr,
    lbs_idx: ImmI32Ptr,
    lbs_w: ImmF32Ptr,
    rest_out: F32Ptr,
    bind_out: F32Ptr,
):
    """Run template skeleton transfer + repose on CPU (reusing shared `phase_skel_transfer[1, Serial, True]`)."""
    var s_jpos_l = List[Float32](length=NUM_JOINTS * 3, fill=0.0)
    var s_Hbuf_l = List[Float32](length=NUM_JOINTS * 9, fill=0.0)
    var s_Rinit_l = List[Float32](length=NUM_JOINTS * 9, fill=0.0)
    var s_Rworld_l = List[Float32](length=NUM_JOINTS * 9, fill=0.0)
    var s_fitted_l = List[Float32](length=NUM_JOINTS * 12, fill=0.0)
    var s_local_l = List[Float32](length=NUM_JOINTS * 12, fill=0.0)
    var s_world_l = List[Float32](length=NUM_JOINTS * 12, fill=0.0)
    var s_bone_l = List[Float32](length=NUM_JOINTS * 12, fill=0.0)

    var s_jpos = F32Ptr(unsafe_from_address=Int(s_jpos_l.unsafe_ptr()))
    var s_Hbuf = F32Ptr(unsafe_from_address=Int(s_Hbuf_l.unsafe_ptr()))
    var s_Rinit = F32Ptr(unsafe_from_address=Int(s_Rinit_l.unsafe_ptr()))
    var s_Rworld = F32Ptr(unsafe_from_address=Int(s_Rworld_l.unsafe_ptr()))
    var s_fitted = F32Ptr(unsafe_from_address=Int(s_fitted_l.unsafe_ptr()))
    var s_local = F32Ptr(unsafe_from_address=Int(s_local_l.unsafe_ptr()))
    var s_world = F32Ptr(unsafe_from_address=Int(s_world_l.unsafe_ptr()))
    var s_bone = F32Ptr(unsafe_from_address=Int(s_bone_l.unsafe_ptr()))

    phase_skel_transfer[1, Serial, True](
        Serial(), rest0,
        reg_off, reg_col, reg_val, 0, reg_off, reg_off, reg_off,
        rs_nk, rs_joint, rs_seg_off, rs_vid, rs_centered,
        0, reg_off, reg_off, reg_off,
        rest0, tmpl_bind, s_jpos, s_Hbuf, s_Rinit, s_Rworld,
    )

    for j in range(NUM_JOINTS):
        store_xf[1](s_fitted, j, SE3f(load_mat3[1](s_Rworld, j), load_vec3[1](s_jpos, j)))

    for j in range(NUM_JOINTS):
        var TL = load_xf[1](tmpl_local, j)
        store_xf[1](s_local, j, SE3f(TL.R, TL.t if j == 0 else local_xf(s_fitted, j).t))

    store_xf[1](s_world, 0, load_xf[1](s_local, 0))
    store_xf[1](s_bone, 0, load_xf[1](s_world, 0).mul(load_xf[1](s_fitted, 0).inv()))
    store_xf[1](bind_out, 0, load_xf[1](s_world, 0))
    for j in range(1, NUM_JOINTS):
        var Wj = load_xf[1](s_world, parent_id(j)).mul(load_xf[1](s_local, j))
        store_xf[1](s_world, j, Wj)
        store_xf[1](s_bone, j, Wj.mul(load_xf[1](s_fitted, j).inv()))
        store_xf[1](bind_out, j, Wj)

    for v in range(nv):
        var x = load_vec3[1](src_mesh, v)
        var acc = Vec3f.zero()
        for s in range(8):
            var w = lbs_w[unsafe_offset=v * LBS_K + s]
            if w != 0.0:
                acc = acc + load_xf[1](s_bone, Int(lbs_idx[unsafe_offset=v * LBS_K + s])).transform(x) * w
        store_vec3[1](rest_out, v, acc)

    _ = len(s_jpos_l)
    _ = len(s_Hbuf_l)
    _ = len(s_Rinit_l)
    _ = len(s_Rworld_l)
    _ = len(s_fitted_l)
    _ = len(s_local_l)
    _ = len(s_world_l)
    _ = len(s_bone_l)


def _solve_one_rbf_cpu(
    j: Int,
    rest: ImmF32Ptr,
    bind: ImmF32Ptr,
    rbf_off: ImmI32Ptr,
    rbf_col: ImmI32Ptr,
    ws: F32Ptr,
    rbf_val_out: F32Ptr,
):
    """Solve joint j's null-space RBF system on CPU (float32 Householder QR + SIMD Cholesky)."""
    comptime S: Int = CPU_RBF_STRIDE
    var e0 = Int(rbf_off[unsafe_offset=j])
    var N = Int(rbf_off[unsafe_offset=j + 1]) - e0
    var n2 = N - 4

    var C = ws  # S * S (n2 x n2 SPD matrix, row stride S)
    var Xx = C.unsafe_offset(S * S)
    var Xy = Xx.unsafe_offset(S)
    var Xz = Xy.unsafe_offset(S)
    var U = Xz.unsafe_offset(S)  # 4 * S
    var Z = U.unsafe_offset(4 * S)  # 4 * S
    var A = Z.unsafe_offset(4 * S)  # 4 * S
    var phi = A.unsafe_offset(4 * S)  # S
    var bvec = phi.unsafe_offset(S)  # S
    var wt = bvec.unsafe_offset(S)  # S

    var qx = bind[unsafe_offset=j * 12 + 3]
    var qy = bind[unsafe_offset=j * 12 + 7]
    var qz = bind[unsafe_offset=j * 12 + 11]

    for i in range(N):
        var vid = Int(rbf_col[unsafe_offset=e0 + i])
        var px = rest[unsafe_offset=vid * 3 + 0]
        var py = rest[unsafe_offset=vid * 3 + 1]
        var pz = rest[unsafe_offset=vid * 3 + 2]
        Xx[unsafe_offset=i] = px
        Xy[unsafe_offset=i] = py
        Xz[unsafe_offset=i] = pz
        var d0 = px - qx
        var d1 = py - qy
        var d2 = pz - qz
        phi[unsafe_offset=i] = sqrt(d0 * d0 + d1 * d1 + d2 * d2)
        Z[unsafe_offset=0 * S + i] = 1.0
        Z[unsafe_offset=1 * S + i] = px
        Z[unsafe_offset=2 * S + i] = py
        Z[unsafe_offset=3 * S + i] = pz

    # 1. Householder QR of P (N x 4) + compact WY T, in float32, the GPU's id_rbf_kernel formula.
    var R = Array[Float32, 16](fill=0.0)
    var Tm_f = Array[Float32, 16](fill=0.0)
    var tau = Array[Float32, 4](fill=0.0)
    for m in range(4):
        var s: Float32 = 0.0
        for i in range(m, N):
            var zv = Z[unsafe_offset=m * S + i]
            s += zv * zv
        var xm = Z[unsafe_offset=m * S + m]
        var alpha = -copysign(sqrt(s), xm)
        var vnorm2 = s - xm * xm + (xm - alpha) * (xm - alpha)
        var inv: Float32 = rsqrt(vnorm2) if vnorm2 > 0.0 else 0.0
        tau[m] = 2.0 if vnorm2 > 0.0 else 0.0
        for i in range(N):
            var xv: Float32 = 0.0 if i < m else Z[unsafe_offset=m * S + i]
            if i == m:
                xv -= alpha
            U[unsafe_offset=m * S + i] = xv * inv
        for c in range(m + 1, 4):
            var dot: Float32 = 0.0
            for i in range(m, N):
                dot += U[unsafe_offset=m * S + i] * Z[unsafe_offset=c * S + i]
            var scale = tau[m] * dot
            for i in range(m, N):
                Z[unsafe_offset=c * S + i] = Z[unsafe_offset=c * S + i] - scale * U[unsafe_offset=m * S + i]
        R[4 * m + m] = alpha if vnorm2 > 0.0 else xm
        for c in range(m + 1, 4):
            R[4 * m + c] = Z[unsafe_offset=c * S + m]

    var G = Array[Float32, 16](fill=0.0)
    for a in range(4):
        for b in range(a + 1, 4):
            var dot: Float32 = 0.0
            for i in range(N):
                dot += U[unsafe_offset=a * S + i] * U[unsafe_offset=b * S + i]
            G[4 * a + b] = dot
    for m in range(4):
        Tm_f[4 * m + m] = tau[m]
        for r in range(m):
            var acc: Float32 = 0.0
            for c in range(r, m):
                acc += Tm_f[4 * r + c] * G[4 * c + m]
            Tm_f[4 * r + m] = -tau[m] * acc

    var cc: Array[Float32, 4] = [1.0, qx, qy, qz]
    var w1_f = Array[Float32, 4](fill=0.0)
    for m in range(4):
        var acc = cc[m]
        for r in range(m):
            acc -= R[4 * r + m] * w1_f[r]
        w1_f[m] = acc / R[4 * m + m]
    for idx in range(4):
        wt[unsafe_offset=idx] = w1_f[idx]

    # 2. Z = K U (vectorized over k in 16-wide SIMD!)

    comptime VW: Int = 16
    var n_vec = (N // VW) * VW
    for i in range(N):
        var xi = SIMD[DType.float32, VW](Xx[unsafe_offset=i])
        var yi = SIMD[DType.float32, VW](Xy[unsafe_offset=i])
        var zi = SIMD[DType.float32, VW](Xz[unsafe_offset=i])
        var z0v = SIMD[DType.float32, VW](0.0)
        var z1v = SIMD[DType.float32, VW](0.0)
        var z2v = SIMD[DType.float32, VW](0.0)
        var z3v = SIMD[DType.float32, VW](0.0)
        for k in range(0, n_vec, VW):
            var dx = xi - Xx.unsafe_offset(k).unsafe_load[width=VW]()
            var dy = yi - Xy.unsafe_offset(k).unsafe_load[width=VW]()
            var dz = zi - Xz.unsafe_offset(k).unsafe_load[width=VW]()
            var dist = sqrt(dx * dx + dy * dy + dz * dz)
            z0v += dist * U.unsafe_offset(0 * S + k).unsafe_load[width=VW]()
            z1v += dist * U.unsafe_offset(1 * S + k).unsafe_load[width=VW]()
            z2v += dist * U.unsafe_offset(2 * S + k).unsafe_load[width=VW]()
            z3v += dist * U.unsafe_offset(3 * S + k).unsafe_load[width=VW]()
        var z0 = z0v.reduce_add() + Float32(1.0e-8) * U[unsafe_offset=0 * S + i]
        var z1 = z1v.reduce_add() + Float32(1.0e-8) * U[unsafe_offset=1 * S + i]
        var z2 = z2v.reduce_add() + Float32(1.0e-8) * U[unsafe_offset=2 * S + i]
        var z3 = z3v.reduce_add() + Float32(1.0e-8) * U[unsafe_offset=3 * S + i]
        for k in range(n_vec, N):
            var dx = Xx[unsafe_offset=i] - Xx[unsafe_offset=k]
            var dy = Xy[unsafe_offset=i] - Xy[unsafe_offset=k]
            var dz = Xz[unsafe_offset=i] - Xz[unsafe_offset=k]
            var dist = sqrt(dx * dx + dy * dy + dz * dz)
            z0 += dist * U[unsafe_offset=0 * S + k]
            z1 += dist * U[unsafe_offset=1 * S + k]
            z2 += dist * U[unsafe_offset=2 * S + k]
            z3 += dist * U[unsafe_offset=3 * S + k]
        Z[unsafe_offset=0 * S + i] = z0
        Z[unsafe_offset=1 * S + i] = z1
        Z[unsafe_offset=2 * S + i] = z2
        Z[unsafe_offset=3 * S + i] = z3

    var Y = Array[Float32, 16](fill=0.0)
    var uphi = Array[Float32, 4](fill=0.0)
    for i in range(N):
        var ph = phi[unsafe_offset=i]
        for a in range(4):
            var ua = U[unsafe_offset=a * S + i]
            uphi[a] += ua * ph
            for b in range(4):
                Y[4 * a + b] += ua * Z[unsafe_offset=b * S + i]

    var TY = Array[Float32, 16](fill=0.0)
    var Mm = Array[Float32, 16](fill=0.0)
    var sv = Array[Float32, 4](fill=0.0)
    for a in range(4):
        for b in range(4):
            var acc: Float32 = 0.0
            for c in range(4):
                acc += Tm_f[4 * c + a] * Y[4 * c + b]
            TY[4 * a + b] = acc
    for a in range(4):
        for b in range(4):
            var acc: Float32 = 0.0
            for c in range(4):
                acc += TY[4 * a + c] * Tm_f[4 * c + b]
            Mm[4 * a + b] = acc
    for a in range(4):
        var acc: Float32 = 0.0
        for c in range(4):
            acc += Tm_f[4 * c + a] * uphi[c]
        sv[a] = acc

    for i in range(N):
        var z0 = Z[unsafe_offset=0 * S + i]
        var z1 = Z[unsafe_offset=1 * S + i]
        var z2 = Z[unsafe_offset=2 * S + i]
        var z3 = Z[unsafe_offset=3 * S + i]
        for m in range(4):
            A[unsafe_offset=m * S + i] = z0 * Tm_f[m] + z1 * Tm_f[4 + m] + z2 * Tm_f[8 + m] + z3 * Tm_f[12 + m]

    # 3. Form lower triangle of C = -B[4:, 4:] and rhs (vectorized in 16-wide SIMD!)
    for r in range(n2):
        var i = r + 4
        var ui0 = U[unsafe_offset=0 * S + i]
        var ui1 = U[unsafe_offset=1 * S + i]
        var ui2 = U[unsafe_offset=2 * S + i]
        var ui3 = U[unsafe_offset=3 * S + i]
        var ai0 = A[unsafe_offset=0 * S + i]
        var ai1 = A[unsafe_offset=1 * S + i]
        var ai2 = A[unsafe_offset=2 * S + i]
        var ai3 = A[unsafe_offset=3 * S + i]
        var uim0 = ui0 * Mm[0] + ui1 * Mm[4] + ui2 * Mm[8] + ui3 * Mm[12]
        var uim1 = ui0 * Mm[1] + ui1 * Mm[5] + ui2 * Mm[9] + ui3 * Mm[13]
        var uim2 = ui0 * Mm[2] + ui1 * Mm[6] + ui2 * Mm[10] + ui3 * Mm[14]
        var uim3 = ui0 * Mm[3] + ui1 * Mm[7] + ui2 * Mm[11] + ui3 * Mm[15]
        var c0 = uim0 - ai0
        var c1 = uim1 - ai1
        var c2 = uim2 - ai2
        var c3 = uim3 - ai3

        var row = C.unsafe_offset(r * S)
        var xi = Xx[unsafe_offset=i]
        var yi = Xy[unsafe_offset=i]
        var zi = Xz[unsafe_offset=i]
        var r_vec = ((r + 1) // VW) * VW
        for c in range(0, r_vec, VW):
            var k = c + 4
            var dx = SIMD[DType.float32, VW](xi) - Xx.unsafe_offset(k).unsafe_load[width=VW]()
            var dy = SIMD[DType.float32, VW](yi) - Xy.unsafe_offset(k).unsafe_load[width=VW]()
            var dz = SIMD[DType.float32, VW](zi) - Xz.unsafe_offset(k).unsafe_load[width=VW]()
            var bv = sqrt(dx * dx + dy * dy + dz * dz)
            bv += SIMD[DType.float32, VW](c0) * U.unsafe_offset(0 * S + k).unsafe_load[width=VW]() - SIMD[DType.float32, VW](ui0) * A.unsafe_offset(0 * S + k).unsafe_load[width=VW]()
            bv += SIMD[DType.float32, VW](c1) * U.unsafe_offset(1 * S + k).unsafe_load[width=VW]() - SIMD[DType.float32, VW](ui1) * A.unsafe_offset(1 * S + k).unsafe_load[width=VW]()
            bv += SIMD[DType.float32, VW](c2) * U.unsafe_offset(2 * S + k).unsafe_load[width=VW]() - SIMD[DType.float32, VW](ui2) * A.unsafe_offset(2 * S + k).unsafe_load[width=VW]()
            bv += SIMD[DType.float32, VW](c3) * U.unsafe_offset(3 * S + k).unsafe_load[width=VW]() - SIMD[DType.float32, VW](ui3) * A.unsafe_offset(3 * S + k).unsafe_load[width=VW]()
            row.unsafe_offset(c).unsafe_store(-bv)
        for c in range(r_vec, r + 1):
            var k = c + 4
            var dx = xi - Xx[unsafe_offset=k]
            var dy = yi - Xy[unsafe_offset=k]
            var dz = zi - Xz[unsafe_offset=k]
            var bv = sqrt(dx * dx + dy * dy + dz * dz)
            bv += c0 * U[unsafe_offset=0 * S + k] - ui0 * A[unsafe_offset=0 * S + k]
            bv += c1 * U[unsafe_offset=1 * S + k] - ui1 * A[unsafe_offset=1 * S + k]
            bv += c2 * U[unsafe_offset=2 * S + k] - ui2 * A[unsafe_offset=2 * S + k]
            bv += c3 * U[unsafe_offset=3 * S + k] - ui3 * A[unsafe_offset=3 * S + k]
            row[unsafe_offset=c] = -bv
        row[unsafe_offset=r] -= Float32(1.0e-8)

        var rhs: Float32 = 0.0
        for k in range(4):
            var dx = xi - Xx[unsafe_offset=k]
            var dy = yi - Xy[unsafe_offset=k]
            var dz = zi - Xz[unsafe_offset=k]
            var bv = sqrt(dx * dx + dy * dy + dz * dz)
            bv += c0 * U[unsafe_offset=0 * S + k] - ui0 * A[unsafe_offset=0 * S + k]
            bv += c1 * U[unsafe_offset=1 * S + k] - ui1 * A[unsafe_offset=1 * S + k]
            bv += c2 * U[unsafe_offset=2 * S + k] - ui2 * A[unsafe_offset=2 * S + k]
            bv += c3 * U[unsafe_offset=3 * S + k] - ui3 * A[unsafe_offset=3 * S + k]
            rhs += bv * w1_f[k]
        rhs -= phi[unsafe_offset=i] - (ui0 * sv[0] + ui1 * sv[1] + ui2 * sv[2] + ui3 * sv[3])
        bvec[unsafe_offset=r] = rhs

    # 4. Row-oriented AVX-512 f32 Cholesky C = L L^T (contiguous dot products!)
    for r in range(n2):
        var row_r = C.unsafe_offset(r * S)
        for c in range(r):
            var row_c = C.unsafe_offset(c * S)
            var dot_v = SIMD[DType.float32, VW](0.0)
            var c_vec = (c // VW) * VW
            for k in range(0, c_vec, VW):
                dot_v += row_r.unsafe_offset(k).unsafe_load[width=VW]() * row_c.unsafe_offset(k).unsafe_load[width=VW]()
            var dot = dot_v.reduce_add()
            for k in range(c_vec, c):
                dot += row_r[unsafe_offset=k] * row_c[unsafe_offset=k]
            row_r[unsafe_offset=c] = (row_r[unsafe_offset=c] - dot) * row_c[unsafe_offset=c]  # row_c[c] stores 1/L_cc!
        var diag_v = SIMD[DType.float32, VW](0.0)
        var r_vec = (r // VW) * VW
        for k in range(0, r_vec, VW):
            var lv = row_r.unsafe_offset(k).unsafe_load[width=VW]()
            diag_v += lv * lv
        var diag = row_r[unsafe_offset=r] - diag_v.reduce_add()
        for k in range(r_vec, r):
            var lv = row_r[unsafe_offset=k]
            diag -= lv * lv
        row_r[unsafe_offset=r] = Float32(1.0) / sqrt(max(diag, Float32(1.0e-30)))

    # 5. Forward solve L y = b (contiguous dot products!)
    for r in range(n2):
        var row_r = C.unsafe_offset(r * S)
        var dot_v = SIMD[DType.float32, VW](0.0)
        var r_vec = (r // VW) * VW
        for k in range(0, r_vec, VW):
            dot_v += row_r.unsafe_offset(k).unsafe_load[width=VW]() * bvec.unsafe_offset(k).unsafe_load[width=VW]()
        var dot = dot_v.reduce_add()
        for k in range(r_vec, r):
            dot += row_r[unsafe_offset=k] * bvec[unsafe_offset=k]
        bvec[unsafe_offset=r] = (bvec[unsafe_offset=r] - dot) * row_r[unsafe_offset=r]

    # 6. Backward solve L^T x = y (contiguous axpy!)
    for r_rev in range(n2):
        var r = n2 - 1 - r_rev
        var row_r = C.unsafe_offset(r * S)
        var xr = bvec[unsafe_offset=r] * row_r[unsafe_offset=r]
        bvec[unsafe_offset=r] = xr
        var xv = SIMD[DType.float32, VW](xr)
        var r_vec = (r // VW) * VW
        for k in range(0, r_vec, VW):
            var bv = bvec.unsafe_offset(k).unsafe_load[width=VW]()
            bvec.unsafe_offset(k).unsafe_store(bv - row_r.unsafe_offset(k).unsafe_load[width=VW]() * xv)
        for k in range(r_vec, r):
            bvec[unsafe_offset=k] -= row_r[unsafe_offset=k] * xr

    for i in range(n2):
        wt[unsafe_offset=4 + i] = bvec[unsafe_offset=i]

    # 7. Back-project w = Q wt = wt - U T (U^T wt)
    var s4 = Array[Float32, 4](fill=0.0)
    for i in range(N):
        var wi_v = wt[unsafe_offset=i]
        s4[0] += U[unsafe_offset=0 * S + i] * wi_v
        s4[1] += U[unsafe_offset=1 * S + i] * wi_v
        s4[2] += U[unsafe_offset=2 * S + i] * wi_v
        s4[3] += U[unsafe_offset=3 * S + i] * wi_v
    var ts = Array[Float32, 4](fill=0.0)
    for a in range(4):
        ts[a] = Tm_f[4 * a + 0] * s4[0] + Tm_f[4 * a + 1] * s4[1] + Tm_f[4 * a + 2] * s4[2] + Tm_f[4 * a + 3] * s4[3]
    for i in range(N):
        rbf_val_out[unsafe_offset=e0 + i] = wt[unsafe_offset=i] - (
            U[unsafe_offset=0 * S + i] * ts[0]
            + U[unsafe_offset=1 * S + i] * ts[1]
            + U[unsafe_offset=2 * S + i] * ts[2]
            + U[unsafe_offset=3 * S + i] * ts[3]
        )


def prepare_identity_cpu(ctx: DeviceContext.CPU, rbf_ws_base: F32Ptr, t: CpuIdentityTables):
    """Per-identity CPU stage: MANO shapes and rest joints -> template reposes -> moments -> 25 parallel RBF solves.

    `wreg` is MANO's whole J_regressor (16 x 778, the wrist first)."""
    # 1. MANO shape + wrist + tet transfers
    var b = Array[Float32, NUM_BETAS](fill=0.0)
    for k in range(NUM_BETAS):
        b[k] = t.betas[unsafe_offset=k]
    for i in range(MANO_VERTS * 3):
        var acc: Float32 = 0.0
        comptime for k in range(NUM_BETAS):
            acc += t.sd[unsafe_offset=i * NUM_BETAS + k] * b[k]
        t.shaped[unsafe_offset=i] = t.vt[unsafe_offset=i] + acc
    for o in range(MANO_JOINTS * 3):
        var j = o // 3
        var c = o % 3
        var acc: Float32 = 0.0
        for i in range(MANO_VERTS):
            acc += t.wreg[unsafe_offset=j * MANO_VERTS + i] * t.shaped[unsafe_offset=i * 3 + c]
        t.mano_J[unsafe_offset=o] = acc
    var wrist = load_vec3[1](t.mano_J, 0)  # MANO's rest wrist joint: the meshes are centred on it
    for i in range(MID_VERTS):
        store_vec3[1](t.rest0, i, tet_point[1](t.shaped, t.m2m_c, t.m2m_b, i) - wrist)
    for i in range(XLO_VERTS):
        store_vec3[1](t.rest0x, i, tet_point[1](t.rest0, t.m2x_c, t.m2x_b, i))

    # 2. Mid & XLO template skeleton transfer + repose in parallel (2 tasks)
    var rest0_imm = ImmF32Ptr(unsafe_from_address=Int(t.rest0))
    var rest0x_imm = ImmF32Ptr(unsafe_from_address=Int(t.rest0x))

    def skel_worker(idx: Int) {imm}:
        if idx == 0:
            _template_skel_repose_cpu(
                rest0_imm, rest0_imm, MID_VERTS, t.tmpl_bind, t.tmpl_local,
                t.m_reg_off, t.m_reg_col, t.m_reg_val, t.m_rs_nk, t.m_rs_joint, t.m_rs_seg_off, t.m_rs_vid, t.m_rs_centered,
                t.mlbs_idx, t.mlbs_w, t.rest_out, t.bind_out,
            )
        else:
            _template_skel_repose_cpu(
                rest0_imm, rest0x_imm, XLO_VERTS, t.tmpl_bind, t.tmpl_local,
                t.x_reg_off, t.x_reg_col, t.x_reg_val, t.x_rs_nk, t.x_rs_joint, t.x_rs_seg_off, t.x_rs_vid, t.x_rs_centered,
                t.xlbs_idx, t.xlbs_w, t.restx_out, t.bindx_out,
            )

    sync_parallelize(skel_worker, 2, ctx)

    # 3. Inverse/local bind frames + 10-moment pair moments + root moments
    var rest_imm = ImmF32Ptr(unsafe_from_address=Int(t.rest_out))
    var bind_imm = ImmF32Ptr(unsafe_from_address=Int(t.bind_out))
    var bindx_imm = ImmF32Ptr(unsafe_from_address=Int(t.bindx_out))

    for j in range(NUM_JOINTS):
        store_xf[1](t.binv_out, j, load_xf[1](bind_imm, j).inv())
        store_vec3[1](t.bind_lt_out, j, local_xf(bind_imm, j).t)
        store_xf[1](t.bindx_inv_out, j, load_xf[1](bindx_imm, j).inv())
        store_vec3[1](t.bindx_lt_out, j, local_xf(bindx_imm, j).t)

    # 4. Run 25 RBF solves + moments + mu all in one parallel wave (26 tasks: 0..24 = RBFs, 25 = moments + mu)!
    def id_worker(task: Int) {imm}:
        if task < NUM_JOINTS:
            _solve_one_rbf_cpu(
                task, rest_imm, bind_imm, t.rbf_off, t.rbf_col,
                rbf_ws_base.unsafe_offset(task * CPU_RBF_PER_JOINT), t.rbf_val_out,
            )
        else:
            for p in range(t.npairs):
                var e0 = Int(t.pair_off[unsafe_offset=p])
                var e1 = Int(t.pair_off[unsafe_offset=p + 1])
                var a0: Float32 = 0.0
                var a1: Float32 = 0.0
                var a2: Float32 = 0.0
                var a3: Float32 = 0.0
                var a4: Float32 = 0.0
                var a5: Float32 = 0.0
                var a6: Float32 = 0.0
                var a7: Float32 = 0.0
                var a8: Float32 = 0.0
                var a9: Float32 = 0.0
                for e in range(e0, e1):
                    var wt = t.pair_w[unsafe_offset=e]
                    var v = Int(t.pair_v[unsafe_offset=e])
                    var x = rest_imm[unsafe_offset=v * 3 + 0]
                    var y = rest_imm[unsafe_offset=v * 3 + 1]
                    var z = rest_imm[unsafe_offset=v * 3 + 2]
                    var wx = wt * x
                    var wy = wt * y
                    var wz = wt * z
                    a0 += wx * x
                    a1 += wx * y
                    a2 += wx * z
                    a3 += wx
                    a4 += wy * y
                    a5 += wy * z
                    a6 += wy
                    a7 += wz * z
                    a8 += wz
                    a9 += wt
                var base = p * 10
                t.moments_out[unsafe_offset=base + 0] = a0
                t.moments_out[unsafe_offset=base + 1] = a1
                t.moments_out[unsafe_offset=base + 2] = a2
                t.moments_out[unsafe_offset=base + 3] = a3
                t.moments_out[unsafe_offset=base + 4] = a4
                t.moments_out[unsafe_offset=base + 5] = a5
                t.moments_out[unsafe_offset=base + 6] = a6
                t.moments_out[unsafe_offset=base + 7] = a7
                t.moments_out[unsafe_offset=base + 8] = a8
                t.moments_out[unsafe_offset=base + 9] = a9
            for a in range(NUM_JOINTS):
                var e0 = Int(t.r5_off[unsafe_offset=a])
                var e1 = Int(t.r5_off[unsafe_offset=a + 1])
                var m0: Float32 = 0.0
                var m1: Float32 = 0.0
                var m2: Float32 = 0.0
                var m3: Float32 = 0.0
                for e in range(e0, e1):
                    var wt = t.r5_w[unsafe_offset=e]
                    var v = Int(t.r5_v[unsafe_offset=e])
                    m0 += wt * rest_imm[unsafe_offset=v * 3 + 0]
                    m1 += wt * rest_imm[unsafe_offset=v * 3 + 1]
                    m2 += wt * rest_imm[unsafe_offset=v * 3 + 2]
                    m3 += wt
                t.mu_out[unsafe_offset=a * 4 + 0] = m0
                t.mu_out[unsafe_offset=a * 4 + 1] = m1
                t.mu_out[unsafe_offset=a * 4 + 2] = m2
                t.mu_out[unsafe_offset=a * 4 + 3] = m3

    sync_parallelize(id_worker, NUM_JOINTS + 1, ctx)
