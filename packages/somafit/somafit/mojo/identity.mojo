"""Per-identity CPU stage used by ALL backends (CPU, NVIDIA GPU, Apple GPU): MANO shaping, template repose, moments and 25 parallel RBF solves."""

from max.algorithm import sync_parallelize
from max.gpu.host import DeviceContext
from std.math import copysign, rsqrt, sqrt

from math3d import (
    LBS_K,
    MANO_JOINTS,
    MANO_VERTS,
    MID_VERTS,
    NUM_BETAS,
    NUM_JOINTS,
    RBF_MAX_N,
    XLO_VERTS,
    F32Ptr,
    ImmF32Ptr,
    ImmI32Ptr,
    SE3f,
    Vec3f,
    load_mat3,
    load_vec3,
    load_xf,
    local_xf,
    parent_id,
    store_vec3,
    store_xf,
    tet_point,
)
from phases import phase_skel_transfer
from slots import HostBuffers, TableCounts, count_of
from team import Serial

comptime CPU_RBF_STRIDE: Int = RBF_MAX_N
comptime CPU_RBF_PER_JOINT: Int = CPU_RBF_STRIDE * CPU_RBF_STRIDE + 20 * CPU_RBF_STRIDE
comptime VW: Int = 16


@inline(.always)
def _dot_simd(a: ImmF32Ptr, b: ImmF32Ptr, n: Int) -> Float32:
    var nv = (n // VW) * VW
    var acc = SIMD[DType.float32, VW](0.0)
    for k in range(0, nv, VW):
        acc += a.unsafe_offset(k).unsafe_load[width=VW]() * b.unsafe_offset(k).unsafe_load[width=VW]()
    var s = acc.reduce_add()
    for k in range(nv, n):
        s += a[unsafe_offset=k] * b[unsafe_offset=k]
    return s


def _template_skel_repose[
    is_mid: Bool
](rest0: ImmF32Ptr, src_mesh: ImmF32Ptr, nv: Int, h: HostBuffers, c: TableCounts, rest_out: F32Ptr, bind_out: F32Ptr):
    var s_jpos = Array[Float32, NUM_JOINTS * 3](fill=0.0)
    var s_Hbuf = Array[Float32, NUM_JOINTS * 9](fill=0.0)
    var s_Rinit = Array[Float32, NUM_JOINTS * 9](fill=0.0)
    var s_Rworld = Array[Float32, NUM_JOINTS * 9](fill=0.0)
    var s_fitted = Array[Float32, NUM_JOINTS * 12](fill=0.0)
    var s_local = Array[Float32, NUM_JOINTS * 12](fill=0.0)
    var s_world = Array[Float32, NUM_JOINTS * 12](fill=0.0)
    var s_bone = Array[Float32, NUM_JOINTS * 12](fill=0.0)
    var pj = F32Ptr(unsafe_from_address=Int(s_jpos.unsafe_ptr()))
    var pH = F32Ptr(unsafe_from_address=Int(s_Hbuf.unsafe_ptr()))
    var pRi = F32Ptr(unsafe_from_address=Int(s_Rinit.unsafe_ptr()))
    var pRw = F32Ptr(unsafe_from_address=Int(s_Rworld.unsafe_ptr()))
    var pf = F32Ptr(unsafe_from_address=Int(s_fitted.unsafe_ptr()))
    var pl = F32Ptr(unsafe_from_address=Int(s_local.unsafe_ptr()))
    var pw = F32Ptr(unsafe_from_address=Int(s_world.unsafe_ptr()))
    var pb = F32Ptr(unsafe_from_address=Int(s_bone.unsafe_ptr()))

    comptime P: StaticString = "m" if is_mid else "x"
    phase_skel_transfer[1, Serial, True](
        Serial(),
        rest0,
        h.i32[P + "_reg_col"](),
        h.f32[P + "_reg_val"](),
        count_of[P + "_reg_nc"](c),
        h.i32[P + "_reg_c_seg"](),
        h.i32[P + "_reg_c_start"](),
        h.i32[P + "_reg_c_len"](),
        count_of[P + "_rs_nk"](c),
        h.i32[P + "_rs_joint"](),
        h.i32[P + "_rs_seg_off"](),
        h.i32[P + "_rs_vid"](),
        h.f32[P + "_rs_centered"](),
        count_of[P + "_rs_nc"](c),
        h.i32[P + "_rs_c_seg"](),
        h.i32[P + "_rs_c_start"](),
        h.i32[P + "_rs_c_len"](),
        rest0,
        h.f32["tmpl_bind"](),
        pj,
        pH,
        pRi,
        pRw,
    )
    var tmpl_local = h.f32["tmpl_local"]()
    for j in range(NUM_JOINTS):
        store_xf[1](pf, j, SE3f(load_mat3[1](pRw, j), load_vec3[1](pj, j)))
    for j in range(NUM_JOINTS):
        var TL = load_xf[1](tmpl_local, j)
        store_xf[1](pl, j, SE3f(TL.R, TL.t if j == 0 else local_xf(pf, j).t))
    for j in range(NUM_JOINTS):
        var Wj = load_xf[1](pl, 0) if j == 0 else load_xf[1](pw, parent_id(j)).mul(load_xf[1](pl, j))
        store_xf[1](pw, j, Wj)
        store_xf[1](pb, j, Wj.mul(load_xf[1](pf, j).inv()))
        store_xf[1](bind_out, j, Wj)

    var ln = h.i32["l8n"]() if is_mid else h.i32["x_lbs_n"]()
    var li = h.i32["l8i"]() if is_mid else h.i32["x_lbs_idx"]()
    var lw = h.f32["l8w"]() if is_mid else h.f32["x_lbs_w"]()
    for v in range(nv):
        var x = load_vec3[1](src_mesh, v)
        var acc = Vec3f.zero()
        for s in range(Int(ln[unsafe_offset=v])):
            var idx = s * MID_VERTS + v if is_mid else v * LBS_K + s
            acc = acc + load_xf[1](pb, Int(li[unsafe_offset=idx])).transform(x).scale(lw[unsafe_offset=idx])
        store_vec3[1](rest_out, v, acc)


def _solve_one_rbf(j: Int, rest: ImmF32Ptr, bind: ImmF32Ptr, rbf_off: ImmI32Ptr, rbf_col: ImmI32Ptr, ws: F32Ptr, out_val: F32Ptr):
    """Null-space RBF solver for joint j: float32 Householder QR + SIMD Cholesky."""
    comptime S: Int = CPU_RBF_STRIDE
    var e0 = Int(rbf_off[unsafe_offset=j])
    var N = Int(rbf_off[unsafe_offset=j + 1]) - e0
    var n2 = N - 4
    var C = ws
    var Xx = C.unsafe_offset(S * S)
    var Xy = Xx.unsafe_offset(S)
    var Xz = Xy.unsafe_offset(S)
    var U = Xz.unsafe_offset(S)
    var Z = U.unsafe_offset(4 * S)
    var A = Z.unsafe_offset(4 * S)
    var phi = A.unsafe_offset(4 * S)
    var bvec = phi.unsafe_offset(S)
    var wt = bvec.unsafe_offset(S)

    var q = load_xf[1](bind, j).t
    for i in range(N):
        var p = load_vec3[1](rest, Int(rbf_col[unsafe_offset=e0 + i]))
        Xx[unsafe_offset=i] = p.x
        Xy[unsafe_offset=i] = p.y
        Xz[unsafe_offset=i] = p.z
        phi[unsafe_offset=i] = (p - q).norm()
        Z[unsafe_offset=i] = 1.0
        Z[unsafe_offset=S + i] = p.x
        Z[unsafe_offset=2 * S + i] = p.y
        Z[unsafe_offset=3 * S + i] = p.z

    var R = Array[Float32, 16](fill=0.0)
    var Tm = Array[Float32, 16](fill=0.0)
    var tau = Array[Float32, 4](fill=0.0)
    for m in range(4):
        var s: Float32 = 0.0
        for i in range(m, N):
            var zv = Z[unsafe_offset=m * S + i]
            s += zv * zv
        var xm = Z[unsafe_offset=m * S + m]
        var alpha = -copysign(sqrt(s), xm)
        var vn2 = s - xm * xm + (xm - alpha) * (xm - alpha)
        var inv = rsqrt(vn2) if vn2 > 0.0 else Float32(0.0)
        tau[m] = Float32(2.0) if vn2 > 0.0 else Float32(0.0)
        for i in range(N):
            U[unsafe_offset=m * S + i] = ((Float32(0.0) if i < m else Z[unsafe_offset=m * S + i]) - (alpha if i == m else Float32(0.0))) * inv
        for c in range(m + 1, 4):
            var dot: Float32 = 0.0
            for i in range(m, N):
                dot += U[unsafe_offset=m * S + i] * Z[unsafe_offset=c * S + i]
            var sc = tau[m] * dot
            for i in range(m, N):
                Z[unsafe_offset=c * S + i] -= sc * U[unsafe_offset=m * S + i]
        R[4 * m + m] = alpha if vn2 > 0.0 else xm
        for c in range(m + 1, 4):
            R[4 * m + c] = Z[unsafe_offset=c * S + m]

    var G = Array[Float32, 16](fill=0.0)
    for a in range(4):
        for b in range(a + 1, 4):
            G[4 * a + b] = _dot_simd(U.unsafe_offset(a * S), U.unsafe_offset(b * S), N)
    for m in range(4):
        Tm[4 * m + m] = tau[m]
        for r in range(m):
            var acc: Float32 = 0.0
            for c in range(r, m):
                acc += Tm[4 * r + c] * G[4 * c + m]
            Tm[4 * r + m] = -tau[m] * acc

    var cc: Array[Float32, 4] = [1.0, q.x, q.y, q.z]
    var w1 = Array[Float32, 4](fill=0.0)
    for m in range(4):
        var acc = cc[m]
        for r in range(m):
            acc -= R[4 * r + m] * w1[r]
        w1[m] = acc / R[4 * m + m]
        wt[unsafe_offset=m] = w1[m]

    var npad = ((N + VW - 1) // VW) * VW
    for k in range(N, npad):
        Xx[unsafe_offset=k] = 0.0
        Xy[unsafe_offset=k] = 0.0
        Xz[unsafe_offset=k] = 0.0
        comptime for m in range(4):
            U[unsafe_offset=m * S + k] = 0.0
    for i in range(N):
        var xi = SIMD[DType.float32, VW](Xx[unsafe_offset=i])
        var yi = SIMD[DType.float32, VW](Xy[unsafe_offset=i])
        var zi = SIMD[DType.float32, VW](Xz[unsafe_offset=i])
        var zv = Array[SIMD[DType.float32, VW], 4](fill=SIMD[DType.float32, VW](0.0))
        for k in range(0, npad, VW):
            var dx = xi - Xx.unsafe_offset(k).unsafe_load[width=VW]()
            var dy = yi - Xy.unsafe_offset(k).unsafe_load[width=VW]()
            var dz = zi - Xz.unsafe_offset(k).unsafe_load[width=VW]()
            var d = sqrt(dx * dx + dy * dy + dz * dz)
            comptime for m in range(4):
                zv[m] += d * U.unsafe_offset(m * S + k).unsafe_load[width=VW]()
        comptime for m in range(4):
            Z[unsafe_offset=m * S + i] = zv[m].reduce_add() + Float32(1.0e-8) * U[unsafe_offset=m * S + i]

    var Y = Array[Float32, 16](fill=0.0)
    var uphi = Array[Float32, 4](fill=0.0)
    var TY = Array[Float32, 16](fill=0.0)
    var Mm = Array[Float32, 16](fill=0.0)
    var sv = Array[Float32, 4](fill=0.0)
    for a in range(4):
        uphi[a] = _dot_simd(U.unsafe_offset(a * S), phi, N)
        for b in range(4):
            Y[4 * a + b] = _dot_simd(U.unsafe_offset(a * S), Z.unsafe_offset(b * S), N)
    for a in range(4):
        for c in range(4):
            sv[a] += Tm[4 * c + a] * uphi[c]
        for b in range(4):
            for c in range(4):
                TY[4 * a + b] += Tm[4 * c + a] * Y[4 * c + b]
    for a in range(4):
        for b in range(4):
            for c in range(4):
                Mm[4 * a + b] += TY[4 * a + c] * Tm[4 * c + b]
    for i in range(N):
        comptime for m in range(4):
            A[unsafe_offset=m * S + i] = (
                Z[unsafe_offset=i] * Tm[m]
                + Z[unsafe_offset=S + i] * Tm[4 + m]
                + Z[unsafe_offset=2 * S + i] * Tm[8 + m]
                + Z[unsafe_offset=3 * S + i] * Tm[12 + m]
            )

    for r in range(n2):
        var i = r + 4
        var ui = Array[Float32, 4](fill=0.0)
        var ci = Array[Float32, 4](fill=0.0)
        comptime for m in range(4):
            ui[m] = U[unsafe_offset=m * S + i]
        comptime for m in range(4):
            ci[m] = ui[0] * Mm[m] + ui[1] * Mm[4 + m] + ui[2] * Mm[8 + m] + ui[3] * Mm[12 + m] - A[unsafe_offset=m * S + i]
        var row = C.unsafe_offset(r * S)
        var xi = Xx[unsafe_offset=i]
        var yi = Xy[unsafe_offset=i]
        var zi = Xz[unsafe_offset=i]
        var rv = ((r + 1) // VW) * VW
        for c in range(0, rv, VW):
            var k = c + 4
            var dx = SIMD[DType.float32, VW](xi) - Xx.unsafe_offset(k).unsafe_load[width=VW]()
            var dy = SIMD[DType.float32, VW](yi) - Xy.unsafe_offset(k).unsafe_load[width=VW]()
            var dz = SIMD[DType.float32, VW](zi) - Xz.unsafe_offset(k).unsafe_load[width=VW]()
            var bv = sqrt(dx * dx + dy * dy + dz * dz)
            comptime for m in range(4):
                bv += (
                    SIMD[DType.float32, VW](ci[m]) * U.unsafe_offset(m * S + k).unsafe_load[width=VW]()
                    - SIMD[DType.float32, VW](ui[m]) * A.unsafe_offset(m * S + k).unsafe_load[width=VW]()
                )
            row.unsafe_offset(c).unsafe_store(-bv)
        for c in range(rv, r + 1):
            var k = c + 4
            var dx = xi - Xx[unsafe_offset=k]
            var dy = yi - Xy[unsafe_offset=k]
            var dz = zi - Xz[unsafe_offset=k]
            var bv = sqrt(dx * dx + dy * dy + dz * dz)
            comptime for m in range(4):
                bv += ci[m] * U[unsafe_offset=m * S + k] - ui[m] * A[unsafe_offset=m * S + k]
            row[unsafe_offset=c] = -bv
        row[unsafe_offset=r] -= Float32(1.0e-8)
        var rhs = -(phi[unsafe_offset=i] - (ui[0] * sv[0] + ui[1] * sv[1] + ui[2] * sv[2] + ui[3] * sv[3]))
        for k in range(4):
            var dx = xi - Xx[unsafe_offset=k]
            var dy = yi - Xy[unsafe_offset=k]
            var dz = zi - Xz[unsafe_offset=k]
            var bv = sqrt(dx * dx + dy * dy + dz * dz)
            comptime for m in range(4):
                bv += ci[m] * U[unsafe_offset=m * S + k] - ui[m] * A[unsafe_offset=m * S + k]
            rhs += bv * w1[k]
        bvec[unsafe_offset=r] = rhs

    for r in range(n2):
        var rr = C.unsafe_offset(r * S)
        for c in range(r):
            var rc = C.unsafe_offset(c * S)
            rr[unsafe_offset=c] = (rr[unsafe_offset=c] - _dot_simd(rr, rc, c)) * rc[unsafe_offset=c]
        rr[unsafe_offset=r] = Float32(1.0) / sqrt(max(rr[unsafe_offset=r] - _dot_simd(rr, rr, r), Float32(1.0e-30)))
    for r in range(n2):
        var rr = C.unsafe_offset(r * S)
        bvec[unsafe_offset=r] = (bvec[unsafe_offset=r] - _dot_simd(rr, bvec, r)) * rr[unsafe_offset=r]
    for r_rev in range(n2):
        var r = n2 - 1 - r_rev
        var rr = C.unsafe_offset(r * S)
        var xr = bvec[unsafe_offset=r] * rr[unsafe_offset=r]
        bvec[unsafe_offset=r] = xr
        var xv = SIMD[DType.float32, VW](xr)
        var rv = (r // VW) * VW
        for k in range(0, rv, VW):
            bvec.unsafe_offset(k).unsafe_store(bvec.unsafe_offset(k).unsafe_load[width=VW]() - rr.unsafe_offset(k).unsafe_load[width=VW]() * xv)
        for k in range(rv, r):
            bvec[unsafe_offset=k] -= rr[unsafe_offset=k] * xr
    for i in range(n2):
        wt[unsafe_offset=4 + i] = bvec[unsafe_offset=i]

    var ts = Array[Float32, 4](fill=0.0)
    var s4 = Array[Float32, 4](fill=0.0)
    comptime for a in range(4):
        s4[a] = _dot_simd(U.unsafe_offset(a * S), wt, N)
    for a in range(4):
        ts[a] = Tm[4 * a] * s4[0] + Tm[4 * a + 1] * s4[1] + Tm[4 * a + 2] * s4[2] + Tm[4 * a + 3] * s4[3]
    for i in range(N):
        out_val[unsafe_offset=e0 + i] = wt[unsafe_offset=i] - (
            U[unsafe_offset=i] * ts[0] + U[unsafe_offset=S + i] * ts[1] + U[unsafe_offset=2 * S + i] * ts[2] + U[unsafe_offset=3 * S + i] * ts[3]
        )


def prepare_identity_cpu(ctx: DeviceContext.CPU, rbf_ws_base: F32Ptr, h: HostBuffers, c: TableCounts):
    var betas = h.f32["betas"]()
    var vt = h.f32["mano_v_template"]()
    var sd = h.f32["mano_shapedirs"]()
    var shaped = h.mut_f32["shaped"]()
    var mano_J = h.mut_f32["mano_J"]()
    var wreg = h.f32["mano_J_regressor"]()
    var b = Array[Float32, NUM_BETAS](fill=0.0)
    for k in range(NUM_BETAS):
        b[k] = betas[unsafe_offset=k]
    for i in range(MANO_VERTS * 3):
        var acc: Float32 = 0.0
        comptime for k in range(NUM_BETAS):
            acc += sd[unsafe_offset=i * NUM_BETAS + k] * b[k]
        shaped[unsafe_offset=i] = vt[unsafe_offset=i] + acc
    for o in range(MANO_JOINTS * 3):
        var j = o // 3
        var ch = o % 3
        var acc: Float32 = 0.0
        for i in range(MANO_VERTS):
            acc += wreg[unsafe_offset=j * MANO_VERTS + i] * shaped[unsafe_offset=i * 3 + ch]
        mano_J[unsafe_offset=o] = acc
    var wrist = load_vec3[1](mano_J, 0)
    var rest0 = h.mut_f32["rest0"]()
    var rest0x = h.mut_f32["rest0x"]()
    var m2m_c = h.i32["mano_tri"]()
    var m2m_b = h.f32["mano_bary"]()
    var m2x_c = h.i32["xlo_tri"]()
    var m2x_b = h.f32["xlo_bary"]()
    for i in range(MID_VERTS):
        store_vec3[1](rest0, i, tet_point[1](shaped, m2m_c, m2m_b, i) - wrist)
    for i in range(XLO_VERTS):
        store_vec3[1](rest0x, i, tet_point[1](rest0, m2x_c, m2x_b, i))

    def skel_worker(idx: Int) {imm}:
        if idx == 0:
            _template_skel_repose[True](h.f32["rest0"](), h.f32["rest0"](), MID_VERTS, h, c, h.mut_f32["rest"](), h.mut_f32["bind"]())
        else:
            _template_skel_repose[False](h.f32["rest0"](), h.f32["rest0x"](), XLO_VERTS, h, c, h.mut_f32["restx"](), h.mut_f32["bindx"]())

    sync_parallelize(skel_worker, 2, ctx)

    var bind = h.f32["bind"]()
    var bindx = h.f32["bindx"]()
    for j in range(NUM_JOINTS):
        store_xf[1](h.mut_f32["binv"](), j, load_xf[1](bind, j).inv())
        store_vec3[1](h.mut_f32["bind_lt"](), j, local_xf(bind, j).t)
        store_xf[1](h.mut_f32["bindx_inv"](), j, load_xf[1](bindx, j).inv())
        store_vec3[1](h.mut_f32["bindx_lt"](), j, local_xf(bindx, j).t)

    def id_worker(task: Int) {imm}:
        var rest = h.f32["rest"]()
        if task < NUM_JOINTS:
            _solve_one_rbf(
                task,
                rest,
                h.f32["bind"](),
                h.i32["rbf_off"](),
                h.i32["rbf_col"](),
                rbf_ws_base.unsafe_offset(task * CPU_RBF_PER_JOINT),
                h.mut_f32["rbf_val"](),
            )
        else:
            var pair_off = h.i32["pair_off"]()
            var pair_v = h.i32["pair_v"]()
            var pair_w = h.f32["pair_w"]()
            var mom = h.mut_f32["moments"]()
            for p in range(count_of["npairs"](c)):
                var a = Array[Float32, 10](fill=0.0)
                for e in range(Int(pair_off[unsafe_offset=p]), Int(pair_off[unsafe_offset=p + 1])):
                    var wt = pair_w[unsafe_offset=e]
                    var rv = load_vec3[1](rest, Int(pair_v[unsafe_offset=e]))
                    var wx = wt * rv.x
                    var wy = wt * rv.y
                    var wz = wt * rv.z
                    a[0] += wx * rv.x
                    a[1] += wx * rv.y
                    a[2] += wx * rv.z
                    a[3] += wx
                    a[4] += wy * rv.y
                    a[5] += wy * rv.z
                    a[6] += wy
                    a[7] += wz * rv.z
                    a[8] += wz
                    a[9] += wt
                comptime for k in range(10):
                    mom[unsafe_offset=p * 10 + k] = a[k]
            var r5_off = h.i32["r5_off"]()
            var r5_v = h.i32["r5_v"]()
            var r5_w = h.f32["r5_w"]()
            var mu = h.mut_f32["mu"]()
            for j in range(NUM_JOINTS):
                var m0: Float32 = 0.0
                var m1: Float32 = 0.0
                var m2: Float32 = 0.0
                var m3: Float32 = 0.0
                for e in range(Int(r5_off[unsafe_offset=j]), Int(r5_off[unsafe_offset=j + 1])):
                    var wt = r5_w[unsafe_offset=e]
                    var rv = load_vec3[1](rest, Int(r5_v[unsafe_offset=e]))
                    m0 += wt * rv.x
                    m1 += wt * rv.y
                    m2 += wt * rv.z
                    m3 += wt
                mu[unsafe_offset=j * 4 + 0] = m0
                mu[unsafe_offset=j * 4 + 1] = m1
                mu[unsafe_offset=j * 4 + 2] = m2
                mu[unsafe_offset=j * 4 + 3] = m3

    sync_parallelize(id_worker, NUM_JOINTS + 1, ctx)
