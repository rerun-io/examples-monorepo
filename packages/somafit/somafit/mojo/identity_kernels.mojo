"""Per-identity GPU kernels for somafit: MANO shape + transfers, template skeleton repose, moments, tiled null-space RBF."""

from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, WARP_SIZE, block_idx, thread_idx
from max.gpu.memory import AddressSpace, external_memory
from max.gpu.primitives import warp
from max.gpu.sync import barrier, syncwarp
from std.atomic import Atomic, Ordering
from std.math import copysign, rsqrt, sqrt
from std.memory import stack_allocation
from std.utils.static_tuple import StaticTuple

from hand import (
    LBS_K,
    MANO_JOINTS,
    MANO_VERTS,
    MID_VERTS,
    NPAIR_MAX,
    NUM_BETAS,
    NUM_JOINTS,
    RBF_MAX_N,
    RBF_PSTRIDE,
    XLO_VERTS,
    ancestor_chain,
    local_xf,
)
from math3d import F32Ptr, ImmF32Ptr, ImmI32Ptr, SE3f, ScratchPtr, Vec3f, load_mat3, load_vec3, load_xf, store_mat3, store_vec3, store_xf, tet_point
from phases import phase_skel_transfer
from team import Block, warp_reduce_sum_f, warp_xor_sum_f


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](1024))
def id_mano_kernel(
    betas: ImmF32Ptr,
    vt: ImmF32Ptr,
    sd: ImmF32Ptr,
    wreg: ImmF32Ptr,
    m2m_c: ImmI32Ptr,
    m2m_b: ImmF32Ptr,
    m2x_c: ImmI32Ptr,
    m2x_b: ImmF32Ptr,
    shaped: F32Ptr,
    rest0: F32Ptr,
    rest0x: F32Ptr,
    mano_J: F32Ptr,
):
    """MANO shape blendshapes + rest joints + wrist centering + tet transfers MANO -> mid -> XLO (1 block x 1024).

    `wreg` is MANO's whole J_regressor (16 x 778, the wrist first): the 16 rest joints go to `mano_J` for the per-frame
    posing (`phases.phase_pose_mano`)."""
    comptime assert WARP_SIZE == 32, "one warp of 32 lanes per joint coordinate"
    var tid = thread_idx.x
    var lane = tid & 31
    var w = tid >> 5

    var b = Array[Float32, NUM_BETAS](fill=0.0)
    comptime for k in range(NUM_BETAS):
        b[k] = betas[unsafe_offset=k]

    for i in range(tid, MANO_VERTS * 3, 1024):
        var acc: Float32 = 0.0
        comptime for k in range(NUM_BETAS):
            acc += sd[unsafe_offset=i * NUM_BETAS + k] * b[k]
        shaped[unsafe_offset=i] = vt[unsafe_offset=i] + acc
    barrier()

    for o in range(w, MANO_JOINTS * 3, 32):  # one warp per joint coordinate
        var j = o // 3
        var c = o % 3
        var acc: Float32 = 0.0
        for i in range(lane, MANO_VERTS, 32):
            acc += wreg[unsafe_offset=j * MANO_VERTS + i] * shaped[unsafe_offset=i * 3 + c]
        acc = warp_reduce_sum_f(acc)
        if lane == 0:
            mano_J[unsafe_offset=o] = acc
    barrier()

    var wrist = load_vec3[1](mano_J, 0)  # MANO's rest wrist joint: the meshes are centred on it
    for i in range(tid, MID_VERTS, 1024):
        store_vec3[1](rest0, i, tet_point[1](shaped, m2m_c, m2m_b, i) - wrist)
    barrier()

    for i in range(tid, XLO_VERTS, 1024):
        store_vec3[1](rest0x, i, tet_point[1](rest0, m2x_c, m2x_b, i))


@inline(.always)
def _fk_chain_xf(s_loc: ScratchPtr[AddressSpace.SHARED], j: Int) -> SE3f:
    """World frame of joint j from the local frames `s_loc`, composed down its ancestor chain in one thread."""
    var chain = Array[Int, 6](fill=0)
    var n = ancestor_chain(j, chain)
    var W = load_xf[1](s_loc, chain[n - 1])
    for step in range(n - 2, -1, -1):
        W = W.mul(load_xf[1](s_loc, chain[step]))
    return W


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256))
def id_template_skel_kernel(
    rest0: ImmF32Ptr,
    tmpl_bind: ImmF32Ptr,
    tmpl_local: ImmF32Ptr,
    # mid template skel
    m_reg_off: ImmI32Ptr,
    m_reg_col: ImmI32Ptr,
    m_reg_val: ImmF32Ptr,
    m_reg_nchunks_i32: Int32,
    m_reg_c_seg: ImmI32Ptr,
    m_reg_c_start: ImmI32Ptr,
    m_reg_c_len: ImmI32Ptr,
    m_rs_nk_i32: Int32,
    m_rs_joint: ImmI32Ptr,
    m_rs_seg_off: ImmI32Ptr,
    m_rs_vid: ImmI32Ptr,
    m_rs_centered: ImmF32Ptr,
    m_rs_nchunks_i32: Int32,
    m_rs_c_seg: ImmI32Ptr,
    m_rs_c_start: ImmI32Ptr,
    m_rs_c_len: ImmI32Ptr,
    mlbs_idx: ImmI32Ptr,
    mlbs_w: ImmF32Ptr,
    rest_out: F32Ptr,
    bind_out: F32Ptr,
    # xlo template skel
    x_reg_off: ImmI32Ptr,
    x_reg_col: ImmI32Ptr,
    x_reg_val: ImmF32Ptr,
    x_reg_nchunks_i32: Int32,
    x_reg_c_seg: ImmI32Ptr,
    x_reg_c_start: ImmI32Ptr,
    x_reg_c_len: ImmI32Ptr,
    x_rs_nk_i32: Int32,
    x_rs_joint: ImmI32Ptr,
    x_rs_seg_off: ImmI32Ptr,
    x_rs_vid: ImmI32Ptr,
    x_rs_centered: ImmF32Ptr,
    x_rs_nchunks_i32: Int32,
    x_rs_c_seg: ImmI32Ptr,
    x_rs_c_start: ImmI32Ptr,
    x_rs_c_len: ImmI32Ptr,
    rest0x: ImmF32Ptr,
    xlbs_idx: ImmI32Ptr,
    xlbs_w: ImmF32Ptr,
    restx_out: F32Ptr,
    bindx_out: F32Ptr,
):
    """2 blocks x 256: block 0 = mid template transfer + repose, block 1 = XLO template transfer + repose."""
    var is_mid = block_idx.x == 0
    var tid = thread_idx.x

    var s_jpos = stack_allocation[NUM_JOINTS * 3, Float32, address_space=.SHARED]()
    var s_Hbuf = stack_allocation[NUM_JOINTS * 9, Float32, address_space=.SHARED]()
    var s_Rinit = stack_allocation[NUM_JOINTS * 9, Float32, address_space=.SHARED]()
    var s_Rworld = stack_allocation[NUM_JOINTS * 9, Float32, address_space=.SHARED]()
    var s_fitted = stack_allocation[NUM_JOINTS * 12, Float32, alignment=16, address_space=.SHARED]()
    var s_local = stack_allocation[NUM_JOINTS * 12, Float32, alignment=16, address_space=.SHARED]()
    var s_world = stack_allocation[NUM_JOINTS * 12, Float32, alignment=16, address_space=.SHARED]()
    var s_bone = stack_allocation[NUM_JOINTS * 12, Float32, alignment=16, address_space=.SHARED]()
    var s_red = stack_allocation[24, Float32, address_space=.SHARED]()

    var team = Block[256](s_red)

    if is_mid:
        phase_skel_transfer[1, Block[256], True](
            team, rest0,
            m_reg_off, m_reg_col, m_reg_val, Int(m_reg_nchunks_i32), m_reg_c_seg, m_reg_c_start, m_reg_c_len,
            Int(m_rs_nk_i32), m_rs_joint, m_rs_seg_off, m_rs_vid, m_rs_centered,
            Int(m_rs_nchunks_i32), m_rs_c_seg, m_rs_c_start, m_rs_c_len,
            rest0, tmpl_bind, s_jpos, s_Hbuf, s_Rinit, s_Rworld,
        )
    else:
        phase_skel_transfer[1, Block[256], True](
            team, rest0,
            x_reg_off, x_reg_col, x_reg_val, Int(x_reg_nchunks_i32), x_reg_c_seg, x_reg_c_start, x_reg_c_len,
            Int(x_rs_nk_i32), x_rs_joint, x_rs_seg_off, x_rs_vid, x_rs_centered,
            Int(x_rs_nchunks_i32), x_rs_c_seg, x_rs_c_start, x_rs_c_len,
            rest0, tmpl_bind, s_jpos, s_Hbuf, s_Rinit, s_Rworld,
        )

    if tid < NUM_JOINTS:
        store_xf[1](s_fitted, tid, SE3f(load_mat3[1](s_Rworld, tid), load_vec3[1](s_jpos, tid)))
    barrier()

    if tid < NUM_JOINTS:
        var TL = load_xf[1](tmpl_local, tid)
        store_xf[1](s_local, tid, SE3f(TL.R, TL.t if tid == 0 else local_xf(s_fitted, tid).t))
    barrier()

    var b_dst = bind_out if is_mid else bindx_out
    if tid < NUM_JOINTS:
        var Wj = _fk_chain_xf(s_local, tid)
        store_xf[1](s_world, tid, Wj)
        store_xf[1](s_bone, tid, Wj.mul(load_xf[1](s_fitted, tid).inv()))
        store_xf[1](b_dst, tid, Wj)
    barrier()

    var nv = MID_VERTS if is_mid else XLO_VERTS
    var src = rest0 if is_mid else rest0x
    var lbs_i = mlbs_idx if is_mid else xlbs_idx
    var lbs_w = mlbs_w if is_mid else xlbs_w
    var r_dst = rest_out if is_mid else restx_out

    for v in range(tid, nv, 256):
        var x = load_vec3[1](src, v)
        var acc = Vec3f.zero()
        comptime for s in range(8):
            var w = lbs_w[unsafe_offset=v * LBS_K + s]
            if w != 0.0:
                acc = acc + load_xf[1](s_bone, Int(lbs_i[unsafe_offset=v * LBS_K + s])).transform(x) * w
        store_vec3[1](r_dst, v, acc)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256))
def id_derive_kernel(
    rest: ImmF32Ptr,
    bind: ImmF32Ptr,
    bindx: ImmF32Ptr,
    npairs_i32: Int32,
    pair_v: ImmI32Ptr,
    pair_w: ImmF32Ptr,
    pair_nchunks_i32: Int32,
    pair_c_seg: ImmI32Ptr,
    pair_c_start: ImmI32Ptr,
    pair_c_len: ImmI32Ptr,
    r5_v: ImmI32Ptr,
    r5_w: ImmF32Ptr,
    r5_nchunks_i32: Int32,
    r5_c_seg: ImmI32Ptr,
    r5_c_start: ImmI32Ptr,
    r5_c_len: ImmI32Ptr,
    rest4_out: F32Ptr,
    binv_out: F32Ptr,
    bind_lt_out: F32Ptr,
    bindx_inv_out: F32Ptr,
    bindx_lt_out: F32Ptr,
    moments_out: F32Ptr,
    mu_out: F32Ptr,
):
    """Per-identity inverse/local bind frames, rest4, 10-moment GN pair moments, and root moments (1 block x 256)."""
    comptime assert WARP_SIZE == 32, "8 warps of 32 lanes, one chunk per warp"
    var tid = thread_idx.x
    var lane = tid & 31
    var w = tid >> 5
    var npairs = Int(npairs_i32)

    if tid < NUM_JOINTS:
        store_xf[1](binv_out, tid, load_xf[1](bind, tid).inv())
        store_vec3[1](bind_lt_out, tid, local_xf(bind, tid).t)
        store_xf[1](bindx_inv_out, tid, load_xf[1](bindx, tid).inv())
        store_vec3[1](bindx_lt_out, tid, local_xf(bindx, tid).t)

    for v in range(tid, MID_VERTS, 256):
        var rx = rest[unsafe_offset=v * 3 + 0]
        var ry = rest[unsafe_offset=v * 3 + 1]
        var rz = rest[unsafe_offset=v * 3 + 2]
        rest4_out.unsafe_offset(v * 4).unsafe_store(SIMD[DType.float32, 4](rx, ry, rz, 1.0))

    var s_mom = stack_allocation[NPAIR_MAX * 10, Float32, address_space=.SHARED]()
    var s_mu = stack_allocation[NUM_JOINTS * 4, Float32, address_space=.SHARED]()
    for i in range(tid, npairs * 10, 256):
        s_mom[unsafe_offset=i] = 0.0
    for i in range(tid, NUM_JOINTS * 4, 256):
        s_mu[unsafe_offset=i] = 0.0
    barrier()

    var p_nchunks = Int(pair_nchunks_i32)
    for c in range(w, p_nchunks, 8):
        var p = Int(pair_c_seg[unsafe_offset=c])
        var s0 = Int(pair_c_start[unsafe_offset=c])
        var ln = Int(pair_c_len[unsafe_offset=c])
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
        for e in range(s0 + lane, s0 + ln, 32):
            var wt = pair_w[unsafe_offset=e]
            var v = Int(pair_v[unsafe_offset=e])
            var x = rest[unsafe_offset=v * 3 + 0]
            var y = rest[unsafe_offset=v * 3 + 1]
            var z = rest[unsafe_offset=v * 3 + 2]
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
        a0 = warp_reduce_sum_f(a0)
        a1 = warp_reduce_sum_f(a1)
        a2 = warp_reduce_sum_f(a2)
        a3 = warp_reduce_sum_f(a3)
        a4 = warp_reduce_sum_f(a4)
        a5 = warp_reduce_sum_f(a5)
        a6 = warp_reduce_sum_f(a6)
        a7 = warp_reduce_sum_f(a7)
        a8 = warp_reduce_sum_f(a8)
        a9 = warp_reduce_sum_f(a9)
        if lane == 0:
            var base = p * 10
            _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_mom.unsafe_offset(base + 0), a0)
            _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_mom.unsafe_offset(base + 1), a1)
            _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_mom.unsafe_offset(base + 2), a2)
            _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_mom.unsafe_offset(base + 3), a3)
            _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_mom.unsafe_offset(base + 4), a4)
            _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_mom.unsafe_offset(base + 5), a5)
            _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_mom.unsafe_offset(base + 6), a6)
            _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_mom.unsafe_offset(base + 7), a7)
            _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_mom.unsafe_offset(base + 8), a8)
            _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_mom.unsafe_offset(base + 9), a9)

    var r5_nchunks = Int(r5_nchunks_i32)
    for c in range(w, r5_nchunks, 8):
        var a = Int(r5_c_seg[unsafe_offset=c])
        var s0 = Int(r5_c_start[unsafe_offset=c])
        var ln = Int(r5_c_len[unsafe_offset=c])
        var m0: Float32 = 0.0
        var m1: Float32 = 0.0
        var m2: Float32 = 0.0
        var m3: Float32 = 0.0
        for e in range(s0 + lane, s0 + ln, 32):
            var wt = r5_w[unsafe_offset=e]
            var v = Int(r5_v[unsafe_offset=e])
            m0 += wt * rest[unsafe_offset=v * 3 + 0]
            m1 += wt * rest[unsafe_offset=v * 3 + 1]
            m2 += wt * rest[unsafe_offset=v * 3 + 2]
            m3 += wt
        m0 = warp_reduce_sum_f(m0)
        m1 = warp_reduce_sum_f(m1)
        m2 = warp_reduce_sum_f(m2)
        m3 = warp_reduce_sum_f(m3)
        if lane == 0:
            var base = a * 4
            _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_mu.unsafe_offset(base + 0), m0)
            _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_mu.unsafe_offset(base + 1), m1)
            _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_mu.unsafe_offset(base + 2), m2)
            _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](s_mu.unsafe_offset(base + 3), m3)
    barrier()

    for i in range(tid, npairs * 10, 256):
        moments_out[unsafe_offset=i] = s_mom[unsafe_offset=i]
    for i in range(tid, NUM_JOINTS * 4, 256):
        mu_out[unsafe_offset=i] = s_mu[unsafe_offset=i]


@inline(.always)
def _rbf_k_entry(X: ScratchPtr[AddressSpace.SHARED], i: Int, k: Int) -> Float32:
    var d0 = X[unsafe_offset=i * 3 + 0] - X[unsafe_offset=k * 3 + 0]
    var d1 = X[unsafe_offset=i * 3 + 1] - X[unsafe_offset=k * 3 + 1]
    var d2 = X[unsafe_offset=i * 3 + 2] - X[unsafe_offset=k * 3 + 2]
    return sqrt(d0 * d0 + d1 * d1 + d2 * d2) + (Float32(1.0e-8) if i == k else Float32(0.0))


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](1024))
def id_rbf_kernel(
    rest: ImmF32Ptr,
    bind: ImmF32Ptr,
    rbf_off: ImmI32Ptr,
    rbf_col: ImmI32Ptr,
    rbf_A_off: ImmI32Ptr,
    rbf_A: F32Ptr,
    rbf_val_out: F32Ptr,
):
    """25 blocks x 1024 threads: null-space Householder QR + 32x32 tiled Cholesky (~0.33 ms / hand)."""
    var sm = external_memory[Float32, address_space=AddressSpace.SHARED, alignment=16]()
    var s_R = stack_allocation[16, Float32, address_space=.SHARED]()
    var s_Tm = stack_allocation[16, Float32, address_space=.SHARED]()
    var s_Mm = stack_allocation[16, Float32, address_space=.SHARED]()
    var s_w1 = stack_allocation[4, Float32, address_space=.SHARED]()
    var s_sv = stack_allocation[4, Float32, address_space=.SHARED]()

    comptime assert WARP_SIZE == 32, "32 warps of 32 lanes; 32 x 32 tiles"
    var j = block_idx.x
    var tid = thread_idx.x
    var lane = tid & 31
    var w = tid >> 5
    comptime nt: Int = 1024
    comptime nwarps: Int = 32

    var e0 = Int(rbf_off[unsafe_offset=j])
    var N = Int(rbf_off[unsafe_offset=j + 1]) - e0
    var n2 = N - 4

    var X = sm
    var U = X.unsafe_offset(3 * RBF_MAX_N)
    var Z = U.unsafe_offset(4 * RBF_MAX_N)
    var A = Z.unsafe_offset(4 * RBF_MAX_N)
    var phi = A.unsafe_offset(4 * RBF_MAX_N)
    var wt = phi.unsafe_offset(RBF_MAX_N)
    var colk = wt.unsafe_offset(RBF_MAX_N)
    var bvec = colk.unsafe_offset(RBF_MAX_N)
    var Dt = bvec.unsafe_offset(RBF_MAX_N)
    var Li = Dt.unsafe_offset(32 * 33)
    var Pn = Li.unsafe_offset(32 * 33 + 8)

    var ntile = (n2 + 31) // 32
    var npad = 32 * ntile
    var ld = npad
    var C = rbf_A.unsafe_offset(Int(rbf_A_off[unsafe_offset=j]))

    var qx = bind[unsafe_offset=j * 12 + 3]
    var qy = bind[unsafe_offset=j * 12 + 7]
    var qz = bind[unsafe_offset=j * 12 + 11]

    for i in range(tid, N, nt):
        var vid = Int(rbf_col[unsafe_offset=e0 + i])
        var px = rest[unsafe_offset=vid * 3 + 0]
        var py = rest[unsafe_offset=vid * 3 + 1]
        var pz = rest[unsafe_offset=vid * 3 + 2]
        X[unsafe_offset=i * 3 + 0] = px
        X[unsafe_offset=i * 3 + 1] = py
        X[unsafe_offset=i * 3 + 2] = pz
        var d0 = px - qx
        var d1 = py - qy
        var d2 = pz - qz
        phi[unsafe_offset=i] = sqrt(d0 * d0 + d1 * d1 + d2 * d2)
        Z[unsafe_offset=i] = 1.0
        Z[unsafe_offset=RBF_MAX_N + i] = px
        Z[unsafe_offset=2 * RBF_MAX_N + i] = py
        Z[unsafe_offset=3 * RBF_MAX_N + i] = pz
    barrier()

    # Householder QR of P (N x 4) + compact WY T on warp 0
    if w == 0:
        var tau = Array[Float32, 4](fill=0.0)
        for m in range(4):
            var s: Float32 = 0.0
            for i in range(m + lane, N, 32):
                var zv = Z[unsafe_offset=m * RBF_MAX_N + i]
                s += zv * zv
            s = warp_xor_sum_f(s)
            var xm = Z[unsafe_offset=m * RBF_MAX_N + m]
            var alpha = -copysign(sqrt(s), xm)
            var vnorm2 = s - xm * xm + (xm - alpha) * (xm - alpha)
            var inv: Float32 = rsqrt(vnorm2) if vnorm2 > 0.0 else Float32(0.0)
            tau[m] = Float32(2.0) if vnorm2 > 0.0 else Float32(0.0)
            for i in range(lane, N, 32):
                var xv: Float32 = Float32(0.0) if i < m else Z[unsafe_offset=m * RBF_MAX_N + i]
                if i == m:
                    xv -= alpha
                U[unsafe_offset=m * RBF_MAX_N + i] = xv * inv
            syncwarp()

            var d0: Float32 = 0.0
            var d1: Float32 = 0.0
            var d2: Float32 = 0.0
            for i in range(m + lane, N, 32):
                var um = U[unsafe_offset=m * RBF_MAX_N + i]
                if m + 1 < 4:
                    d0 += um * Z[unsafe_offset=(m + 1) * RBF_MAX_N + i]
                if m + 2 < 4:
                    d1 += um * Z[unsafe_offset=(m + 2) * RBF_MAX_N + i]
                if m + 3 < 4:
                    d2 += um * Z[unsafe_offset=(m + 3) * RBF_MAX_N + i]
            d0 = warp_xor_sum_f(d0)
            d1 = warp_xor_sum_f(d1)
            d2 = warp_xor_sum_f(d2)
            for i in range(m + lane, N, 32):
                var um = tau[m] * U[unsafe_offset=m * RBF_MAX_N + i]
                if m + 1 < 4:
                    Z[unsafe_offset=(m + 1) * RBF_MAX_N + i] -= d0 * um
                if m + 2 < 4:
                    Z[unsafe_offset=(m + 2) * RBF_MAX_N + i] -= d1 * um
                if m + 3 < 4:
                    Z[unsafe_offset=(m + 3) * RBF_MAX_N + i] -= d2 * um
            syncwarp()

            if lane == 0:
                s_R[unsafe_offset=4 * m + m] = alpha if vnorm2 > 0.0 else xm
                for c in range(m + 1, 4):
                    s_R[unsafe_offset=4 * m + c] = Z[unsafe_offset=c * RBF_MAX_N + m]
            syncwarp()

        var g0: Float32 = 0.0
        var g1: Float32 = 0.0
        var g2: Float32 = 0.0
        var g3: Float32 = 0.0
        var g4: Float32 = 0.0
        var g5: Float32 = 0.0
        for i in range(lane, N, 32):
            var u0 = U[unsafe_offset=i]
            var u1 = U[unsafe_offset=RBF_MAX_N + i]
            var u2 = U[unsafe_offset=2 * RBF_MAX_N + i]
            var u3 = U[unsafe_offset=3 * RBF_MAX_N + i]
            g0 += u0 * u1
            g1 += u0 * u2
            g2 += u1 * u2
            g3 += u0 * u3
            g4 += u1 * u3
            g5 += u2 * u3
        g0 = warp_xor_sum_f(g0)
        g1 = warp_xor_sum_f(g1)
        g2 = warp_xor_sum_f(g2)
        g3 = warp_xor_sum_f(g3)
        g4 = warp_xor_sum_f(g4)
        g5 = warp_xor_sum_f(g5)
        if lane == 0:
            var G: Array[Float32, 16] = [
                0.0, g0, g1, g3,
                0.0, 0.0, g2, g4,
                0.0, 0.0, 0.0, g5,
                0.0, 0.0, 0.0, 0.0,
            ]
            for i in range(16):
                s_Tm[unsafe_offset=i] = 0.0
            for m in range(4):
                s_Tm[unsafe_offset=4 * m + m] = tau[m]
                for r in range(m):
                    var acc: Float32 = 0.0
                    for c in range(r, m):
                        acc += s_Tm[unsafe_offset=4 * r + c] * G[c * 4 + m]
                    s_Tm[unsafe_offset=4 * r + m] = -tau[m] * acc
            var cc: Array[Float32, 4] = [1.0, qx, qy, qz]
            for m in range(4):
                var acc = cc[m]
                for r in range(m):
                    acc -= s_R[unsafe_offset=4 * r + m] * s_w1[unsafe_offset=r]
                s_w1[unsafe_offset=m] = acc / s_R[unsafe_offset=4 * m + m]
    barrier()

    # Z = K U (one warp per row)
    for i in range(w, N, nwarps):
        var z0: Float32 = 0.0
        var z1: Float32 = 0.0
        var z2: Float32 = 0.0
        var z3: Float32 = 0.0
        for k in range(lane, N, 32):
            var kik = _rbf_k_entry(X, i, k)
            z0 += kik * U[unsafe_offset=k]
            z1 += kik * U[unsafe_offset=RBF_MAX_N + k]
            z2 += kik * U[unsafe_offset=2 * RBF_MAX_N + k]
            z3 += kik * U[unsafe_offset=3 * RBF_MAX_N + k]
        z0 = warp_xor_sum_f(z0)
        z1 = warp_xor_sum_f(z1)
        z2 = warp_xor_sum_f(z2)
        z3 = warp_xor_sum_f(z3)
        if lane == 0:
            Z[unsafe_offset=0 * RBF_MAX_N + i] = z0
            Z[unsafe_offset=1 * RBF_MAX_N + i] = z1
            Z[unsafe_offset=2 * RBF_MAX_N + i] = z2
            Z[unsafe_offset=3 * RBF_MAX_N + i] = z3
    barrier()

    # Y = U^T Z, U^T phi on warp 0; Mm = T^T Y T, sv = T^T U^T phi
    if w == 0:
        var y = Array[Float32, 20](fill=0.0)
        for i in range(lane, N, 32):
            var ph = phi[unsafe_offset=i]
            comptime for a in range(4):
                var ua = U[unsafe_offset=a * RBF_MAX_N + i]
                comptime for b in range(4):
                    y[4 * a + b] += ua * Z[unsafe_offset=b * RBF_MAX_N + i]
                y[16 + a] += ua * ph
        comptime for c in range(20):
            y[c] = warp_xor_sum_f(y[c])
        if lane == 0:
            var TY = Array[Float32, 16](fill=0.0)
            for a in range(4):
                for b in range(4):
                    var acc: Float32 = 0.0
                    for c in range(4):
                        acc += s_Tm[unsafe_offset=4 * c + a] * y[4 * c + b]
                    TY[4 * a + b] = acc
            for a in range(4):
                for b in range(4):
                    var acc: Float32 = 0.0
                    for c in range(4):
                        acc += TY[4 * a + c] * s_Tm[unsafe_offset=4 * c + b]
                    s_Mm[unsafe_offset=4 * a + b] = acc
            for a in range(4):
                var acc: Float32 = 0.0
                for c in range(4):
                    acc += s_Tm[unsafe_offset=4 * c + a] * y[16 + c]
                s_sv[unsafe_offset=a] = acc

    for i in range(tid, N, nt):
        comptime for m in range(4):
            var acc: Float32 = 0.0
            comptime for c in range(4):
                acc += Z[unsafe_offset=c * RBF_MAX_N + i] * s_Tm[unsafe_offset=4 * c + m]
            A[unsafe_offset=m * RBF_MAX_N + i] = acc
    barrier()

    # Form C = -B[4:, 4:] (padded to 32x32 tiles) and rhs = B[4:, :4] w1 - (Q^T phi)[4:]
    for r in range(w, npad, nwarps):
        var i = r + 4
        var cmax = 32 * (r // 32 + 1)
        var real_r = r < n2
        var ui0: Float32 = 0.0
        var ui1: Float32 = 0.0
        var ui2: Float32 = 0.0
        var ui3: Float32 = 0.0
        var ai0: Float32 = 0.0
        var ai1: Float32 = 0.0
        var ai2: Float32 = 0.0
        var ai3: Float32 = 0.0
        var uim0: Float32 = 0.0
        var uim1: Float32 = 0.0
        var uim2: Float32 = 0.0
        var uim3: Float32 = 0.0
        if real_r:
            ui0 = U[unsafe_offset=0 * RBF_MAX_N + i]
            ui1 = U[unsafe_offset=1 * RBF_MAX_N + i]
            ui2 = U[unsafe_offset=2 * RBF_MAX_N + i]
            ui3 = U[unsafe_offset=3 * RBF_MAX_N + i]
            ai0 = A[unsafe_offset=0 * RBF_MAX_N + i]
            ai1 = A[unsafe_offset=1 * RBF_MAX_N + i]
            ai2 = A[unsafe_offset=2 * RBF_MAX_N + i]
            ai3 = A[unsafe_offset=3 * RBF_MAX_N + i]
            uim0 = ui0 * s_Mm[unsafe_offset=0] + ui1 * s_Mm[unsafe_offset=4] + ui2 * s_Mm[unsafe_offset=8] + ui3 * s_Mm[unsafe_offset=12]
            uim1 = ui0 * s_Mm[unsafe_offset=1] + ui1 * s_Mm[unsafe_offset=5] + ui2 * s_Mm[unsafe_offset=9] + ui3 * s_Mm[unsafe_offset=13]
            uim2 = ui0 * s_Mm[unsafe_offset=2] + ui1 * s_Mm[unsafe_offset=6] + ui2 * s_Mm[unsafe_offset=10] + ui3 * s_Mm[unsafe_offset=14]
            uim3 = ui0 * s_Mm[unsafe_offset=3] + ui1 * s_Mm[unsafe_offset=7] + ui2 * s_Mm[unsafe_offset=11] + ui3 * s_Mm[unsafe_offset=15]
        var row = C.unsafe_offset(r * ld)
        for c in range(lane, cmax, 32):
            var val: Float32
            if real_r and c < n2:
                var k = c + 4
                var bv = _rbf_k_entry(X, i, k)
                var uk0 = U[unsafe_offset=0 * RBF_MAX_N + k]
                var uk1 = U[unsafe_offset=1 * RBF_MAX_N + k]
                var uk2 = U[unsafe_offset=2 * RBF_MAX_N + k]
                var uk3 = U[unsafe_offset=3 * RBF_MAX_N + k]
                bv += -ai0 * uk0 - A[unsafe_offset=0 * RBF_MAX_N + k] * ui0 + uim0 * uk0
                bv += -ai1 * uk1 - A[unsafe_offset=1 * RBF_MAX_N + k] * ui1 + uim1 * uk1
                bv += -ai2 * uk2 - A[unsafe_offset=2 * RBF_MAX_N + k] * ui2 + uim2 * uk2
                bv += -ai3 * uk3 - A[unsafe_offset=3 * RBF_MAX_N + k] * ui3 + uim3 * uk3
                val = -bv
            else:
                val = Float32(1.0) if r == c else Float32(0.0)
            row[unsafe_offset=c] = val
        if lane == 0:
            var rhs: Float32 = 0.0
            if real_r:
                for k in range(4):
                    var bv = _rbf_k_entry(X, i, k)
                    var uk0 = U[unsafe_offset=0 * RBF_MAX_N + k]
                    var uk1 = U[unsafe_offset=1 * RBF_MAX_N + k]
                    var uk2 = U[unsafe_offset=2 * RBF_MAX_N + k]
                    var uk3 = U[unsafe_offset=3 * RBF_MAX_N + k]
                    bv += -ai0 * uk0 - A[unsafe_offset=0 * RBF_MAX_N + k] * ui0 + uim0 * uk0
                    bv += -ai1 * uk1 - A[unsafe_offset=1 * RBF_MAX_N + k] * ui1 + uim1 * uk1
                    bv += -ai2 * uk2 - A[unsafe_offset=2 * RBF_MAX_N + k] * ui2 + uim2 * uk2
                    bv += -ai3 * uk3 - A[unsafe_offset=3 * RBF_MAX_N + k] * ui3 + uim3 * uk3
                    rhs += bv * s_w1[unsafe_offset=k]
                var qphi = phi[unsafe_offset=i] - (
                    ui0 * s_sv[unsafe_offset=0]
                    + ui1 * s_sv[unsafe_offset=1]
                    + ui2 * s_sv[unsafe_offset=2]
                    + ui3 * s_sv[unsafe_offset=3]
                )
                rhs -= qphi
            bvec[unsafe_offset=r] = rhs
    if tid < 4:
        wt[unsafe_offset=tid] = s_w1[unsafe_offset=tid]
    barrier()

    # Tiled Cholesky C = L L^T (right-looking, 32x32 tiles) with fused forward solve L y = b
    for p in range(ntile):
        var p0 = 32 * p
        var rows_below = npad - p0 - 32
        # (1) Diagonal 32x32 tile (thread (w, lane) holds (r, c))
        var a_reg = C[unsafe_offset=(p0 + w) * ld + p0 + lane]
        for k in range(32):
            if w == k and lane == k:
                Dt[unsafe_offset=k * 33 + k] = sqrt(max(a_reg, Float32(1.0e-30)))
            barrier()
            if lane == k and w > k:
                a_reg = a_reg / Dt[unsafe_offset=k * 33 + k]
                Dt[unsafe_offset=w * 33 + k] = a_reg
            barrier()
            if lane > k and lane <= w:
                a_reg -= Dt[unsafe_offset=w * 33 + k] * Dt[unsafe_offset=lane * 33 + k]
        barrier()

        if w == 0:
            var bl = bvec[unsafe_offset=p0 + lane]
            for k in range(32):
                var yk = warp.shuffle_idx(bl, UInt32(k)) / Dt[unsafe_offset=k * 33 + k]
                if lane == k:
                    bl = yk
                elif lane > k:
                    bl -= Dt[unsafe_offset=lane * 33 + k] * yk
            bvec[unsafe_offset=p0 + lane] = bl

        var x_inv: Float32 = Float32(1.0) if w == lane else Float32(0.0)
        for m in range(32):
            if w == m:
                x_inv = x_inv / Dt[unsafe_offset=m * 33 + m]
                Li[unsafe_offset=m * 33 + lane] = x_inv
            barrier()
            if w > m:
                x_inv -= Dt[unsafe_offset=w * 33 + m] * Li[unsafe_offset=m * 33 + lane]
        barrier()

        for idx in range(tid, 32 * 32, nt):
            var rr = idx >> 5
            var cc = idx & 31
            if cc <= rr:
                C[unsafe_offset=(p0 + rr) * ld + p0 + cc] = Dt[unsafe_offset=rr * 33 + cc]

        # (2) Panel solve X = A L_pp^-T
        var a_arr = Array[Float32, 9](fill=0.0)
        comptime for t in range(9):
            var rr = w + t * nwarps
            a_arr[t] = C[unsafe_offset=(p0 + 32 + rr) * ld + p0 + lane] if rr < rows_below else Float32(0.0)
        comptime for t in range(9):
            var rr = w + t * nwarps
            if rr < rows_below:
                var xv: Float32 = 0.0
                comptime for m in range(32):
                    xv += warp.shuffle_idx(a_arr[t], UInt32(m)) * Li[unsafe_offset=lane * 33 + m]
                C[unsafe_offset=(p0 + 32 + rr) * ld + p0 + lane] = xv
                Pn[unsafe_offset=lane * RBF_PSTRIDE + rr] = xv
        barrier()

        # Forward solve rhs update below tile
        for rr in range(tid, rows_below, nt):
            var acc: Float32 = 0.0
            comptime for c in range(32):
                acc += Pn[unsafe_offset=c * RBF_PSTRIDE + rr] * bvec[unsafe_offset=p0 + c]
            bvec[unsafe_offset=p0 + 32 + rr] -= acc

        # (3) Trailing SYRK/GEMM update of lower block triangle (4x4 register tiles, float4 loads/stores)
        var nb = ntile - p - 1
        var n_blk_pairs = (nb * (nb + 1)) // 2
        var slot = tid >> 6
        comptime nslots: Int = nt >> 6  # 16
        var q4 = tid & 63
        var qy = q4 >> 3
        var qx = q4 & 7
        for t in range(slot, n_blk_pairs, nslots):
            var bi = Int((sqrt(Float32(8 * t + 1)) - Float32(1.0)) * Float32(0.5))
            while ((bi + 1) * (bi + 2)) // 2 <= t:
                bi += 1
            while (bi * (bi + 1)) // 2 > t:
                bi -= 1
            var bk = t - (bi * (bi + 1)) // 2
            var ra = 32 * bi + 4 * qy
            var rb = 32 * bk + 4 * qx
            var c0 = SIMD[DType.float32, 4](0.0)
            var c1 = SIMD[DType.float32, 4](0.0)
            var c2 = SIMD[DType.float32, 4](0.0)
            var c3 = SIMD[DType.float32, 4](0.0)
            for m in range(32):
                var av = Pn.unsafe_offset(m * RBF_PSTRIDE + ra).unsafe_load[width=4]()
                var bv = Pn.unsafe_offset(m * RBF_PSTRIDE + rb).unsafe_load[width=4]()
                c0 += bv * av[0]
                c1 += bv * av[1]
                c2 += bv * av[2]
                c3 += bv * av[3]
            var row0 = C.unsafe_offset((p0 + 32 + ra + 0) * ld + p0 + 32 + rb)
            var row1 = C.unsafe_offset((p0 + 32 + ra + 1) * ld + p0 + 32 + rb)
            var row2 = C.unsafe_offset((p0 + 32 + ra + 2) * ld + p0 + 32 + rb)
            var row3 = C.unsafe_offset((p0 + 32 + ra + 3) * ld + p0 + 32 + rb)
            row0.unsafe_store(row0.unsafe_load[width=4]() - c0)
            row1.unsafe_store(row1.unsafe_load[width=4]() - c1)
            row2.unsafe_store(row2.unsafe_load[width=4]() - c2)
            row3.unsafe_store(row3.unsafe_load[width=4]() - c3)
        barrier()

    # Backward solve L^T x = y, tile by tile
    for p_rev in range(ntile):
        var p = ntile - 1 - p_rev
        var p0 = 32 * p
        var rows_below = npad - p0 - 32
        var part: Float32 = 0.0
        for rr in range(w, rows_below, nwarps):
            part += C[unsafe_offset=(p0 + 32 + rr) * ld + p0 + lane] * bvec[unsafe_offset=p0 + 32 + rr]
        Li[unsafe_offset=w * 33 + lane] = part
        for idx in range(tid, 32 * 32, nt):
            Dt[unsafe_offset=(idx >> 5) * 33 + (idx & 31)] = C[unsafe_offset=(p0 + (idx >> 5)) * ld + p0 + (idx & 31)]
        barrier()
        if w == 0:
            var acc: Float32 = 0.0
            for wi in range(nwarps):
                acc += Li[unsafe_offset=wi * 33 + lane]
            var yv = bvec[unsafe_offset=p0 + lane] - acc
            var xr: Float32 = 0.0
            for k_rev in range(32):
                var k = 31 - k_rev
                var xk = warp.shuffle_idx(yv, UInt32(k)) / Dt[unsafe_offset=k * 33 + k]
                if lane == k:
                    xr = xk
                if lane < k:
                    yv -= Dt[unsafe_offset=k * 33 + lane] * xk
            bvec[unsafe_offset=p0 + lane] = xr
        barrier()

    for i in range(tid, n2, nt):
        wt[unsafe_offset=4 + i] = bvec[unsafe_offset=i]
    barrier()

    # Back-project w = Q wt = wt - U T (U^T wt)
    if w == 0:
        var s0: Float32 = 0.0
        var s1: Float32 = 0.0
        var s2: Float32 = 0.0
        var s3: Float32 = 0.0
        for i in range(lane, N, 32):
            var wi_v = wt[unsafe_offset=i]
            s0 += U[unsafe_offset=0 * RBF_MAX_N + i] * wi_v
            s1 += U[unsafe_offset=1 * RBF_MAX_N + i] * wi_v
            s2 += U[unsafe_offset=2 * RBF_MAX_N + i] * wi_v
            s3 += U[unsafe_offset=3 * RBF_MAX_N + i] * wi_v
        s0 = warp_xor_sum_f(s0)
        s1 = warp_xor_sum_f(s1)
        s2 = warp_xor_sum_f(s2)
        s3 = warp_xor_sum_f(s3)
        if lane < 4:
            s_sv[unsafe_offset=lane] = (
                s_Tm[unsafe_offset=4 * lane + 0] * s0
                + s_Tm[unsafe_offset=4 * lane + 1] * s1
                + s_Tm[unsafe_offset=4 * lane + 2] * s2
                + s_Tm[unsafe_offset=4 * lane + 3] * s3
            )
    barrier()

    for i in range(tid, N, nt):
        rbf_val_out[unsafe_offset=e0 + i] = wt[unsafe_offset=i] - (
            U[unsafe_offset=0 * RBF_MAX_N + i] * s_sv[unsafe_offset=0]
            + U[unsafe_offset=1 * RBF_MAX_N + i] * s_sv[unsafe_offset=1]
            + U[unsafe_offset=2 * RBF_MAX_N + i] * s_sv[unsafe_offset=2]
            + U[unsafe_offset=3 * RBF_MAX_N + i] * s_sv[unsafe_offset=3]
        )
