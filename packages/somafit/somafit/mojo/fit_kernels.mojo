"""Split, high-occupancy per-frame GPU kernels for somafit.

Every algorithmic phase lives in the phase modules (`phases`, `normal_equations`, `line_search`, `median_error`), shared
with the CPU runtime; this file binds `W = 1`, `T = Block[256]`, and the compact per-kernel shared memory layouts:
- `fr_target_kernel`: MANO posed from its parameters (`phases.phase_pose_mano`) -> mid tet transfer, MANO's 21 joints out
- `mano_pose_kernel`: MANO posed from its parameters, vertices and joints out (`HandFitter.pose_mano`)
- `fr_skel_kernel`:   per-frame RBF regression + 2-stage orientation (~10 KB smem, 6 blocks/SM)
- `fr_refit_kernel`:  5-level analytical refit + O(25) root update (~7 KB smem, 6 blocks/SM)
- `fr_gn_kernel`:     3x pair-moment Lie-GN + 3x3 block LDL^T + line search + radix median (~26.4 KB smem, 2 blocks/SM),
                      its tables read from the arena
- `fr_out_kernel`:    XLO FK + LBS + float32 Shepperd axis-angle -> field-major packed output (128 threads, 12 blocks/SM)
"""

from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, global_idx, thread_idx
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.math import abs, isfinite
from std.memory import stack_allocation
from std.sys import is_apple_gpu
from std.utils.static_tuple import StaticTuple

from hand import (
    BIG_FLOATS,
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
    fk_rt_chain_f,
    mano_openpose,
    parent_id,
)
from line_search import phase_line_search
from math3d import (
    F32Ptr,
    ImmF32Ptr,
    ImmI32Ptr,
    ImmU16Ptr,
    ImmU8Ptr,
    ScratchPtr,
    Vec3f,
    kabsch_svd3,
    load_mat3,
    load_vec3,
    load_xf,
    mat3_to_rotvec,
    store_mat3,
    store_vec3,
    store_xf,
    tet_point,
    xf_apply4_f,
)
from median_error import phase_median_error
from normal_equations import phase_gn_build, phase_gn_solve_gpu_once, pidx
from phases import phase_pose_mano, phase_pose_xf, phase_refit, phase_root_update_moments, phase_skel_transfer, phase_target_moments
from slots import OUT_FIT_ERROR, OUT_JOINTS, OUT_JOINT_ROTATIONS, OUT_MANO_JOINTS, OUT_ROOT, OUT_ROTATIONS, OUT_VERTICES, ArenaTable, slot
from team import Block


@inline(.always)
def _mano_out_joint(s_J: ScratchPtr[AddressSpace.SHARED], s_mano: ScratchPtr[AddressSpace.SHARED], tips: ImmI32Ptr, o: Int) -> Vec3f:
    """MANO's joint `o` of 21 in OpenPose order, relative to the wrist: a posed joint, or a tip vertex."""
    var src = mano_openpose(o)
    if src < MANO_JOINTS:
        return load_vec3[1](s_J, src)
    return load_vec3[1](s_mano, Int(tips[unsafe_offset=src - MANO_JOINTS]))


@inline(.always)
def _pose_mano_block(
    rots: ImmF32Ptr,
    shaped: ImmF32Ptr,
    mano_J: ImmF32Ptr,
    posedirs_t: ImmF32Ptr,
    weights: ImmF32Ptr,
    s_rot: ScratchPtr[AddressSpace.SHARED],
    s_pf: ScratchPtr[AddressSpace.SHARED],
    s_A: ScratchPtr[AddressSpace.SHARED],
    s_J: ScratchPtr[AddressSpace.SHARED],
    s_mano: ScratchPtr[AddressSpace.SHARED],
    s_red: ScratchPtr[AddressSpace.SHARED],
):
    """One frame's MANO posed by this block (rotations at `rots`), centred on its wrist joint, into shared memory."""
    var tid = thread_idx.x
    if tid < MANO_ROT_FLOATS:
        s_rot[unsafe_offset=tid] = rots[unsafe_offset=tid]
    barrier()
    phase_pose_mano[1, Block[256]](Block[256](s_red), s_rot, shaped, mano_J, posedirs_t, weights, s_pf, s_A, s_J, s_mano)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256))
def fr_target_kernel(
    rots: ImmF32Ptr,
    wrist: ImmF32Ptr,
    shaped: ImmF32Ptr,
    mano_J: ImmF32Ptr,
    posedirs_t: ImmF32Ptr,
    weights: ImmF32Ptr,
    tips: ImmI32Ptr,
    m2m_c: ImmI32Ptr,
    m2m_b: ImmF32Ptr,
    out_target: F32Ptr,
    out_packed: F32Ptr,
    n_total_i32: Int32,
    f0_i32: Int32,
):
    """MANO posed from its parameters (one block per frame), then MANO -> renumbered mid tet transfer, wrist-centred; MANO's
    21 joints go to the packed output."""
    var f = block_idx.x
    var tid = thread_idx.x
    var s_rot = stack_allocation[MANO_ROT_FLOATS, Float32, address_space=.SHARED]()
    var s_pf = stack_allocation[MANO_POSE_FEATURES, Float32, address_space=.SHARED]()
    var s_A = stack_allocation[MANO_JOINTS * 12, Float32, alignment=16, address_space=.SHARED]()
    var s_J = stack_allocation[MANO_JOINTS * 3, Float32, address_space=.SHARED]()
    var s_mano = stack_allocation[MANO_VERTS * 3, Float32, address_space=.SHARED]()
    var s_red = stack_allocation[24, Float32, address_space=.SHARED]()
    _pose_mano_block(
        rots.unsafe_offset(f * MANO_ROT_FLOATS), shaped, mano_J, posedirs_t, weights, s_rot, s_pf, s_A, s_J, s_mano, s_red
    )

    var tgt = out_target.unsafe_offset(f * (MID_VERTS * 3))
    for i in range(tid, MID_VERTS, 256):
        store_vec3[1](tgt, i, tet_point[1](s_mano, m2m_c, m2m_b, i))

    if tid < MANO_OUT_JOINTS:
        var g = Int(f0_i32) + f
        var w = load_vec3[1](wrist, f)
        var o_mano = out_packed.unsafe_offset(OUT_MANO_JOINTS * Int(n_total_i32) + g * (MANO_OUT_JOINTS * 3))
        store_vec3[1](o_mano, tid, _mano_out_joint(s_J, s_mano, tips, tid) + w)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256))
def mano_pose_kernel(
    rots: ImmF32Ptr,
    wrist: ImmF32Ptr,
    shaped: ImmF32Ptr,
    mano_J: ImmF32Ptr,
    posedirs_t: ImmF32Ptr,
    weights: ImmF32Ptr,
    tips: ImmI32Ptr,
    out_verts: F32Ptr,
    out_joints: F32Ptr,
):
    """MANO posed from its parameters, world metres: 778 vertices and 21 joints (OpenPose order) per frame."""
    var f = block_idx.x
    var tid = thread_idx.x
    var s_rot = stack_allocation[MANO_ROT_FLOATS, Float32, address_space=.SHARED]()
    var s_pf = stack_allocation[MANO_POSE_FEATURES, Float32, address_space=.SHARED]()
    var s_A = stack_allocation[MANO_JOINTS * 12, Float32, alignment=16, address_space=.SHARED]()
    var s_J = stack_allocation[MANO_JOINTS * 3, Float32, address_space=.SHARED]()
    var s_mano = stack_allocation[MANO_VERTS * 3, Float32, address_space=.SHARED]()
    var s_red = stack_allocation[24, Float32, address_space=.SHARED]()
    _pose_mano_block(
        rots.unsafe_offset(f * MANO_ROT_FLOATS), shaped, mano_J, posedirs_t, weights, s_rot, s_pf, s_A, s_J, s_mano, s_red
    )
    var w = load_vec3[1](wrist, f)
    var ov = out_verts.unsafe_offset(f * (MANO_VERTS * 3))
    for v in range(tid, MANO_VERTS, 256):
        store_vec3[1](ov, v, load_vec3[1](s_mano, v) + w)
    if tid < MANO_OUT_JOINTS:
        store_vec3[1](out_joints.unsafe_offset(f * (MANO_OUT_JOINTS * 3)), tid, _mano_out_joint(s_J, s_mano, tips, tid) + w)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256))
def fr_skel_kernel(
    target: ImmF32Ptr,
    rest: ImmF32Ptr,
    bind: ImmF32Ptr,
    rbf_off: ImmI32Ptr,
    rbf_col: ImmI32Ptr,
    rbf_val: ImmF32Ptr,
    rbf_nchunks_i32: Int32,
    rbf_c_seg: ImmI32Ptr,
    rbf_c_start: ImmI32Ptr,
    rbf_c_len: ImmI32Ptr,
    rs_nk_i32: Int32,
    rs_joint: ImmI32Ptr,
    rs_seg_off: ImmI32Ptr,
    rs_vid: ImmI32Ptr,
    rs_nchunks_i32: Int32,
    rs_c_seg: ImmI32Ptr,
    rs_c_start: ImmI32Ptr,
    rs_c_len: ImmI32Ptr,
    Rl_out: F32Ptr,
    root_out: F32Ptr,
):
    """Per-frame RBF regression + 2-stage skeleton orientation -> local rotations + root translation."""
    var f = block_idx.x
    var tid = thread_idx.x
    var tgt = target.unsafe_offset(f * (MID_VERTS * 3))

    var s_jpos = stack_allocation[NUM_JOINTS * 3, Float32, address_space=.SHARED]()
    var s_Hbuf = stack_allocation[NUM_JOINTS * 9, Float32, address_space=.SHARED]()
    var s_Rinit = stack_allocation[NUM_JOINTS * 9, Float32, address_space=.SHARED]()
    var s_Rworld = stack_allocation[NUM_JOINTS * 9, Float32, address_space=.SHARED]()
    var s_red = stack_allocation[24, Float32, address_space=.SHARED]()
    var team = Block[256](s_red)

    phase_skel_transfer[1, Block[256], False](
        team,
        tgt,
        rbf_off,
        rbf_col,
        rbf_val,
        Int(rbf_nchunks_i32),
        rbf_c_seg,
        rbf_c_start,
        rbf_c_len,
        Int(rs_nk_i32),
        rs_joint,
        rs_seg_off,
        rs_vid,
        rest,  # unused when has_centered=False
        Int(rs_nchunks_i32),
        rs_c_seg,
        rs_c_start,
        rs_c_len,
        rest,
        bind,
        s_jpos,
        s_Hbuf,
        s_Rinit,
        s_Rworld,
    )

    if tid < NUM_JOINTS:
        var R = load_mat3[1](s_Rworld, tid)
        if tid != 0:
            R = load_mat3[1](s_Rworld, parent_id(tid)).tmul(R)
        store_mat3[1](Rl_out, f * NUM_JOINTS + tid, R)
    if tid < 3:
        root_out[unsafe_offset=f * 3 + tid] = s_jpos[unsafe_offset=tid]


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256))
def fr_refit_kernel(
    target: ImmF32Ptr,
    rest: ImmF32Ptr,
    rest4: ImmF32Ptr,
    binv: ImmF32Ptr,
    bind_lt: ImmF32Ptr,
    id_mu: ImmF32Ptr,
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
    nrows_i32: Int32,
    Rl_io: F32Ptr,
    root_io: F32Ptr,
):
    """5-level analytical refit + O(25) root translation update (~7 KB smem, high occupancy)."""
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

    phase_refit[1](
        team,
        tgt,
        rest,
        rest4,
        binv,
        bind_lt,
        lvl_joint_off,
        lvl_joints,
        lvl_jrow_off,
        lvl_chunk_off,
        rc_seg,
        rc_start,
        rc_len,
        row_vid,
        row_subw,
        row_subi,
        row_nonw,
        row_noni,
        row_sw,
        Int(nrows_i32),
        s_Rl,
        s_W,
        s_D,
        s_H,
        s_root,
    )

    var root_t = load_vec3[1](s_root, 0)
    phase_pose_xf[1](team, s_Rl, bind_lt, root_t, binv, s_W, s_D)

    var acc = Vec3f.zero()
    for v in range(tid, MID_VERTS, 256):
        acc = acc + load_vec3[1](tgt, v)
    var tot = team.sum_vec3[1](acc)
    if tid == 0:
        store_vec3[1](s_meanT, 0, tot)
    barrier()

    phase_root_update_moments[1](team, id_mu, s_D, s_meanT, s_root)

    if tid < NUM_JOINTS * 9:
        Rl_io[unsafe_offset=f * (NUM_JOINTS * 9) + tid] = s_Rl[unsafe_offset=tid]
    if tid < 3:
        root_io[unsafe_offset=f * 3 + tid] = s_root[unsafe_offset=tid]


@always_inline
def _fr_gn_body(
    target: ImmF32Ptr,
    rest: ImmF32Ptr,
    rest4: ImmF32Ptr,
    binv: ImmF32Ptr,
    bind_lt: ImmF32Ptr,
    id_moments: ImmF32Ptr,
    id_mu: ImmF32Ptr,
    dn: ImmI32Ptr,
    di: ImmI32Ptr,
    dw: ImmF32Ptr,
    l8n: ImmI32Ptr,
    l8i: ImmI32Ptr,
    l8w: ImmF32Ptr,
    kept: ImmU8Ptr,
    kept_vids: ImmI32Ptr,
    bw_off: ImmI32Ptr,
    bw_v: ImmI32Ptr,
    bw_w: ImmF32Ptr,
    bw_nchunks_i32: Int32,
    bw_c_seg: ImmI32Ptr,
    bw_c_start: ImmI32Ptr,
    bw_c_len: ImmI32Ptr,
    npairs_i32: Int32,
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
    blkc_n_i32: Int32,
    blkc_blk: ImmI32Ptr,
    blkc_start: ImmI32Ptr,
    blkc_len: ImmI32Ptr,
    pk_rc: ImmU16Ptr,
    sub_off: ImmI32Ptr,
    sub_list: ImmI32Ptr,
    Rl_io: F32Ptr,
    root_io: F32Ptr,
    fit_error_mm: F32Ptr,
):
    """`fr_gn_kernel`'s body, inlined: the Metal linker (air-lld) crashes on a call that passes this many pointers to a
    non-inlined function."""
    var f = block_idx.x
    var tid = thread_idx.x
    var npairs = Int(npairs_i32)
    var blkc_n = Int(blkc_n_i32)
    var tgt = target.unsafe_offset(f * (MID_VERTS * 3))

    # Total static shared memory: ~26.4 KiB -> 3 blocks/SM on RTX 5090!
    var s_D = stack_allocation[NUM_JOINTS * 12, Float32, alignment=16, address_space=.SHARED]()
    var s_big = stack_allocation[BIG_FLOATS, Float32, alignment=16, address_space=.SHARED]()
    var s_W = stack_allocation[NUM_JOINTS * 12, Float32, alignment=16, address_space=.SHARED]()
    var s_Rl = stack_allocation[NUM_JOINTS * 9, Float32, address_space=.SHARED]()
    var s_Nm = stack_allocation[NUM_JOINTS * 12, Float32, address_space=.SHARED]()
    var s_pairG = stack_allocation[NPAIR_MAX * 15, Float32, address_space=.SHARED]()
    var s_bone = stack_allocation[NUM_JOINTS * 6, Float32, address_space=.SHARED]()
    var s_rhs = stack_allocation[NUM_DOFS, Float32, address_space=.SHARED]()
    var s_delta = stack_allocation[NUM_DOFS, Float32, address_space=.SHARED]()
    var s_invd = stack_allocation[NUM_DOFS, Float32, address_space=.SHARED]()
    var s_Dinv = stack_allocation[NUM_JOINTS * 9, Float32, address_space=.SHARED]()
    var s_red = stack_allocation[48, Float32, address_space=.SHARED]()
    var s_hist = stack_allocation[256, UInt32, address_space=.SHARED]()
    var s_root = stack_allocation[3, Float32, address_space=.SHARED]()
    var s_meanT = stack_allocation[3, Float32, address_space=.SHARED]()
    var s_ints = stack_allocation[4, Int32, address_space=.SHARED]()
    var s_prefix = stack_allocation[1, UInt32, address_space=.SHARED]()

    if tid < NUM_JOINTS * 9:
        s_Rl[unsafe_offset=tid] = Rl_io[unsafe_offset=f * (NUM_JOINTS * 9) + tid]
    if tid < 3:
        s_root[unsafe_offset=tid] = root_io[unsafe_offset=f * 3 + tid]
    barrier()

    var team = Block[256](s_red)
    phase_target_moments[1](
        team, tgt, rest, bw_off, bw_v, bw_w, Int(bw_nchunks_i32), bw_c_seg, bw_c_start, bw_c_len, s_Nm, s_meanT
    )

    var damp_list: Array[Float32, 4] = [1.0e-6, 1.0e-4, 1.0e-2, 1.0]

    for _it in range(3):
        var root_t = load_vec3[1](s_root, 0)
        phase_pose_xf[1](team, s_Rl, bind_lt, root_t, binv, s_W, s_D)

        phase_gn_build[1](
            team,
            id_moments, npairs, pair_a, pair_b,
            binc_off, binc_pair, binc_role,
            blk_j, blk_k, blk_s, blk_off, blk_pair, blk_orient,
            blkc_n, blkc_blk, blkc_start, blkc_len,
            sub_off, sub_list,
            pair_a, 0, pair_a, 0,  # CPU sparse args unused on GPU
            s_W, s_D, s_Nm, s_pairG, s_bone, s_big, s_rhs, Float32(0.0),
        )

        var ok = phase_gn_solve_gpu_once(pk_rc, s_big, s_rhs, s_delta, s_Dinv, s_ints, tid)
        if not ok:
            # Rare damping cascade (rebuild undamped to extract diagonal scale, then retry)
            phase_gn_build[1](
                team,
                id_moments, npairs, pair_a, pair_b,
                binc_off, binc_pair, binc_role,
                blk_j, blk_k, blk_s, blk_off, blk_pair, blk_orient,
                blkc_n, blkc_blk, blkc_start, blkc_len,
                sub_off, sub_list,
                pair_a, 0, pair_a, 0,
                s_W, s_D, s_Nm, s_pairG, s_bone, s_big, s_rhs, Float32(0.0),
            )
            if tid < NUM_DOFS:
                s_invd[unsafe_offset=tid] = s_big[unsafe_offset=pidx(tid, tid)]
            barrier()
            if tid == 0:
                var ds: Float32 = 0.0
                for i in range(NUM_DOFS):
                    ds += abs(s_invd[unsafe_offset=i])
                s_red[unsafe_offset=0] = ds * Float32(1.0 / Float32(NUM_DOFS))
            barrier()
            var diag_scale = s_red[unsafe_offset=0]
            var diag_v: Float32 = s_invd[unsafe_offset=tid] if tid < NUM_DOFS else Float32(0.0)
            barrier()
            if diag_scale > 1.1920929e-7:
                for d_i in range(4):
                    if ok:
                        break
                    phase_gn_build[1](
                        team,
                        id_moments, npairs, pair_a, pair_b,
                        binc_off, binc_pair, binc_role,
                        blk_j, blk_k, blk_s, blk_off, blk_pair, blk_orient,
                        blkc_n, blkc_blk, blkc_start, blkc_len,
                        sub_off, sub_list,
                        pair_a, 0, pair_a, 0,
                        s_W, s_D, s_Nm, s_pairG, s_bone, s_big, s_rhs, diag_scale * damp_list[d_i],
                    )
                    ok = phase_gn_solve_gpu_once(pk_rc, s_big, s_rhs, s_delta, s_Dinv, s_ints, tid)
                if not ok:
                    if tid < NUM_DOFS:
                        var den = diag_v if abs(diag_v) > 1.1920929e-7 else diag_scale
                        s_delta[unsafe_offset=tid] = s_rhs[unsafe_offset=tid] / den
                    if tid == 0:
                        s_ints[unsafe_offset=0] = 0
                    barrier()
                    if tid < NUM_DOFS and not isfinite(s_delta[unsafe_offset=tid]):
                        s_ints[unsafe_offset=0] = 1
                    barrier()
                    if s_ints[unsafe_offset=0] != 0 and tid < NUM_DOFS:
                        s_delta[unsafe_offset=tid] = 0.0
            elif tid < NUM_DOFS:
                s_delta[unsafe_offset=tid] = 0.0
            barrier()

        phase_line_search[1](
            team,
            tgt, rest, rest4, binv, bind_lt,
            dn, di, dw, l8n, l8i, l8w,
            0, pair_a, pair_a, pair_a, pair_a,  # CPU skin-group args unused on GPU
            root_t, s_Rl, s_W, s_D, s_delta, s_big, s_red, s_ints,
        )

        phase_pose_xf[1](team, s_Rl, bind_lt, root_t, binv, s_W, s_D)
        phase_root_update_moments[1](team, id_mu, s_D, s_meanT, s_root)

    var root_final = load_vec3[1](s_root, 0)
    phase_pose_xf[1](team, s_Rl, bind_lt, root_final, binv, s_W, s_D)

    var med_mm = phase_median_error[1](
        team, tgt, rest, rest4, l8n, l8i, l8w, kept, kept_vids, s_D, s_big, s_hist, s_prefix, s_ints
    )
    if tid == 0:
        fit_error_mm[unsafe_offset=f] = med_mm[0]
    if tid < NUM_JOINTS * 9:
        Rl_io[unsafe_offset=f * (NUM_JOINTS * 9) + tid] = s_Rl[unsafe_offset=tid]
    if tid < 3:
        root_io[unsafe_offset=f * 3 + tid] = s_root[unsafe_offset=tid]



@always_inline
def _arena_f32[name: StaticString](arena: ImmF32Ptr, table: ArenaTable) -> ImmF32Ptr:
    """Arena slot `name`: on NVIDIA `table` holds the slots' device addresses, read like pointer arguments (the arena plus
    an offset made the 5090's fit 2.5 % slower); on an Apple GPU it holds float offsets into the bound arena (a pointer
    rebuilt from an integer does not read there: the fit hung)."""
    comptime k = slot[name]()
    comptime if is_apple_gpu():
        return arena.unsafe_offset(Int(table[k]))
    else:
        return ImmF32Ptr(unsafe_from_address=Int(table[k]))


@always_inline
def _arena_i32[name: StaticString](arena: ImmF32Ptr, table: ArenaTable) -> ImmI32Ptr:
    return _arena_f32[name](arena, table).unsafe_bitcast[Int32]()


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256))
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(2))
def fr_gn_kernel(
    target: ImmF32Ptr,
    Rl_io: F32Ptr,
    root_io: F32Ptr,
    fit_error_mm: F32Ptr,
    arena: ImmF32Ptr,
    table: ArenaTable,
    bw_nchunks_i32: Int32,
    npairs_i32: Int32,
    blkc_n_i32: Int32,
):
    """3 Gauss-Newton iterations (pair moments + 3x3 block LDL^T + fused 5-way line search + O(25) root) + radix median.

    Its 37 tables come from the arena (`_arena_f32`): an Apple GPU binds at most 31 buffers to a kernel. The table travels
    by value, in the kernel's parameter space. Two blocks per SM (`nvvm.minctasm`): without the hint ptxas gives the kernel
    217 registers on the 5090, one block per SM, and the fit runs a fifth slower."""
    var o = table
    _fr_gn_body(
        target, _arena_f32["rest"](arena, o), _arena_f32["rest4"](arena, o), _arena_f32["binv"](arena, o), _arena_f32["bind_lt"](arena, o),
        _arena_f32["moments"](arena, o), _arena_f32["mu"](arena, o),
        _arena_i32["dn"](arena, o), _arena_i32["di"](arena, o), _arena_f32["dw"](arena, o),
        _arena_i32["l8n"](arena, o), _arena_i32["l8i"](arena, o), _arena_f32["l8w"](arena, o),
        _arena_f32["kept"](arena, o).unsafe_bitcast[UInt8](), _arena_i32["kept_vids"](arena, o),
        _arena_i32["bw_off"](arena, o), _arena_i32["bw_v"](arena, o), _arena_f32["bw_w"](arena, o), bw_nchunks_i32,
        _arena_i32["bw_chunks.seg"](arena, o), _arena_i32["bw_chunks.start"](arena, o), _arena_i32["bw_chunks.length"](arena, o),
        npairs_i32, _arena_i32["pair_a"](arena, o), _arena_i32["pair_b"](arena, o),
        _arena_i32["binc_off"](arena, o), _arena_i32["binc_pair"](arena, o), _arena_i32["binc_role"](arena, o),
        _arena_i32["blk_j"](arena, o), _arena_i32["blk_k"](arena, o), _arena_f32["blk_s"](arena, o),
        _arena_i32["blk_off"](arena, o), _arena_i32["blk_pair"](arena, o), _arena_i32["blk_orient"](arena, o),
        blkc_n_i32, _arena_i32["blkc_blk"](arena, o), _arena_i32["blkc_start"](arena, o), _arena_i32["blkc_len"](arena, o),
        _arena_f32["pk_rc"](arena, o).unsafe_bitcast[UInt16](), _arena_i32["sub_off"](arena, o), _arena_i32["sub_list"](arena, o),
        Rl_io, root_io, fit_error_mm,
    )


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](128))
def fr_out_kernel(
    restx: ImmF32Ptr,
    bindx_inv: ImmF32Ptr,
    bindx_lt: ImmF32Ptr,
    x_lbs_idx: ImmI32Ptr,
    x_lbs_w: ImmF32Ptr,
    x_lbs_n: ImmI32Ptr,
    Rl_in: ImmF32Ptr,
    root_in: ImmF32Ptr,
    wrist: ImmF32Ptr,
    fit_error_mm: ImmF32Ptr,
    out_packed: F32Ptr,
    n_total_i32: Int32,
    f0_i32: Int32,
):
    """XLO FK + LBS + float32 Shepperd axis-angle -> field-major packed output (128 threads, 12 blocks/SM)."""
    var f = block_idx.x
    var g = Int(f0_i32) + f
    var nt = Int(n_total_i32)
    var tid = thread_idx.x

    var s_Rl = stack_allocation[NUM_JOINTS * 9, Float32, address_space=.SHARED]()
    var s_W = stack_allocation[NUM_JOINTS * 12, Float32, alignment=16, address_space=.SHARED]()
    var s_D = stack_allocation[NUM_JOINTS * 12, Float32, alignment=16, address_space=.SHARED]()
    var s_root = stack_allocation[3, Float32, address_space=.SHARED]()

    var o_rot = out_packed.unsafe_offset(OUT_ROTATIONS * nt + g * (NUM_JOINTS * 3))
    var o_root = out_packed.unsafe_offset(OUT_ROOT * nt + g * 3)
    var o_vert = out_packed.unsafe_offset(OUT_VERTICES * nt + g * (XLO_VERTS * 3))
    var o_joint = out_packed.unsafe_offset(OUT_JOINTS * nt + g * (NUM_JOINTS * 3))
    var o_jrot = out_packed.unsafe_offset(OUT_JOINT_ROTATIONS * nt + g * (NUM_JOINTS * 9))
    var o_err = out_packed.unsafe_offset(OUT_FIT_ERROR * nt + g)

    for i in range(tid, NUM_JOINTS * 9, 128):
        s_Rl[unsafe_offset=i] = Rl_in[unsafe_offset=f * (NUM_JOINTS * 9) + i]
    if tid < 3:
        var rt_c = root_in[unsafe_offset=f * 3 + tid] + wrist[unsafe_offset=f * 3 + tid]
        s_root[unsafe_offset=tid] = rt_c
        o_root[unsafe_offset=tid] = rt_c
    barrier()

    if tid < NUM_JOINTS:
        var rt = load_vec3[1](s_root, 0)
        var Wj = fk_rt_chain_f(s_Rl, bindx_lt, rt, tid)
        store_xf[1](s_W, tid, Wj)
        store_xf[1](s_D, tid, Wj.mul(load_xf[1](bindx_inv, tid)))
    barrier()

    for v in range(tid, XLO_VERTS, 128):
        var bx = restx[unsafe_offset=v * 3 + 0]
        var by = restx[unsafe_offset=v * 3 + 1]
        var bz = restx[unsafe_offset=v * 3 + 2]
        var rec = Vec3f.zero()
        var cnt = Int(x_lbs_n[unsafe_offset=v])
        for s in range(cnt):
            var wt = x_lbs_w[unsafe_offset=v * LBS_K + s]
            var bi = Int(x_lbs_idx[unsafe_offset=v * LBS_K + s])
            rec = rec + xf_apply4_f(s_D, bi, bx, by, bz) * wt
        store_vec3[1](o_vert, v, rec)

    if tid < NUM_JOINTS:
        var Wj = load_xf[1](s_W, tid)
        store_vec3[1](o_joint, tid, Wj.t)
        store_mat3[1](o_jrot, tid, Wj.R)
        var rv = mat3_to_rotvec(load_mat3[1](s_Rl, tid))
        store_vec3[1](o_rot, tid, rv)

    if tid == 0:
        o_err[unsafe_offset=0] = fit_error_mm[unsafe_offset=f]


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256))
def test_kabsch_svd3_kernel(H_in: ImmF32Ptr, R_out: F32Ptr, n_i32: Int32):
    var i = global_idx.x
    if i >= Int(n_i32):
        return
    store_mat3[1](R_out, i, kabsch_svd3(load_mat3[1](H_in, i)))


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256))
def test_mat3_to_rotvec_kernel(R_in: ImmF32Ptr, rv_out: F32Ptr, n_i32: Int32):
    var i = global_idx.x
    if i >= Int(n_i32):
        return
    store_vec3[1](rv_out, i, mat3_to_rotvec(load_mat3[1](R_in, i)))
