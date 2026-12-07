"""Portable SIMD[float32, W] CPU frame driver for somafit (`W = 16` AVX-512, `W = 8` NEON on macOS, `W = 1` test mode):
the frames of one identity scheduled over every core (the identity itself: `identity_cpu.mojo`).

Reuses the exact same `math3d.mojo` primitives and phase functions as the GPU kernels, binding `T = Serial` and
lane-major per-worker scratch cached in `SomafitCpuRuntime` (zero allocs/hand).
"""

from max.algorithm import sync_parallelize
from max.gpu.host import DeviceContext
from std.atomic import Atomic, Ordering
from std.math import ceildiv

from hand import (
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
    XLO_VERTS,
    fk_xf_25_serial,
    mano_openpose,
    parent_id,
)
from line_search import phase_line_search
from math3d import (
    F32Ptr,
    ImmF32Ptr,
    ImmI32Ptr,
    ImmU8Ptr,
    Mat3f,
    Vec3,
    kabsch_svd3,
    load_mat3,
    load_vec3,
    load_xf,
    lstore,
    mat3_to_rotvec,
    store_mat3,
    store_vec3,
    tet_point,
)
from median_error import phase_median_error
from normal_equations import phase_gn_build, phase_gn_solve_cpu_sparse
from phases import phase_pose_mano, phase_pose_xf, phase_refit, phase_root_update_moments, phase_skel_transfer, phase_target_moments
from slots import OUT_FIT_ERROR, OUT_JOINTS, OUT_JOINT_ROTATIONS, OUT_MANO_JOINTS, OUT_ROOT, OUT_ROTATIONS, OUT_VERTICES, HostTables, TableCounts
from team import Serial


@fieldwise_init
struct CpuFrameTables(TrivialRegisterPassable):
    """What `fit_chunk_cpu` and `pose_mano_cpu` read: the identity buffers and the static tables (the frames and the output
    come with each call)."""
    var m2m_c: ImmI32Ptr
    var m2m_b: ImmF32Ptr
    var rest: ImmF32Ptr
    var bind: ImmF32Ptr
    var binv: ImmF32Ptr
    var bind_lt: ImmF32Ptr
    var rbf_val: ImmF32Ptr
    var id_moments: ImmF32Ptr
    var id_mu: ImmF32Ptr
    var restx: ImmF32Ptr
    var bindx_inv: ImmF32Ptr
    var bindx_lt: ImmF32Ptr
    var rbf_off: ImmI32Ptr
    var rbf_col: ImmI32Ptr
    var rs_nk: Int
    var rs_joint: ImmI32Ptr
    var rs_seg_off: ImmI32Ptr
    var rs_vid: ImmI32Ptr
    var lvl_joint_off: ImmI32Ptr
    var lvl_joints: ImmI32Ptr
    var lvl_jrow_off: ImmI32Ptr
    var row_vid: ImmI32Ptr
    var row_subw: ImmF32Ptr
    var row_subi: ImmI32Ptr
    var row_nonw: ImmF32Ptr
    var row_noni: ImmI32Ptr
    var row_sw: ImmF32Ptr
    var nrows: Int
    var dn: ImmI32Ptr
    var di: ImmI32Ptr
    var dw: ImmF32Ptr
    var l8n: ImmI32Ptr
    var l8i: ImmI32Ptr
    var l8w: ImmF32Ptr
    var kept: ImmU8Ptr
    var kept_vids: ImmI32Ptr
    var bw_off: ImmI32Ptr
    var bw_v: ImmI32Ptr
    var bw_w: ImmF32Ptr
    var npairs: Int
    var pair_a: ImmI32Ptr
    var pair_b: ImmI32Ptr
    var binc_off: ImmI32Ptr
    var binc_pair: ImmI32Ptr
    var binc_role: ImmI32Ptr
    var blk_j: ImmI32Ptr
    var blk_k: ImmI32Ptr
    var blk_s: ImmF32Ptr
    var blk_off: ImmI32Ptr
    var blk_pair: ImmI32Ptr
    var blk_orient: ImmI32Ptr
    var sub_off: ImmI32Ptr
    var sub_list: ImmI32Ptr
    var chol_nblocks: Int
    var chol_diag_slot: ImmI32Ptr
    var chol_col_off: ImmI32Ptr
    var chol_col_rows: ImmI32Ptr
    var chol_col_slots: ImmI32Ptr
    var chol_row_off: ImmI32Ptr
    var chol_row_cols: ImmI32Ptr
    var chol_row_slots: ImmI32Ptr
    var chol_pair_off: ImmI32Ptr
    var chol_pair_a: ImmI32Ptr
    var chol_pair_b: ImmI32Ptr
    var blk_to_chol_slot: ImmI32Ptr
    var nz_blks: ImmI32Ptr
    var n_nz_blks: Int
    var l8_ngroups: Int
    var l8_grp_start: ImmI32Ptr
    var l8_grp_len: ImmI32Ptr
    var l8_grp_k: ImmI32Ptr
    var l8_grp_bones: ImmI32Ptr
    var x_lbs_idx: ImmI32Ptr
    var x_lbs_w: ImmF32Ptr
    var x_lbs_n: ImmI32Ptr
    var shaped: ImmF32Ptr
    var mano_J: ImmF32Ptr
    var posedirs_t: ImmF32Ptr
    var weights: ImmF32Ptr
    var tips: ImmI32Ptr

    @staticmethod
    def from_host(h: HostTables, c: TableCounts) -> Self:
        """Each field from the host buffer of its name (`slots.HOST_SLOTS`) and the counts of their names."""
        return Self(
            m2m_c=h.imm_i32["mano_tri"](),
            m2m_b=h.imm_f32["mano_bary"](),
            rest=h.imm_f32["rest"](),
            bind=h.imm_f32["bind"](),
            binv=h.imm_f32["binv"](),
            bind_lt=h.imm_f32["bind_lt"](),
            rbf_val=h.imm_f32["rbf_val"](),
            id_moments=h.imm_f32["moments"](),
            id_mu=h.imm_f32["mu"](),
            restx=h.imm_f32["restx"](),
            bindx_inv=h.imm_f32["bindx_inv"](),
            bindx_lt=h.imm_f32["bindx_lt"](),
            rbf_off=h.imm_i32["rbf_off"](),
            rbf_col=h.imm_i32["rbf_col"](),
            rs_nk=Int(c.rs_nk),
            rs_joint=h.imm_i32["rs_joint"](),
            rs_seg_off=h.imm_i32["rs_seg_off"](),
            rs_vid=h.imm_i32["rs_vid"](),
            lvl_joint_off=h.imm_i32["lvl_joint_off"](),
            lvl_joints=h.imm_i32["lvl_joints"](),
            lvl_jrow_off=h.imm_i32["lvl_jrow_off"](),
            row_vid=h.imm_i32["row_vid"](),
            row_subw=h.imm_f32["row_subw"](),
            row_subi=h.imm_i32["row_subi"](),
            row_nonw=h.imm_f32["row_nonw"](),
            row_noni=h.imm_i32["row_noni"](),
            row_sw=h.imm_f32["row_sw"](),
            nrows=Int(c.nrows),
            dn=h.imm_i32["dn"](),
            di=h.imm_i32["di"](),
            dw=h.imm_f32["dw"](),
            l8n=h.imm_i32["l8n"](),
            l8i=h.imm_i32["l8i"](),
            l8w=h.imm_f32["l8w"](),
            kept=h.imm_u8["kept"](),
            kept_vids=h.imm_i32["kept_vids"](),
            bw_off=h.imm_i32["bw_off"](),
            bw_v=h.imm_i32["bw_v"](),
            bw_w=h.imm_f32["bw_w"](),
            npairs=Int(c.npairs),
            pair_a=h.imm_i32["pair_a"](),
            pair_b=h.imm_i32["pair_b"](),
            binc_off=h.imm_i32["binc_off"](),
            binc_pair=h.imm_i32["binc_pair"](),
            binc_role=h.imm_i32["binc_role"](),
            blk_j=h.imm_i32["blk_j"](),
            blk_k=h.imm_i32["blk_k"](),
            blk_s=h.imm_f32["blk_s"](),
            blk_off=h.imm_i32["blk_off"](),
            blk_pair=h.imm_i32["blk_pair"](),
            blk_orient=h.imm_i32["blk_orient"](),
            sub_off=h.imm_i32["sub_off"](),
            sub_list=h.imm_i32["sub_list"](),
            chol_nblocks=Int(c.chol_nblocks),
            chol_diag_slot=h.imm_i32["chol_diag_slot"](),
            chol_col_off=h.imm_i32["chol_col_off"](),
            chol_col_rows=h.imm_i32["chol_col_rows"](),
            chol_col_slots=h.imm_i32["chol_col_slots"](),
            chol_row_off=h.imm_i32["chol_row_off"](),
            chol_row_cols=h.imm_i32["chol_row_cols"](),
            chol_row_slots=h.imm_i32["chol_row_slots"](),
            chol_pair_off=h.imm_i32["chol_pair_off"](),
            chol_pair_a=h.imm_i32["chol_pair_a"](),
            chol_pair_b=h.imm_i32["chol_pair_b"](),
            blk_to_chol_slot=h.imm_i32["blk_to_chol_slot"](),
            nz_blks=h.imm_i32["nz_blks"](),
            n_nz_blks=Int(c.n_nz_blks),
            l8_ngroups=Int(c.l8_ngroups),
            l8_grp_start=h.imm_i32["l8_grp_start"](),
            l8_grp_len=h.imm_i32["l8_grp_len"](),
            l8_grp_k=h.imm_i32["l8_grp_k"](),
            l8_grp_bones=h.imm_i32["l8_grp_bones"](),
            x_lbs_idx=h.imm_i32["x_lbs_idx"](),
            x_lbs_w=h.imm_f32["x_lbs_w"](),
            x_lbs_n=h.imm_i32["x_lbs_n"](),
            shaped=h.imm_f32["shaped"](),
            mano_J=h.imm_f32["mano_J"](),
            posedirs_t=h.imm_f32["mano_posedirs_t"](),
            weights=h.imm_f32["mano_weights"](),
            tips=h.imm_i32["tips"](),
        )


@inline(.always)
def cpu_worker_scratch_floats[W: Int](chol_nblocks: Int) -> Int:
    """Total Float32 scratch per CPU worker thread (unions mutually exclusive GN & line-search buffers)."""
    var base = (
        MANO_VERTS * 3
        + MID_VERTS * 3
        + NUM_JOINTS * 9  # s_Rl
        + NUM_JOINTS * 12  # s_W
        + NUM_JOINTS * 12  # s_D
        + NUM_JOINTS * 12  # s_Nm
        + NUM_JOINTS * 6  # s_bone
        + NUM_DOFS * 3  # s_rhs, s_y, s_delta
        + NUM_JOINTS * 3  # s_jpos
        + NUM_JOINTS * 9  # s_Rinit
        + NUM_JOINTS * 9  # s_Rworld
        + 16  # s_root, s_meanT, small temps
    )
    # Union: GN uses pairG + A_sparse + L_sparse; line-search/median uses Rlc+Dc+Wtmp (2400) or ev (2880)
    var gn_u = NPAIR_MAX * 15 + 2 * chol_nblocks * 9
    var ls_u = max(4 * NUM_JOINTS * 9 + 5 * NUM_JOINTS * 12, KEPT_VERTS + 64)
    var union_sz = max(gn_u, ls_u)
    return (base + union_sz) * W + 64


@inline(.always)
def _gather_rotations[W: Int](rots: ImmF32Ptr, n_frames: Int, f0: Int, s_rot: F32Ptr):
    """The MANO rotations of frames [f0, f0 + W) into lane-major scratch (the last frame repeated past the end)."""
    for e in range(MANO_ROT_FLOATS):
        var r = SIMD[DType.float32, W](0.0)
        comptime for l in range(W):
            var fl = min(f0 + l, n_frames - 1)
            r[l] = rots[unsafe_offset=fl * MANO_ROT_FLOATS + e]
        lstore[W](s_rot, e, r)


@inline(.always)
def _store_mano_joints[W: Int](
    s_J: F32Ptr, s_mano: F32Ptr, tips: ImmI32Ptr, w_vec: Vec3[W], f0: Int, valid: Int, out_joints: F32Ptr
):
    """MANO's 21 joints (OpenPose order, tips from `tips`) of the valid lanes, moved to the world wrist."""
    for o in range(MANO_OUT_JOINTS):
        var src = mano_openpose(o)
        var pj = load_vec3[W](s_J, src) if src < MANO_JOINTS else load_vec3[W](s_mano, Int(tips[unsafe_offset=src - MANO_JOINTS]))
        pj = pj + w_vec
        for l in range(valid):
            var jo = ((f0 + l) * MANO_OUT_JOINTS + o) * 3
            out_joints[unsafe_offset=jo + 0] = pj.x[l]
            out_joints[unsafe_offset=jo + 1] = pj.y[l]
            out_joints[unsafe_offset=jo + 2] = pj.z[l]


def pose_mano_cpu[W: Int](
    ctx: DeviceContext.CPU,
    n_threads: Int,
    tables: CpuFrameTables,
    n_frames: Int,
    rots: ImmF32Ptr,
    wrist: ImmF32Ptr,
    out_verts: F32Ptr,
    out_joints: F32Ptr,
):
    """MANO posed from its parameters on every core (W frames per SIMD lane group), world metres: 778 vertices and 21
    joints per frame, the same phase as the fit's (`HandFitter.pose_mano`)."""
    var groups = ceildiv(n_frames, W)
    var nw = min(groups, n_threads)

    def worker(t: Int) {imm}:
        var scratch = List[Float32](
            length=(MANO_ROT_FLOATS + MANO_POSE_FEATURES + MANO_JOINTS * 12 + MANO_JOINTS * 3 + MANO_VERTS * 3) * W, fill=0.0
        )
        var s_rot = F32Ptr(unsafe_from_address=Int(scratch.unsafe_ptr()))
        var s_pf = s_rot.unsafe_offset(MANO_ROT_FLOATS * W)
        var s_A = s_pf.unsafe_offset(MANO_POSE_FEATURES * W)
        var s_J = s_A.unsafe_offset(MANO_JOINTS * 12 * W)
        var s_mano = s_J.unsafe_offset(MANO_JOINTS * 3 * W)
        var team = Serial()
        for g in range(t, groups, nw):
            var f0 = g * W
            var valid = min(W, n_frames - f0)
            var wx = SIMD[DType.float32, W](0.0)
            var wy = SIMD[DType.float32, W](0.0)
            var wz = SIMD[DType.float32, W](0.0)
            comptime for l in range(W):
                var fl = min(f0 + l, n_frames - 1)
                wx[l] = wrist[unsafe_offset=fl * 3 + 0]
                wy[l] = wrist[unsafe_offset=fl * 3 + 1]
                wz[l] = wrist[unsafe_offset=fl * 3 + 2]
            var w_vec = Vec3[W](wx, wy, wz)
            _gather_rotations[W](rots, n_frames, f0, s_rot)
            phase_pose_mano[W, Serial](team, s_rot, tables.shaped, tables.mano_J, tables.posedirs_t, tables.weights, s_pf, s_A, s_J, s_mano)
            _store_mano_joints[W](s_J, s_mano, tables.tips, w_vec, f0, valid, out_joints)
            for v in range(MANO_VERTS):
                var pv = load_vec3[W](s_mano, v) + w_vec
                for l in range(valid):
                    var o = ((f0 + l) * MANO_VERTS + v) * 3
                    out_verts[unsafe_offset=o + 0] = pv.x[l]
                    out_verts[unsafe_offset=o + 1] = pv.y[l]
                    out_verts[unsafe_offset=o + 2] = pv.z[l]
        _ = len(scratch)  # the scratch lives until the last group is posed

    sync_parallelize(worker, nw, ctx)


def fit_chunk_cpu[W: Int](
    ctx: DeviceContext.CPU,
    n_threads: Int,
    worker_scratch_base: F32Ptr,
    t: CpuFrameTables,
    n_frames: Int,
    rots: ImmF32Ptr,
    wrist: ImmF32Ptr,
    out_packed: F32Ptr,
):
    """Parallel CPU frame fitter: W frames per SIMD lane group, sync_parallelize over workers. Fits the `n_frames` frames of
    `rots` and `wrist` into the packed output `out_packed` (`slots.OUT_*`)."""
    var out_rot = out_packed.unsafe_offset(OUT_ROTATIONS * n_frames)
    var out_root = out_packed.unsafe_offset(OUT_ROOT * n_frames)
    var out_verts = out_packed.unsafe_offset(OUT_VERTICES * n_frames)
    var out_joints = out_packed.unsafe_offset(OUT_JOINTS * n_frames)
    var out_jrots = out_packed.unsafe_offset(OUT_JOINT_ROTATIONS * n_frames)
    var out_err = out_packed.unsafe_offset(OUT_FIT_ERROR * n_frames)
    var out_mano_joints = out_packed.unsafe_offset(OUT_MANO_JOINTS * n_frames)
    var groups = ceildiv(n_frames, W)
    var nw = min(groups, n_threads)
    var per = cpu_worker_scratch_floats[W](t.chol_nblocks)
    # Workers take the next lane group off a shared counter: groups cost unequal time (line-search retries, damping), and
    # a static round-robin left workers idle at the end. Each group is computed alone, so the output does not change.
    var next_group = List[Int64](length=1, fill=0)
    var next_ptr = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(next_group.unsafe_ptr()))

    def worker(worker_id: Int) {imm}:
        var p = worker_scratch_base.unsafe_offset(worker_id * per)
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
        var s_y = p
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

        # Aliased union pointers (mutually exclusive: GN build+solve vs line-search/median)
        var s_pairG = s_union
        var s_A = s_pairG.unsafe_offset(NPAIR_MAX * 15 * W)
        # MANO posing scratch, done with before the skeleton transfer first writes the union
        var s_mrot = s_union
        var s_mpf = s_mrot.unsafe_offset(MANO_ROT_FLOATS * W)
        var s_mA = s_mpf.unsafe_offset(MANO_POSE_FEATURES * W)
        var s_mJ = s_mA.unsafe_offset(MANO_JOINTS * 12 * W)
        var s_L = s_A.unsafe_offset(t.chol_nblocks * 9 * W)
        var s_big = s_union

        var dummy_i32 = Array[Int32, 4](fill=0)
        var dummy_u32 = Array[UInt32, 4](fill=0)
        var s_ints = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(dummy_i32.unsafe_ptr()))
        var s_hist = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(dummy_u32.unsafe_ptr()))
        var s_prefix = s_hist

        var team = Serial()

        while True:
            var g = Int(Atomic[Int64].fetch_add[ordering=Ordering.RELAXED](next_ptr, Int64(1)))
            if g >= groups:
                break
            var f0 = g * W
            var valid = min(W, n_frames - f0)

            # 1. Gather the wrist & the MANO rotations into lane-major scratch; pose MANO, wrist-centred, into s_mano
            var wx = SIMD[DType.float32, W](0.0)
            var wy = SIMD[DType.float32, W](0.0)
            var wz = SIMD[DType.float32, W](0.0)
            comptime for l in range(W):
                var fl = min(f0 + l, n_frames - 1)
                wx[l] = wrist[unsafe_offset=fl * 3 + 0]
                wy[l] = wrist[unsafe_offset=fl * 3 + 1]
                wz[l] = wrist[unsafe_offset=fl * 3 + 2]
            var w_vec = Vec3[W](wx, wy, wz)
            _gather_rotations[W](rots, n_frames, f0, s_mrot)
            phase_pose_mano[W, Serial](team, s_mrot, t.shaped, t.mano_J, t.posedirs_t, t.weights, s_mpf, s_mA, s_mJ, s_mano)
            _store_mano_joints[W](s_mJ, s_mano, t.tips, w_vec, f0, valid, out_mano_joints)

            # 2. Vectorized tet transfer s_mano -> s_tgt
            for i in range(MID_VERTS):
                store_vec3[W](s_tgt, i, tet_point[W](s_mano, t.m2m_c, t.m2m_b, i))

            # 3. Shared Phase 1: skeleton transfer -> Rl & root_t
            phase_skel_transfer[W, Serial, False](
                team, s_tgt,
                t.rbf_off, t.rbf_col, t.rbf_val, 0, t.rbf_off, t.rbf_off, t.rbf_off,
                t.rs_nk, t.rs_joint, t.rs_seg_off, t.rs_vid, t.rest,
                0, t.rbf_off, t.rbf_off, t.rbf_off,
                t.rest, t.bind, s_jpos, s_union, s_Rinit, s_Rworld,
            )
            store_mat3[W](s_Rl, 0, load_mat3[W](s_Rworld, 0))
            for j in range(1, NUM_JOINTS):
                store_mat3[W](s_Rl, j, load_mat3[W](s_Rworld, parent_id(j)).tmul(load_mat3[W](s_Rworld, j)))
            store_vec3[W](s_root, 0, load_vec3[W](s_jpos, 0))

            # 4. Shared Phase 2: 5-level analytical refit + O(25) root update
            phase_refit[W](
                team, s_tgt, t.rest, t.rest, t.binv, t.bind_lt,
                t.lvl_joint_off, t.lvl_joints, t.lvl_jrow_off, t.lvl_joint_off,
                t.rbf_off, t.rbf_off, t.rbf_off,
                t.row_vid, t.row_subw, t.row_subi, t.row_nonw, t.row_noni, t.row_sw, t.nrows,
                s_Rl, s_W, s_D, s_union, s_root,
            )
            var root_t = load_vec3[W](s_root, 0)
            phase_pose_xf[W](team, s_Rl, t.bind_lt, root_t, t.binv, s_W, s_D)

            # Shared Phase 3: once-per-frame target moments Nm[25, 12] + meanT[3] (needed now for root update & GN!)
            phase_target_moments[W](
                team, s_tgt, t.rest, t.bw_off, t.bw_v, t.bw_w, 0, t.bw_off, t.bw_off, t.bw_off, s_Nm, s_meanT
            )
            phase_root_update_moments[W](team, t.id_mu, s_D, s_meanT, s_root)

            # 5. Shared Phases 4-6: 3 Gauss-Newton iterations
            for _it in range(3):
                root_t = load_vec3[W](s_root, 0)
                phase_pose_xf[W](team, s_Rl, t.bind_lt, root_t, t.binv, s_W, s_D)

                phase_gn_build[W](
                    team,
                    t.id_moments, t.npairs, t.pair_a, t.pair_b,
                    t.binc_off, t.binc_pair, t.binc_role,
                    t.blk_j, t.blk_k, t.blk_s, t.blk_off, t.blk_pair, t.blk_orient,
                    0, t.blk_j, t.blk_j, t.blk_j,
                    t.sub_off, t.sub_list,
                    t.nz_blks, t.n_nz_blks, t.blk_to_chol_slot, t.chol_nblocks,
                    s_W, s_D, s_Nm, s_pairG, s_bone, s_A, s_rhs, Float32(0.0),
                )

                phase_gn_solve_cpu_sparse[W](
                    t.chol_nblocks, t.chol_diag_slot,
                    t.chol_col_off, t.chol_col_rows, t.chol_col_slots,
                    t.chol_row_off, t.chol_row_cols, t.chol_row_slots,
                    t.chol_pair_off, t.chol_pair_a, t.chol_pair_b,
                    s_A, s_L, s_rhs, s_y, s_delta,
                )

                phase_line_search[W](
                    team, s_tgt, t.rest, t.rest, t.binv, t.bind_lt,
                    t.dn, t.di, t.dw, t.l8n, t.l8i, t.l8w,
                    t.l8_ngroups, t.l8_grp_start, t.l8_grp_len, t.l8_grp_k, t.l8_grp_bones,
                    root_t, s_Rl, s_W, s_D, s_delta, s_big, s_union, s_ints,
                )

                phase_pose_xf[W](team, s_Rl, t.bind_lt, root_t, t.binv, s_W, s_D)
                phase_root_update_moments[W](team, t.id_mu, s_D, s_meanT, s_root)

            # 6. Shared Phase 7: exact median error over 2,821 t.kept vertices
            var root_final = load_vec3[W](s_root, 0)
            phase_pose_xf[W](team, s_Rl, t.bind_lt, root_final, t.binv, s_W, s_D)
            var med_mm = phase_median_error[W](
                team, s_tgt, t.rest, t.rest, t.l8n, t.l8i, t.l8w, t.kept, t.kept_vids, s_D, s_big, s_hist, s_prefix, s_ints
            )

            # 7. XLO FK + LBS + float32 Shepperd rotvec + scatter to outputs
            var world_root = root_final + w_vec
            fk_xf_25_serial[W](s_Rl, t.bindx_lt, world_root, t.bindx_inv, s_W, s_D)

            for v in range(XLO_VERTS):
                var bx = t.restx[unsafe_offset=v * 3 + 0]
                var by = t.restx[unsafe_offset=v * 3 + 1]
                var bz = t.restx[unsafe_offset=v * 3 + 2]
                var rec = Vec3[W].zero()
                var cnt = Int(t.x_lbs_n[unsafe_offset=v])
                for s in range(cnt):
                    var wt = t.x_lbs_w[unsafe_offset=v * LBS_K + s]
                    var bi = Int(t.x_lbs_idx[unsafe_offset=v * LBS_K + s])
                    rec = rec + load_xf[W](s_D, bi).transform_scalar(bx, by, bz).scale(wt)
                for l in range(valid):
                    var o = ((f0 + l) * XLO_VERTS + v) * 3
                    out_verts[unsafe_offset=o + 0] = rec.x[l]
                    out_verts[unsafe_offset=o + 1] = rec.y[l]
                    out_verts[unsafe_offset=o + 2] = rec.z[l]

            for j in range(NUM_JOINTS):
                var Wj = load_xf[W](s_W, j)
                var Rlj = load_mat3[W](s_Rl, j)
                for l in range(valid):
                    var fl = f0 + l
                    var jo = (fl * NUM_JOINTS + j) * 3
                    out_joints[unsafe_offset=jo + 0] = Wj.t.x[l]
                    out_joints[unsafe_offset=jo + 1] = Wj.t.y[l]
                    out_joints[unsafe_offset=jo + 2] = Wj.t.z[l]
                    var jro = (fl * NUM_JOINTS + j) * 9
                    out_jrots[unsafe_offset=jro + 0] = Wj.R.m0[l]
                    out_jrots[unsafe_offset=jro + 1] = Wj.R.m1[l]
                    out_jrots[unsafe_offset=jro + 2] = Wj.R.m2[l]
                    out_jrots[unsafe_offset=jro + 3] = Wj.R.m3[l]
                    out_jrots[unsafe_offset=jro + 4] = Wj.R.m4[l]
                    out_jrots[unsafe_offset=jro + 5] = Wj.R.m5[l]
                    out_jrots[unsafe_offset=jro + 6] = Wj.R.m6[l]
                    out_jrots[unsafe_offset=jro + 7] = Wj.R.m7[l]
                    out_jrots[unsafe_offset=jro + 8] = Wj.R.m8[l]
                    var Rf = Mat3f(
                        Rlj.m0[l], Rlj.m1[l], Rlj.m2[l],
                        Rlj.m3[l], Rlj.m4[l], Rlj.m5[l],
                        Rlj.m6[l], Rlj.m7[l], Rlj.m8[l],
                    )
                    var rv = mat3_to_rotvec(Rf)
                    out_rot[unsafe_offset=jo + 0] = rv.x
                    out_rot[unsafe_offset=jo + 1] = rv.y
                    out_rot[unsafe_offset=jo + 2] = rv.z

            for l in range(valid):
                var fl = f0 + l
                out_root[unsafe_offset=fl * 3 + 0] = world_root.x[l]
                out_root[unsafe_offset=fl * 3 + 1] = world_root.y[l]
                out_root[unsafe_offset=fl * 3 + 2] = world_root.z[l]
                out_err[unsafe_offset=fl] = med_mm[l]

    sync_parallelize(worker, nw, ctx)
    _ = len(next_group)  # the counter lives until every worker is done


def test_kabsch_svd3_cpu(H_in: ImmF32Ptr, R_out: F32Ptr, n: Int):
    for i in range(n):
        store_mat3[1](R_out, i, kabsch_svd3(load_mat3[1](H_in, i)))


def test_mat3_to_rotvec_cpu(R_in: ImmF32Ptr, rv_out: F32Ptr, n: Int):
    for i in range(n):
        store_vec3[1](rv_out, i, mat3_to_rotvec(load_mat3[1](R_in, i)))
