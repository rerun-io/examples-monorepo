"""The hand the kernels are compiled for and the kernels' capacities: SOMA-X's 25 joints and their tree, MANO's sizes, the
mesh levels and the per-table capacities (`_somafit_mojo.compiled_dims` exports them, `somafit._static_tables.check_tables`
validates the tables against them), then the forward kinematics that walks the tree."""

from max.gpu.memory import AddressSpace

from math3d import ImmF32Ptr, Mat3, SE3, SE3f, ScratchPtr, Vec3, Vec3f, load_mat3, load_vec3, load_xf, store_xf

comptime NUM_JOINTS: Int = 25
comptime NUM_DOFS: Int = 75
comptime MID_VERTS: Int = 2859
comptime XLO_VERTS: Int = 134
comptime MANO_VERTS: Int = 778
comptime MANO_JOINTS: Int = 16  # wrist, then index, middle, pinky, ring, thumb: three joints each from the knuckle out
comptime MANO_POSE_FEATURES: Int = 135  # pose blend shape inputs: R - I of the 15 finger joints, row-major
comptime MANO_OUT_JOINTS: Int = 21  # MANO's 16 joints and 5 tip vertices, OpenPose order
comptime MANO_ROT_FLOATS: Int = MANO_JOINTS * 9  # one frame's input rotations
comptime NUM_BETAS: Int = 10  # MANO shape coefficients per identity
comptime KEPT_VERTS: Int = 2821  # fit-level vertices outside the wrist cut: the median error's sample
comptime REFIT_K: Int = 5  # subtree and non-subtree skin weights per refit row
comptime REFIT_LEVELS: Int = 5  # levels of the analytical refit, wrist first
comptime REFIT_LEVEL_JOINTS: Int = 8  # most joints one refit level holds (the GPU's per-level scratch)
comptime LBS_K: Int = 8  # bones per vertex of the top-8 skinning
comptime JTJ_UPPER_SIZE: Int = (NUM_DOFS * (NUM_DOFS + 1)) // 2  # 2850
comptime JOINT_PAIRS_UPPER: Int = (NUM_JOINTS * (NUM_JOINTS + 1)) // 2  # 325
comptime NPAIR_MAX: Int = 112
comptime NBLK: Int = JOINT_PAIRS_UPPER  # 325
comptime APACK: Int = 9 * NBLK  # 2925
comptime BIG_FLOATS: Int = 2928  # >= max(APACK, MID_VERTS, 4*25*9 + 4*25*12)
comptime RBF_MAX_N: Int = 320
comptime RBF_PSTRIDE: Int = RBF_MAX_N - 28  # 292 (16-byte aligned, 4-way bank spread)
comptime RBF_SMEM_BYTES: Int = 4 * (19 * RBF_MAX_N + 2 * 32 * 33 + 8 + 32 * RBF_PSTRIDE) + 16


# ---------------------------------------------------------------- the joint tree and forward kinematics


comptime HAND_PARENTS: Array[Int, NUM_JOINTS] = [
    0,
    0, 1, 2, 3,
    0, 5, 6, 7, 8,
    0, 10, 11, 12, 13,
    0, 15, 16, 17, 18,
    0, 20, 21, 22, 23,
]


@inline(.always)
def mano_openpose(o: Int) -> Int:
    """MANO's joint (< 16) or tip (16 + finger, thumb first) at OpenPose joint `o`: wrist, then thumb, index, middle, ring
    and pinky, three joints from the knuckle out and the tip (somafit.mano.OPENPOSE_ORDER)."""
    if o == 0:
        return 0
    var finger = (o - 1) // 4
    var level = (o - 1) % 4
    if level == 3:
        return MANO_JOINTS + finger
    var base = 13 if finger == 0 else (1 if finger == 1 else (4 if finger == 2 else (10 if finger == 3 else 7)))
    return base + level


@inline(.always)
def parent_id(j: Int) -> Int:
    if j == 0 or j == 1 or j == 5 or j == 10 or j == 15 or j == 20:
        return 0
    return j - 1


@inline(.always)
def ancestor_chain(j: Int, mut chain: Array[Int, 6]) -> Int:
    """Joint j and its ancestors into `chain`, j first and the wrist last; returns their count."""
    var n: Int = 0
    var a = j
    while True:
        chain[n] = a
        n += 1
        var p = parent_id(a)
        if p == a:
            return n
        a = p


@inline(.always)
def local_xf[A: AddressSpace](world: Pointer[Float32, _, address_space=A], j: Int) -> SE3f:
    """Joint j's frame relative to its parent's, from the world frames `world` (3x4 rows); the wrist keeps its own."""
    var Wj = load_xf[1](world, j)
    return Wj if j == 0 else load_xf[1](world, parent_id(j)).inv().mul(Wj)


@inline(.always)
def fk_rt_chain_f[A: AddressSpace](
    s_Rl: Pointer[Float32, _, address_space=A],
    bind_lt: ImmF32Ptr,
    root_t: Vec3f,
    j: Int,
) -> SE3f:
    """Compute world transform of joint j in 1 thread by walking root->j ancestor chain."""
    var chain = Array[Int, 6](fill=0)
    var n = ancestor_chain(j, chain)
    var W = SE3f(load_mat3[1](s_Rl, chain[n - 1]), root_t)
    for step in range(n - 2, -1, -1):
        var c = chain[step]
        W = W.mul(SE3f(load_mat3[1](s_Rl, c), load_vec3[1](bind_lt, c)))
    return W


@inline(.always)
def fk_xf_25_serial[W: Int](
    s_Rl: ScratchPtr[AddressSpace.GENERIC],
    bind_lt: ImmF32Ptr,
    root_t: Vec3[W],
    binv: ImmF32Ptr,
    s_W: ScratchPtr[AddressSpace.GENERIC],
    s_D: ScratchPtr[AddressSpace.GENERIC],
):
    """Serial W-lane FK + D = W @ binv in 3x4 row-major layout (CPU path)."""
    var W0 = SE3[W](load_mat3[W](s_Rl, 0), root_t)
    store_xf[W](s_W, 0, W0)
    var b0 = load_xf[1](binv, 0)
    store_xf[W](s_D, 0, W0.mul(SE3[W](Mat3[W].splat(b0.R), Vec3[W].splat_v(b0.t))))
    for j in range(1, NUM_JOINTS):
        var p = parent_id(j)
        var Wp = load_xf[W](s_W, p)
        var lt = Vec3[W].splat_v(load_vec3[1](bind_lt, j))
        var Wj = Wp.mul(SE3[W](load_mat3[W](s_Rl, j), lt))
        store_xf[W](s_W, j, Wj)
        var bj = load_xf[1](binv, j)
        store_xf[W](s_D, j, Wj.mul(SE3[W](Mat3[W].splat(bj.R), Vec3[W].splat_v(bj.t))))
