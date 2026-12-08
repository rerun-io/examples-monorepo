"""Hand dimensions, kinematic tree, lane-generic 3D linear algebra, rotations and polar SVD."""

from max.gpu.memory import AddressSpace
from std.math import abs, atan2, copysign, cos, sin, sqrt

comptime NUM_JOINTS: Int = 25
comptime NUM_DOFS: Int = 75
comptime MID_VERTS: Int = 2859
comptime XLO_VERTS: Int = 134
comptime MANO_VERTS: Int = 778
comptime MANO_JOINTS: Int = 16
comptime MANO_POSE_FEATURES: Int = 135
comptime MANO_OUT_JOINTS: Int = 21
comptime MANO_ROT_FLOATS: Int = MANO_JOINTS * 9
comptime NUM_BETAS: Int = 10
comptime KEPT_VERTS: Int = 2821
comptime REFIT_K: Int = 5
comptime REFIT_LEVELS: Int = 5
comptime REFIT_LEVEL_JOINTS: Int = 8
comptime LBS_K: Int = 8
comptime NPAIR_MAX: Int = 112
comptime BIG_FLOATS: Int = 2928
comptime RBF_MAX_N: Int = 320

comptime HAND_PARENTS: Array[Int, NUM_JOINTS] = [
    0,
    0,
    1,
    2,
    3,
    0,
    5,
    6,
    7,
    8,
    0,
    10,
    11,
    12,
    13,
    0,
    15,
    16,
    17,
    18,
    0,
    20,
    21,
    22,
    23,
]

comptime F32Ptr = MutPointer[Float32, MutUntrackedOrigin]
comptime ImmF32Ptr = ImmPointer[Float32, ImmUntrackedOrigin]
comptime ImmI32Ptr = ImmPointer[Int32, ImmUntrackedOrigin]
comptime ScratchPtr[A: AddressSpace] = MutPointer[Float32, MutUntrackedOrigin, address_space=A]


@inline(.always)
def parent_id(j: Int) -> Int:
    return 0 if (j == 0 or j == 1 or j == 5 or j == 10 or j == 15 or j == 20) else j - 1


@inline(.always)
def mano_openpose(o: Int) -> Int:
    if o == 0:
        return 0
    var finger = (o - 1) // 4
    var level = (o - 1) % 4
    if level == 3:
        return MANO_JOINTS + finger
    return (13 if finger == 0 else (1 if finger == 1 else (4 if finger == 2 else (10 if finger == 3 else 7)))) + level


@inline(.always)
def lload[W: Int, A: AddressSpace](p: Pointer[Float32, _, address_space=A], i: Int) -> SIMD[DType.float32, W]:
    comptime if W == 1:
        return rebind[SIMD[DType.float32, W]](p[unsafe_offset=i])
    return p.unsafe_offset(i * W).unsafe_load[width=W]()


@inline(.always)
def lstore[W: Int, A: AddressSpace](p: MutPointer[Float32, _, address_space=A], i: Int, v: SIMD[DType.float32, W]):
    comptime if W == 1:
        p[unsafe_offset=i] = rebind[Float32](v)
    else:
        p.unsafe_offset(i * W).unsafe_store(v)


@fieldwise_init
struct Vec3[W: Int = 1](TrivialRegisterPassable):
    var x: SIMD[DType.float32, Self.W]
    var y: SIMD[DType.float32, Self.W]
    var z: SIMD[DType.float32, Self.W]

    @staticmethod
    @inline(.always)
    def zero() -> Self:
        return Self.splat(0.0, 0.0, 0.0)

    @staticmethod
    @inline(.always)
    def splat(x: Float32, y: Float32, z: Float32) -> Self:
        comptime F = SIMD[DType.float32, Self.W]
        return Self(F(x), F(y), F(z))

    @staticmethod
    @inline(.always)
    def splat_v(v: Vec3[1]) -> Self:
        return Self.splat(v.x, v.y, v.z)

    @staticmethod
    @inline(.always)
    def select(m: SIMD[DType.bool, Self.W], a: Self, b: Self) -> Self:
        return Self(m.select(a.x, b.x), m.select(a.y, b.y), m.select(a.z, b.z))

    @inline(.always)
    def __add__(self, o: Self) -> Self:
        return Self(self.x + o.x, self.y + o.y, self.z + o.z)

    @inline(.always)
    def __sub__(self, o: Self) -> Self:
        return Self(self.x - o.x, self.y - o.y, self.z - o.z)

    @inline(.always)
    def __neg__(self) -> Self:
        return Self(-self.x, -self.y, -self.z)

    @inline(.always)
    def __mul__(self, s: SIMD[DType.float32, Self.W]) -> Self:
        return Self(self.x * s, self.y * s, self.z * s)

    @inline(.always)
    def scale(self, s: Float32) -> Self:
        return self * SIMD[DType.float32, Self.W](s)

    @inline(.always)
    def dot(self, o: Self) -> SIMD[DType.float32, Self.W]:
        return self.x * o.x + self.y * o.y + self.z * o.z

    @inline(.always)
    def cross(self, o: Self) -> Self:
        return Self(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)

    @inline(.always)
    def norm(self) -> SIMD[DType.float32, Self.W]:
        return sqrt(self.dot(self))

    @inline(.always)
    def l1(self) -> SIMD[DType.float32, Self.W]:
        return abs(self.x) + abs(self.y) + abs(self.z)


@fieldwise_init
struct Mat3[W: Int = 1](TrivialRegisterPassable):
    """3x3 matrix stored as three row vectors."""

    var r0: Vec3[Self.W]
    var r1: Vec3[Self.W]
    var r2: Vec3[Self.W]

    @staticmethod
    @inline(.always)
    def zero() -> Self:
        return Self(Vec3[Self.W].zero(), Vec3[Self.W].zero(), Vec3[Self.W].zero())

    @staticmethod
    @inline(.always)
    def eye() -> Self:
        return Self(Vec3[Self.W].splat(1, 0, 0), Vec3[Self.W].splat(0, 1, 0), Vec3[Self.W].splat(0, 0, 1))

    @staticmethod
    @inline(.always)
    def splat(m: Mat3[1]) -> Self:
        return Self(Vec3[Self.W].splat_v(m.r0), Vec3[Self.W].splat_v(m.r1), Vec3[Self.W].splat_v(m.r2))

    @staticmethod
    @inline(.always)
    def from_cols(c0: Vec3[Self.W], c1: Vec3[Self.W], c2: Vec3[Self.W]) -> Self:
        return Self(Vec3[Self.W](c0.x, c1.x, c2.x), Vec3[Self.W](c0.y, c1.y, c2.y), Vec3[Self.W](c0.z, c1.z, c2.z))

    @staticmethod
    @inline(.always)
    def select(m: SIMD[DType.bool, Self.W], a: Self, b: Self) -> Self:
        return Self(Vec3[Self.W].select(m, a.r0, b.r0), Vec3[Self.W].select(m, a.r1, b.r1), Vec3[Self.W].select(m, a.r2, b.r2))

    @inline(.always)
    def T(self) -> Self:
        return Self.from_cols(self.r0, self.r1, self.r2)

    @inline(.always)
    def __add__(self, o: Self) -> Self:
        return Self(self.r0 + o.r0, self.r1 + o.r1, self.r2 + o.r2)

    @inline(.always)
    def __sub__(self, o: Self) -> Self:
        return Self(self.r0 - o.r0, self.r1 - o.r1, self.r2 - o.r2)

    @inline(.always)
    def __mul__(self, s: SIMD[DType.float32, Self.W]) -> Self:
        return Self(self.r0 * s, self.r1 * s, self.r2 * s)

    @inline(.always)
    def mul_vec(self, v: Vec3[Self.W]) -> Vec3[Self.W]:
        return Vec3[Self.W](self.r0.dot(v), self.r1.dot(v), self.r2.dot(v))

    @inline(.always)
    def tmul_vec(self, v: Vec3[Self.W]) -> Vec3[Self.W]:
        return self.T().mul_vec(v)

    @inline(.always)
    def mul_t(self, b: Self) -> Self:
        return Self(
            Vec3[Self.W](self.r0.dot(b.r0), self.r0.dot(b.r1), self.r0.dot(b.r2)),
            Vec3[Self.W](self.r1.dot(b.r0), self.r1.dot(b.r1), self.r1.dot(b.r2)),
            Vec3[Self.W](self.r2.dot(b.r0), self.r2.dot(b.r1), self.r2.dot(b.r2)),
        )

    @inline(.always)
    def mul(self, b: Self) -> Self:
        return self.mul_t(b.T())

    @inline(.always)
    def tmul(self, b: Self) -> Self:
        return self.T().mul(b)

    @inline(.always)
    def det(self) -> SIMD[DType.float32, Self.W]:
        return self.r0.dot(self.r1.cross(self.r2))

    @inline(.always)
    def add_outer(mut self, a: Vec3[Self.W], b: Vec3[Self.W]):
        self.r0 = self.r0 + b * a.x
        self.r1 = self.r1 + b * a.y
        self.r2 = self.r2 + b * a.z

    @inline(.always)
    def add_cross_normal_outer(mut self, a0: Vec3[Self.W], a1: Vec3[Self.W], b0: Vec3[Self.W], b1: Vec3[Self.W]):
        comptime F = SIMD[DType.float32, Self.W]
        var na = a0.cross(a1)
        var nb = b0.cross(b1)
        var lna = na.norm()
        var lnb = nb.norm()
        var ok = lna.gt(1.0e-9) & lnb.gt(1.0e-9)
        if ok.reduce_or():
            self.add_outer(na * ok.select(a0.norm() / (lna + F(1.0e-8)), F(0.0)), nb * ok.select(b0.norm() / (lnb + F(1.0e-8)), F(0.0)))


@fieldwise_init
struct SE3[W: Int = 1](TrivialRegisterPassable):
    var R: Mat3[Self.W]
    var t: Vec3[Self.W]

    @staticmethod
    @inline(.always)
    def splat(s: SE3[1]) -> Self:
        return Self(Mat3[Self.W].splat(s.R), Vec3[Self.W].splat_v(s.t))

    @inline(.always)
    def transform(self, p: Vec3[Self.W]) -> Vec3[Self.W]:
        return self.R.mul_vec(p) + self.t

    @inline(.always)
    def transform_scalar(self, x: Float32, y: Float32, z: Float32) -> Vec3[Self.W]:
        return self.transform(Vec3[Self.W].splat(x, y, z))

    @inline(.always)
    def mul(self, b: Self) -> Self:
        return Self(self.R.mul(b.R), self.R.mul_vec(b.t) + self.t)

    @inline(.always)
    def inv(self) -> Self:
        var Rt = self.R.T()
        return Self(Rt, -Rt.mul_vec(self.t))


comptime Vec3f = Vec3[1]
comptime Mat3f = Mat3[1]
comptime SE3f = SE3[1]


@inline(.always)
def load_vec3[W: Int = 1, A: AddressSpace = AddressSpace.GENERIC](p: Pointer[Float32, _, address_space=A], idx: Int) -> Vec3[W]:
    var o = idx * 3
    return Vec3[W](lload[W](p, o), lload[W](p, o + 1), lload[W](p, o + 2))


@inline(.always)
def store_vec3[W: Int = 1, A: AddressSpace = AddressSpace.GENERIC](p: MutPointer[Float32, _, address_space=A], idx: Int, v: Vec3[W]):
    var o = idx * 3
    lstore[W](p, o, v.x)
    lstore[W](p, o + 1, v.y)
    lstore[W](p, o + 2, v.z)


@inline(.always)
def load_mat3[W: Int = 1, A: AddressSpace = AddressSpace.GENERIC](p: Pointer[Float32, _, address_space=A], idx: Int) -> Mat3[W]:
    var o = idx * 3
    return Mat3[W](load_vec3[W](p, o), load_vec3[W](p, o + 1), load_vec3[W](p, o + 2))


@inline(.always)
def store_mat3[W: Int = 1, A: AddressSpace = AddressSpace.GENERIC](p: MutPointer[Float32, _, address_space=A], idx: Int, m: Mat3[W]):
    var o = idx * 3
    store_vec3[W](p, o, m.r0)
    store_vec3[W](p, o + 1, m.r1)
    store_vec3[W](p, o + 2, m.r2)


@inline(.always)
def load_xf[W: Int = 1, A: AddressSpace = AddressSpace.GENERIC](p: Pointer[Float32, _, address_space=A], idx: Int) -> SE3[W]:
    var b = idx * 12
    comptime if W == 1:
        var r0 = p.unsafe_offset(b).unsafe_load[width=4]()
        var r1 = p.unsafe_offset(b + 4).unsafe_load[width=4]()
        var r2 = p.unsafe_offset(b + 8).unsafe_load[width=4]()
        return SE3[W](
            Mat3[W](Vec3[W].splat(r0[0], r0[1], r0[2]), Vec3[W].splat(r1[0], r1[1], r1[2]), Vec3[W].splat(r2[0], r2[1], r2[2])),
            Vec3[W].splat(r0[3], r1[3], r2[3]),
        )
    return SE3[W](
        Mat3[W](
            Vec3[W](lload[W](p, b + 0), lload[W](p, b + 1), lload[W](p, b + 2)),
            Vec3[W](lload[W](p, b + 4), lload[W](p, b + 5), lload[W](p, b + 6)),
            Vec3[W](lload[W](p, b + 8), lload[W](p, b + 9), lload[W](p, b + 10)),
        ),
        Vec3[W](lload[W](p, b + 3), lload[W](p, b + 7), lload[W](p, b + 11)),
    )


@inline(.always)
def store_xf[W: Int = 1, A: AddressSpace = AddressSpace.GENERIC](p: MutPointer[Float32, _, address_space=A], idx: Int, xf: SE3[W]):
    var b = idx * 12
    comptime if W == 1:
        p.unsafe_offset(b).unsafe_store(
            SIMD[DType.float32, 4](rebind[Float32](xf.R.r0.x), rebind[Float32](xf.R.r0.y), rebind[Float32](xf.R.r0.z), rebind[Float32](xf.t.x))
        )
        p.unsafe_offset(b + 4).unsafe_store(
            SIMD[DType.float32, 4](rebind[Float32](xf.R.r1.x), rebind[Float32](xf.R.r1.y), rebind[Float32](xf.R.r1.z), rebind[Float32](xf.t.y))
        )
        p.unsafe_offset(b + 8).unsafe_store(
            SIMD[DType.float32, 4](rebind[Float32](xf.R.r2.x), rebind[Float32](xf.R.r2.y), rebind[Float32](xf.R.r2.z), rebind[Float32](xf.t.z))
        )
    else:
        lstore[W](p, b + 0, xf.R.r0.x)
        lstore[W](p, b + 1, xf.R.r0.y)
        lstore[W](p, b + 2, xf.R.r0.z)
        lstore[W](p, b + 3, xf.t.x)
        lstore[W](p, b + 4, xf.R.r1.x)
        lstore[W](p, b + 5, xf.R.r1.y)
        lstore[W](p, b + 6, xf.R.r1.z)
        lstore[W](p, b + 7, xf.t.y)
        lstore[W](p, b + 8, xf.R.r2.x)
        lstore[W](p, b + 9, xf.R.r2.y)
        lstore[W](p, b + 10, xf.R.r2.z)
        lstore[W](p, b + 11, xf.t.z)


@inline(.always)
def tet_point[W: Int, A: AddressSpace](src: Pointer[Float32, _, address_space=A], tri: ImmI32Ptr, bary: ImmF32Ptr, i: Int) -> Vec3[W]:
    var p0 = load_vec3[W](src, Int(tri[unsafe_offset=i * 3]))
    var p1 = load_vec3[W](src, Int(tri[unsafe_offset=i * 3 + 1]))
    var p2 = load_vec3[W](src, Int(tri[unsafe_offset=i * 3 + 2]))
    var p3 = p0 + (p1 - p0).cross(p2 - p0)
    return (
        p0.scale(bary[unsafe_offset=i * 4])
        + p1.scale(bary[unsafe_offset=i * 4 + 1])
        + p2.scale(bary[unsafe_offset=i * 4 + 2])
        + p3.scale(bary[unsafe_offset=i * 4 + 3])
    )


@inline(.always)
def local_xf[A: AddressSpace](world: Pointer[Float32, _, address_space=A], j: Int) -> SE3f:
    var Wj = load_xf[1](world, j)
    return Wj if j == 0 else load_xf[1](world, parent_id(j)).inv().mul(Wj)


@inline(.always)
def fk_rt_chain_f[A: AddressSpace](s_Rl: Pointer[Float32, _, address_space=A], bind_lt: ImmF32Ptr, root_t: Vec3f, j: Int) -> SE3f:
    var chain = Array[Int, 6](fill=0)
    var n = 0
    var a = j
    while True:
        chain[n] = a
        n += 1
        var p = parent_id(a)
        if p == a:
            break
        a = p
    var W = SE3f(load_mat3[1](s_Rl, chain[n - 1]), root_t)
    for step in range(n - 2, -1, -1):
        var c = chain[step]
        W = W.mul(SE3f(load_mat3[1](s_Rl, c), load_vec3[1](bind_lt, c)))
    return W


@inline(.always)
def rodrigues_vec_to_mat[W: Int = 1](w: Vec3[W]) -> Mat3[W]:
    comptime F = SIMD[DType.float32, W]
    var th = w.norm()
    var big = th.gt(1.0e-4)
    var st = big.select(th, F(1.0))
    var c1 = big.select(sin(st) / st, F(1.0))
    var c2 = big.select((F(1.0) - cos(st)) / (st * st), F(0.5))
    return Mat3[W](
        Vec3[W](F(1.0) - c2 * (w.y * w.y + w.z * w.z), -c1 * w.z + c2 * w.x * w.y, c1 * w.y + c2 * w.x * w.z),
        Vec3[W](c1 * w.z + c2 * w.x * w.y, F(1.0) - c2 * (w.x * w.x + w.z * w.z), -c1 * w.x + c2 * w.y * w.z),
        Vec3[W](-c1 * w.y + c2 * w.x * w.z, c1 * w.x + c2 * w.y * w.z, F(1.0) - c2 * (w.x * w.x + w.y * w.y)),
    )


@inline(.always)
def rodrigues_align_vectors[W: Int = 1](tgt: Vec3[W], src: Vec3[W]) -> Mat3[W]:
    comptime F = SIMD[DType.float32, W]
    var eps = F(1.0e-8)
    var au = src * (F(1.0) / max(src.norm(), eps))
    var bu = tgt * (F(1.0) / max(tgt.norm(), eps))
    var d = min(max(au.dot(bu), F(-1.0)), F(1.0))
    var anti = d.lt(-1.0 + 1.0e-6)
    var k = au.cross(bu)
    var f = F(1.0) / anti.select(F(1.0), F(1.0) + d)
    var R = Mat3[W](
        Vec3[W](F(1.0) - f * (k.y * k.y + k.z * k.z), -k.z + f * k.x * k.y, k.y + f * k.x * k.z),
        Vec3[W](k.z + f * k.x * k.y, F(1.0) - f * (k.x * k.x + k.z * k.z), -k.x + f * k.y * k.z),
        Vec3[W](-k.y + f * k.x * k.z, k.x + f * k.y * k.z, F(1.0) - f * (k.x * k.x + k.y * k.y)),
    )
    if anti.reduce_or():
        var bx = abs(au.x).gt(0.6)
        var perp = au.cross(Vec3[W](bx.select(F(0.0), F(1.0)), bx.select(F(1.0), F(0.0)), F(0.0)))
        var u = perp * (F(1.0) / max(perp.norm(), eps))
        var R180 = Mat3[W](
            Vec3[W](F(2.0) * u.x * u.x - F(1.0), F(2.0) * u.x * u.y, F(2.0) * u.x * u.z),
            Vec3[W](F(2.0) * u.y * u.x, F(2.0) * u.y * u.y - F(1.0), F(2.0) * u.y * u.z),
            Vec3[W](F(2.0) * u.z * u.x, F(2.0) * u.z * u.y, F(2.0) * u.z * u.z - F(1.0)),
        )
        R = Mat3[W].select(anti, R180, R)
    return R


@inline(.always)
def _jacobi_pair[W: Int](mut ap: Vec3[W], mut aq: Vec3[W], mut vp: Vec3[W], mut vq: Vec3[W]):
    comptime F = SIMD[DType.float32, W]
    var alpha = ap.dot(ap)
    var beta = aq.dot(aq)
    var gamma = ap.dot(aq)
    var do_rot = abs(gamma).ge(1.0e-30) & abs(gamma).gt(F(1.1920929e-07) * sqrt(alpha * beta))
    if not do_rot.reduce_or():
        return
    var zeta = (beta - alpha) / (F(2.0) * do_rot.select(gamma, F(1.0)))
    var t = copysign(F(1.0) / (abs(zeta) + sqrt(F(1.0) + zeta * zeta)), zeta)
    var c = do_rot.select(F(1.0) / sqrt(F(1.0) + t * t), F(1.0))
    var s = do_rot.select(t * c, F(0.0))
    var nap = ap * c - aq * s
    var naq = ap * s + aq * c
    var nvp = vp * c - vq * s
    var nvq = vp * s + vq * c
    ap = nap
    aq = naq
    vp = nvp
    vq = nvq


@inline(.always)
def _sort_cols[
    W: Int
](mut d0: SIMD[DType.float32, W], mut d1: SIMD[DType.float32, W], mut a0: Vec3[W], mut a1: Vec3[W], mut v0: Vec3[W], mut v1: Vec3[W]):
    var sw = d0.lt(d1)
    if sw.reduce_or():
        var nd0 = sw.select(d1, d0)
        d1 = sw.select(d0, d1)
        d0 = nd0
        var na0 = Vec3[W].select(sw, a1, a0)
        a1 = Vec3[W].select(sw, a0, a1)
        a0 = na0
        var nv0 = Vec3[W].select(sw, v1, v0)
        v1 = Vec3[W].select(sw, v0, v1)
        v0 = nv0


@inline(.never)
def kabsch_svd3[W: Int = 1](H: Mat3[W]) -> Mat3[W]:
    """Polar rotation maximizing tr(R^T H) with det(R) = +1 via 10-sweep one-sided Hestenes Jacobi SVD."""
    comptime F = SIMD[DType.float32, W]
    var Ht = H.T()
    var a0 = Ht.r0
    var a1 = Ht.r1
    var a2 = Ht.r2
    var v0 = Vec3[W].splat(1, 0, 0)
    var v1 = Vec3[W].splat(0, 1, 0)
    var v2 = Vec3[W].splat(0, 0, 1)
    for _ in range(10):
        _jacobi_pair[W](a0, a1, v0, v1)
        _jacobi_pair[W](a0, a2, v0, v2)
        _jacobi_pair[W](a1, a2, v1, v2)
    var d0 = a0.dot(a0)
    var d1 = a1.dot(a1)
    var d2 = a2.dot(a2)
    _sort_cols[W](d0, d1, a0, a1, v0, v1)
    _sort_cols[W](d1, d2, a1, a2, v1, v2)
    _sort_cols[W](d0, d1, a0, a1, v0, v1)
    v2 = Vec3[W].select(Mat3[W].from_cols(v0, v1, v2).det().lt(0.0), -v2, v2)
    var V = Mat3[W].from_cols(v0, v1, v2)
    var n0 = a0.norm()
    var ok0 = n0.gt(1.0e-14)
    var u0 = a0 * (F(1.0) / ok0.select(n0, F(1.0)))
    var b1 = a1 - u0 * u0.dot(a1)
    var n1 = b1.norm()
    var ok1 = n1.gt(1.0e-14) & n1.gt(F(8.0 * 1.1920929e-07) * n0)
    var bx = abs(u0.x).lt(0.9)
    var fb = Vec3[W](bx.select(F(0.0), -u0.z), bx.select(-u0.z, F(0.0)), bx.select(u0.y, u0.x))
    fb = fb * (F(1.0) / max(fb.norm(), F(1.0e-30)))
    var u1 = Vec3[W].select(ok1, b1 * (F(1.0) / ok1.select(n1, F(1.0))), fb)
    return Mat3[W].select(ok0, Mat3[W].from_cols(u0, u1, u0.cross(u1)).mul_t(V), Mat3[W].eye())


@inline(.always)
def polar_auto_from_cov[W: Int = 1](H_in: Mat3[W], R_ref: Mat3[W], has_ref: Bool, prior_strength: Float32, rank_threshold: Float32) -> Mat3[W]:
    """Regularised polar projection: fast Newton-Schulz with Jacobi SVD fallback for negative-det or ill-conditioned H."""
    comptime F = SIMD[DType.float32, W]
    var s = max(max(H_in.r0.l1(), max(H_in.r1.l1(), H_in.r2.l1())), F(1.0e-8))
    var rw = min(max((F(rank_threshold) - abs(H_in.det()) / (s * s * s)) / F(rank_threshold), F(0.0)), F(1.0))
    var p = F(prior_strength) * rw * s
    var H = H_in + (R_ref * p if has_ref else Mat3[W].eye() * p)
    var neg = H.det().le(0.0)
    comptime if W == 1:
        if neg[0]:
            return kabsch_svd3[W](H)
    var hs = max(max(H.r0.l1(), max(H.r1.l1(), H.r2.l1())), F(1.0e-8))
    var R = H * (F(1.0) / hs)
    for _ in range(12):
        R = R.mul(Mat3[W].eye() * F(3.0) - R.tmul(R)) * F(0.5)
    var err = R.tmul(R) - Mat3[W].eye()
    var bad = neg | R.det().lt(0.5) | max(err.r0.l1(), max(err.r1.l1(), err.r2.l1())).gt(1.0e-3)
    if bad.reduce_or():
        R = Mat3[W].select(bad, kabsch_svd3[W](H), R)
    return R


@inline(.always)
def mat3_to_rotvec(R: Mat3f) -> Vec3f:
    """Shepperd quaternion -> axis-angle matching SciPy Rotation.from_matrix().as_rotvec()."""
    var m00 = R.r0.x
    var m01 = R.r0.y
    var m02 = R.r0.z
    var m10 = R.r1.x
    var m11 = R.r1.y
    var m12 = R.r1.z
    var m20 = R.r2.x
    var m21 = R.r2.y
    var m22 = R.r2.z
    var tr = m00 + m11 + m22
    var qx: Float32
    var qy: Float32
    var qz: Float32
    var qw: Float32
    if tr > m00 and tr > m11 and tr > m22:
        var s = sqrt(max(1.0 + tr, Float32(0.0))) * 2.0
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        var s = sqrt(max(1.0 + m00 - m11 - m22, Float32(0.0))) * 2.0
        qx = 0.25 * s
        qw = (m21 - m12) / s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        var s = sqrt(max(1.0 + m11 - m00 - m22, Float32(0.0))) * 2.0
        qy = 0.25 * s
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qz = (m12 + m21) / s
    else:
        var s = sqrt(max(1.0 + m22 - m00 - m11, Float32(0.0))) * 2.0
        qz = 0.25 * s
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
    var qn = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    var inv = (Float32(-1.0) if qw < 0.0 else Float32(1.0)) / (qn if qn > 0.0 else Float32(1.0))
    qx *= inv
    qy *= inv
    qz *= inv
    qw *= inv
    var vn = sqrt(qx * qx + qy * qy + qz * qz)
    var a = 2.0 * atan2(vn, qw)
    var sc = (2.0 + a * a / 12.0 + (7.0 * a * a * a * a) / 2880.0) if a <= 1.0e-3 else a / vn
    return Vec3f(qx * sc, qy * sc, qz * sc)
