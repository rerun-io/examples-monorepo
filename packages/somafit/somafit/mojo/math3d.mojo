"""Lane-generic 3D linear algebra, Lie-algebra rotations and SVD/polar decomposition for somafit (the hand's dimensions
and kinematic tree: `hand.mojo`; the GPU reductions: `team.mojo`).

All per-frame types (`Vec3[W]`, `Mat3[W]`, `SE3[W]`) are parameterized over SIMD lane width `W`:
- `W = 1` on the GPU (one frame per thread block; identical layout and codegen to scalar `Float32`)
- `W = 16` (8 on macOS, 1 in tests) on the CPU (one frame per SIMD lane; lane-major scratch)
"""

from max.gpu.memory import AddressSpace
from std.math import abs, atan2, cos, isfinite, sin, sqrt

comptime F32Ptr = MutPointer[Float32, MutUntrackedOrigin]
comptime ImmF32Ptr = ImmPointer[Float32, ImmUntrackedOrigin]
comptime I32Ptr = MutPointer[Int32, MutUntrackedOrigin]
comptime ImmI32Ptr = ImmPointer[Int32, ImmUntrackedOrigin]
comptime ImmU16Ptr = ImmPointer[UInt16, ImmUntrackedOrigin]
comptime ImmU8Ptr = ImmPointer[UInt8, ImmUntrackedOrigin]
comptime ScratchPtr[A: AddressSpace] = MutPointer[Float32, MutUntrackedOrigin, address_space=A]

# ---------------------------------------------------------------- lane-major memory access


@inline(.always)
def lload[W: Int, A: AddressSpace](p: Pointer[Float32, _, address_space=A], i: Int) -> SIMD[DType.float32, W]:
    comptime if W == 1:
        return rebind[SIMD[DType.float32, W]](p[unsafe_offset=i])
    else:
        return p.unsafe_offset(i * W).unsafe_load[width=W]()


@inline(.always)
def lstore[W: Int, A: AddressSpace](p: MutPointer[Float32, _, address_space=A], i: Int, v: SIMD[DType.float32, W]):
    comptime if W == 1:
        p[unsafe_offset=i] = rebind[Float32](v)
    else:
        p.unsafe_offset(i * W).unsafe_store(v)


# ---------------------------------------------------------------- lane-generic 3D types


@fieldwise_init
struct Vec3[W: Int = 1](TrivialRegisterPassable):
    var x: SIMD[DType.float32, Self.W]
    var y: SIMD[DType.float32, Self.W]
    var z: SIMD[DType.float32, Self.W]

    @staticmethod
    @inline(.always)
    def zero() -> Self:
        return Self(SIMD[DType.float32, Self.W](0.0), SIMD[DType.float32, Self.W](0.0), SIMD[DType.float32, Self.W](0.0))

    @staticmethod
    @inline(.always)
    def splat(x: Float32, y: Float32, z: Float32) -> Self:
        return Self(SIMD[DType.float32, Self.W](x), SIMD[DType.float32, Self.W](y), SIMD[DType.float32, Self.W](z))

    @staticmethod
    @inline(.always)
    def splat_v(v: Vec3[1]) -> Self:
        return Self(SIMD[DType.float32, Self.W](v.x), SIMD[DType.float32, Self.W](v.y), SIMD[DType.float32, Self.W](v.z))

    @staticmethod
    @inline(.always)
    def select(mask: SIMD[DType.bool, Self.W], a: Self, b: Self) -> Self:
        return Self(mask.select(a.x, b.x), mask.select(a.y, b.y), mask.select(a.z, b.z))

    @inline(.always)
    def __add__(self, other: Self) -> Self:
        return Self(self.x + other.x, self.y + other.y, self.z + other.z)

    @inline(.always)
    def __sub__(self, other: Self) -> Self:
        return Self(self.x - other.x, self.y - other.y, self.z - other.z)

    @inline(.always)
    def __mul__(self, s: SIMD[DType.float32, Self.W]) -> Self:
        return Self(self.x * s, self.y * s, self.z * s)

    @inline(.always)
    def scale(self, s: Float32) -> Self:
        var sv = SIMD[DType.float32, Self.W](s)
        return Self(self.x * sv, self.y * sv, self.z * sv)

    @inline(.always)
    def dot(self, other: Self) -> SIMD[DType.float32, Self.W]:
        return self.x * other.x + self.y * other.y + self.z * other.z

    @inline(.always)
    def cross(self, other: Self) -> Self:
        return Self(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    @inline(.always)
    def norm(self) -> SIMD[DType.float32, Self.W]:
        return sqrt(self.dot(self))


@fieldwise_init
struct Mat3[W: Int = 1](TrivialRegisterPassable):
    var m0: SIMD[DType.float32, Self.W]
    var m1: SIMD[DType.float32, Self.W]
    var m2: SIMD[DType.float32, Self.W]
    var m3: SIMD[DType.float32, Self.W]
    var m4: SIMD[DType.float32, Self.W]
    var m5: SIMD[DType.float32, Self.W]
    var m6: SIMD[DType.float32, Self.W]
    var m7: SIMD[DType.float32, Self.W]
    var m8: SIMD[DType.float32, Self.W]

    @staticmethod
    @inline(.always)
    def zero() -> Self:
        var z = SIMD[DType.float32, Self.W](0.0)
        return Self(z, z, z, z, z, z, z, z, z)

    @staticmethod
    @inline(.always)
    def eye() -> Self:
        var z = SIMD[DType.float32, Self.W](0.0)
        var o = SIMD[DType.float32, Self.W](1.0)
        return Self(o, z, z, z, o, z, z, z, o)

    @staticmethod
    @inline(.always)
    def splat(m: Mat3[1]) -> Self:
        comptime F = SIMD[DType.float32, Self.W]
        return Self(F(m.m0), F(m.m1), F(m.m2), F(m.m3), F(m.m4), F(m.m5), F(m.m6), F(m.m7), F(m.m8))

    @staticmethod
    @inline(.always)
    def select(mask: SIMD[DType.bool, Self.W], a: Self, b: Self) -> Self:
        return Self(
            mask.select(a.m0, b.m0), mask.select(a.m1, b.m1), mask.select(a.m2, b.m2),
            mask.select(a.m3, b.m3), mask.select(a.m4, b.m4), mask.select(a.m5, b.m5),
            mask.select(a.m6, b.m6), mask.select(a.m7, b.m7), mask.select(a.m8, b.m8),
        )

    @inline(.always)
    def lane(self, idx: Int) -> Mat3[1]:
        return Mat3[1](
            self.m0[idx], self.m1[idx], self.m2[idx],
            self.m3[idx], self.m4[idx], self.m5[idx],
            self.m6[idx], self.m7[idx], self.m8[idx],
        )

    @inline(.always)
    def set_lane(mut self, idx: Int, m: Mat3[1]):
        self.m0[idx] = m.m0
        self.m1[idx] = m.m1
        self.m2[idx] = m.m2
        self.m3[idx] = m.m3
        self.m4[idx] = m.m4
        self.m5[idx] = m.m5
        self.m6[idx] = m.m6
        self.m7[idx] = m.m7
        self.m8[idx] = m.m8

    @inline(.always)
    def mul(self, b: Self) -> Self:
        return Self(
            self.m0 * b.m0 + self.m1 * b.m3 + self.m2 * b.m6,
            self.m0 * b.m1 + self.m1 * b.m4 + self.m2 * b.m7,
            self.m0 * b.m2 + self.m1 * b.m5 + self.m2 * b.m8,
            self.m3 * b.m0 + self.m4 * b.m3 + self.m5 * b.m6,
            self.m3 * b.m1 + self.m4 * b.m4 + self.m5 * b.m7,
            self.m3 * b.m2 + self.m4 * b.m5 + self.m5 * b.m8,
            self.m6 * b.m0 + self.m7 * b.m3 + self.m8 * b.m6,
            self.m6 * b.m1 + self.m7 * b.m4 + self.m8 * b.m7,
            self.m6 * b.m2 + self.m7 * b.m5 + self.m8 * b.m8,
        )

    @inline(.always)
    def tmul(self, b: Self) -> Self:
        return Self(
            self.m0 * b.m0 + self.m3 * b.m3 + self.m6 * b.m6,
            self.m0 * b.m1 + self.m3 * b.m4 + self.m6 * b.m7,
            self.m0 * b.m2 + self.m3 * b.m5 + self.m6 * b.m8,
            self.m1 * b.m0 + self.m4 * b.m3 + self.m7 * b.m6,
            self.m1 * b.m1 + self.m4 * b.m4 + self.m7 * b.m7,
            self.m1 * b.m2 + self.m4 * b.m5 + self.m7 * b.m8,
            self.m2 * b.m0 + self.m5 * b.m3 + self.m8 * b.m6,
            self.m2 * b.m1 + self.m5 * b.m4 + self.m8 * b.m7,
            self.m2 * b.m2 + self.m5 * b.m5 + self.m8 * b.m8,
        )

    @inline(.always)
    def mul_vec(self, v: Vec3[Self.W]) -> Vec3[Self.W]:
        return Vec3[Self.W](
            self.m0 * v.x + self.m1 * v.y + self.m2 * v.z,
            self.m3 * v.x + self.m4 * v.y + self.m5 * v.z,
            self.m6 * v.x + self.m7 * v.y + self.m8 * v.z,
        )

    @inline(.always)
    def tmul_vec(self, v: Vec3[Self.W]) -> Vec3[Self.W]:
        return Vec3[Self.W](
            self.m0 * v.x + self.m3 * v.y + self.m6 * v.z,
            self.m1 * v.x + self.m4 * v.y + self.m7 * v.z,
            self.m2 * v.x + self.m5 * v.y + self.m8 * v.z,
        )

    @inline(.always)
    def det(self) -> SIMD[DType.float32, Self.W]:
        return (
            self.m0 * (self.m4 * self.m8 - self.m5 * self.m7)
            - self.m1 * (self.m3 * self.m8 - self.m5 * self.m6)
            + self.m2 * (self.m3 * self.m7 - self.m4 * self.m6)
        )

    @inline(.always)
    def add_outer(mut self, a: Vec3[Self.W], b: Vec3[Self.W]):
        self.m0 += a.x * b.x
        self.m1 += a.x * b.y
        self.m2 += a.x * b.z
        self.m3 += a.y * b.x
        self.m4 += a.y * b.y
        self.m5 += a.y * b.z
        self.m6 += a.z * b.x
        self.m7 += a.z * b.y
        self.m8 += a.z * b.z

    @inline(.always)
    def add_cross_normal_outer(mut self, a0: Vec3[Self.W], a1: Vec3[Self.W], b0: Vec3[Self.W], b1: Vec3[Self.W]):
        comptime F = SIMD[DType.float32, Self.W]
        var na = a0.cross(a1)
        var nb = b0.cross(b1)
        var lna = na.norm()
        var lnb = nb.norm()
        var ok = lna.gt(1.0e-9) & lnb.gt(1.0e-9)
        if ok.reduce_or():
            var sa = ok.select(a0.norm() / (lna + F(1.0e-8)), F(0.0))
            var sb = ok.select(b0.norm() / (lnb + F(1.0e-8)), F(0.0))
            self.add_outer(na * sa, nb * sb)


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
        return Vec3[Self.W](
            self.R.m0 * p.x + self.R.m1 * p.y + self.R.m2 * p.z + self.t.x,
            self.R.m3 * p.x + self.R.m4 * p.y + self.R.m5 * p.z + self.t.y,
            self.R.m6 * p.x + self.R.m7 * p.y + self.R.m8 * p.z + self.t.z,
        )

    @inline(.always)
    def transform_scalar(self, px: Float32, py: Float32, pz: Float32) -> Vec3[Self.W]:
        comptime F = SIMD[DType.float32, Self.W]
        var sx = F(px)
        var sy = F(py)
        var sz = F(pz)
        return Vec3[Self.W](
            self.R.m0 * sx + self.R.m1 * sy + self.R.m2 * sz + self.t.x,
            self.R.m3 * sx + self.R.m4 * sy + self.R.m5 * sz + self.t.y,
            self.R.m6 * sx + self.R.m7 * sy + self.R.m8 * sz + self.t.z,
        )

    @inline(.always)
    def mul(self, b: Self) -> Self:
        return Self(self.R.mul(b.R), self.R.mul_vec(b.t) + self.t)

    @inline(.always)
    def inv(self) -> Self:
        var Rt = Mat3[Self.W](
            self.R.m0, self.R.m3, self.R.m6,
            self.R.m1, self.R.m4, self.R.m7,
            self.R.m2, self.R.m5, self.R.m8,
        )
        var nt = Rt.mul_vec(self.t)
        return Self(Rt, Vec3[Self.W](-nt.x, -nt.y, -nt.z))


comptime Vec3f = Vec3[1]
comptime Mat3f = Mat3[1]
comptime SE3f = SE3[1]


# ---------------------------------------------------------------- lane-major load / store


@inline(.always)
def load_vec3[W: Int = 1, addr: AddressSpace = AddressSpace.GENERIC](p: Pointer[Float32, _, address_space=addr], idx: Int) -> Vec3[W]:
    var o = idx * 3
    return Vec3[W](lload[W](p, o), lload[W](p, o + 1), lload[W](p, o + 2))


@inline(.always)
def store_vec3[W: Int = 1, addr: AddressSpace = AddressSpace.GENERIC](p: MutPointer[Float32, _, address_space=addr], idx: Int, v: Vec3[W]):
    var o = idx * 3
    lstore[W](p, o, v.x)
    lstore[W](p, o + 1, v.y)
    lstore[W](p, o + 2, v.z)


@inline(.always)
def load_mat3[W: Int = 1, addr: AddressSpace = AddressSpace.GENERIC](p: Pointer[Float32, _, address_space=addr], idx: Int) -> Mat3[W]:
    var o = idx * 9
    return Mat3[W](
        lload[W](p, o + 0), lload[W](p, o + 1), lload[W](p, o + 2),
        lload[W](p, o + 3), lload[W](p, o + 4), lload[W](p, o + 5),
        lload[W](p, o + 6), lload[W](p, o + 7), lload[W](p, o + 8),
    )


@inline(.always)
def store_mat3[W: Int = 1, addr: AddressSpace = AddressSpace.GENERIC](p: MutPointer[Float32, _, address_space=addr], idx: Int, m: Mat3[W]):
    var o = idx * 9
    lstore[W](p, o + 0, m.m0)
    lstore[W](p, o + 1, m.m1)
    lstore[W](p, o + 2, m.m2)
    lstore[W](p, o + 3, m.m3)
    lstore[W](p, o + 4, m.m4)
    lstore[W](p, o + 5, m.m5)
    lstore[W](p, o + 6, m.m6)
    lstore[W](p, o + 7, m.m7)
    lstore[W](p, o + 8, m.m8)


@inline(.always)
def tet_point[W: Int, A: AddressSpace](src: Pointer[Float32, _, address_space=A], tri: ImmI32Ptr, bary: ImmF32Ptr, i: Int) -> Vec3[W]:
    """Point i of a barycentric transfer from the mesh `src`: triangle `tri[i]` and its normal offset, weighted by `bary[i]`."""
    var p0 = load_vec3[W](src, Int(tri[unsafe_offset=i * 3 + 0]))
    var p1 = load_vec3[W](src, Int(tri[unsafe_offset=i * 3 + 1]))
    var p2 = load_vec3[W](src, Int(tri[unsafe_offset=i * 3 + 2]))
    var p3 = p0 + (p1 - p0).cross(p2 - p0)
    var b0 = bary[unsafe_offset=i * 4 + 0]
    var b1 = bary[unsafe_offset=i * 4 + 1]
    var b2 = bary[unsafe_offset=i * 4 + 2]
    var b3 = bary[unsafe_offset=i * 4 + 3]
    return p0.scale(b0) + p1.scale(b1) + p2.scale(b2) + p3.scale(b3)


# ---------------------------------------------------------------- lane-safe rotations & polar projection


@inline(.always)
def rodrigues_vec_to_mat[W: Int = 1](w: Vec3[W]) -> Mat3[W]:
    comptime F = SIMD[DType.float32, W]
    var theta = w.norm()
    var c1: F
    var c2: F
    comptime if W == 1:
        c1 = F(1.0)
        c2 = F(0.5)
        if theta[0] > 1.0e-4:
            c1 = sin(theta) / theta
            c2 = (F(1.0) - cos(theta)) / (theta * theta)
    else:
        var big = theta.gt(1.0e-4)
        var safe_t = big.select(theta, F(1.0))
        c1 = big.select(sin(safe_t) / safe_t, F(1.0))
        c2 = big.select((F(1.0) - cos(safe_t)) / (safe_t * safe_t), F(0.5))
    var wx = w.x
    var wy = w.y
    var wz = w.z
    var wx2 = wx * wx
    var wy2 = wy * wy
    var wz2 = wz * wz
    var wxy = wx * wy
    var wxz = wx * wz
    var wyz = wy * wz
    return Mat3[W](
        F(1.0) - c2 * (wy2 + wz2), -c1 * wz + c2 * wxy, c1 * wy + c2 * wxz,
        c1 * wz + c2 * wxy, F(1.0) - c2 * (wx2 + wz2), -c1 * wx + c2 * wyz,
        -c1 * wy + c2 * wxz, c1 * wx + c2 * wyz, F(1.0) - c2 * (wx2 + wy2),
    )


@inline(.always)
def rodrigues_align_vectors[W: Int = 1](tgt: Vec3[W], src: Vec3[W]) -> Mat3[W]:
    comptime F = SIMD[DType.float32, W]
    var eps = F(1.0e-8)
    var a_len = max(src.norm(), eps)
    var b_len = max(tgt.norm(), eps)
    var a_u = src * (F(1.0) / a_len)
    var b_u = tgt * (F(1.0) / b_len)
    var dot = min(max(a_u.dot(b_u), F(-1.0)), F(1.0))
    var anti = dot.lt(-1.0 + 1.0e-6)

    var k = a_u.cross(b_u)
    var safe_denom = anti.select(F(1.0), F(1.0) + dot)
    var factor = F(1.0) / safe_denom
    var kx = k.x
    var ky = k.y
    var kz = k.z
    var kx2 = kx * kx
    var ky2 = ky * ky
    var kz2 = kz * kz
    var kxy = kx * ky
    var kxz = kx * kz
    var kyz = ky * kz
    var R = Mat3[W](
        F(1.0) - factor * (ky2 + kz2), -kz + factor * kxy, ky + factor * kxz,
        kz + factor * kxy, F(1.0) - factor * (kx2 + kz2), -kx + factor * kyz,
        -ky + factor * kxz, kx + factor * kyz, F(1.0) - factor * (kx2 + ky2),
    )

    if anti.reduce_or():
        var big_x = abs(a_u.x).gt(0.6)
        var ref_v = Vec3[W](big_x.select(F(0.0), F(1.0)), big_x.select(F(1.0), F(0.0)), F(0.0))
        var perp = a_u.cross(ref_v)
        var plen = max(perp.norm(), eps)
        var u = perp * (F(1.0) / plen)
        var R180 = Mat3[W](
            F(2.0) * u.x * u.x - F(1.0), F(2.0) * u.x * u.y, F(2.0) * u.x * u.z,
            F(2.0) * u.y * u.x, F(2.0) * u.y * u.y - F(1.0), F(2.0) * u.y * u.z,
            F(2.0) * u.z * u.x, F(2.0) * u.z * u.y, F(2.0) * u.z * u.z - F(1.0),
        )
        R = Mat3[W].select(anti, R180, R)
    return R


@inline(.never)
def kabsch_svd3(hf: Mat3f) -> Mat3f:
    """The rotation R of the polar decomposition of H (maximises tr(R^T H), det R = +1), in float32.

    One-sided (Hestenes) Jacobi: rotate the columns of H until they are orthogonal, accumulating V; the columns are then
    H V = U S. It reads the Gram entries off the rotated columns instead of updating H^T H, so its error scales with
    eps / s2, not eps / s2^2 as a two-sided Jacobi on H^T H would in float32.
    """
    var A: Array[Float32, 9] = [hf.m0, hf.m1, hf.m2, hf.m3, hf.m4, hf.m5, hf.m6, hf.m7, hf.m8]  # A[row * 3 + col]
    var V: Array[Float32, 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    comptime PAIRS_P: Array[Int, 3] = [0, 0, 1]
    comptime PAIRS_Q: Array[Int, 3] = [1, 2, 2]
    comptime EPS: Float32 = 1.1920929e-07
    for _ in range(10):
        comptime for idx in range(3):
            comptime p = PAIRS_P[idx]
            comptime q = PAIRS_Q[idx]
            var alpha = A[p] * A[p] + A[3 + p] * A[3 + p] + A[6 + p] * A[6 + p]
            var beta = A[q] * A[q] + A[3 + q] * A[3 + q] + A[6 + q] * A[6 + q]
            var gamma = A[p] * A[q] + A[3 + p] * A[3 + q] + A[6 + p] * A[6 + q]
            if abs(gamma) >= 1.0e-30 and abs(gamma) > EPS * sqrt(alpha * beta):
                var zeta = (beta - alpha) / (2.0 * gamma)
                var t: Float32
                if zeta >= 0.0:
                    t = 1.0 / (zeta + sqrt(1.0 + zeta * zeta))
                else:
                    t = -1.0 / (-zeta + sqrt(1.0 + zeta * zeta))
                var c = 1.0 / sqrt(1.0 + t * t)
                var s = t * c
                comptime for row in range(3):
                    var ap = A[row * 3 + p]
                    var aq = A[row * 3 + q]
                    A[row * 3 + p] = c * ap - s * aq
                    A[row * 3 + q] = s * ap + c * aq
                    var vp = V[row * 3 + p]
                    var vq = V[row * 3 + q]
                    V[row * 3 + p] = c * vp - s * vq
                    V[row * 3 + q] = s * vp + c * vq

    var d0 = A[0] * A[0] + A[3] * A[3] + A[6] * A[6]
    var d1 = A[1] * A[1] + A[4] * A[4] + A[7] * A[7]
    var d2 = A[2] * A[2] + A[5] * A[5] + A[8] * A[8]
    var o0: Int = 0
    var o1: Int = 1
    var o2: Int = 2
    if d0 < d1:
        var td = d0
        d0 = d1
        d1 = td
        var to = o0
        o0 = o1
        o1 = to
    if d1 < d2:
        d1 = d2
        var to = o1
        o1 = o2
        o2 = to
    if d0 < d1:
        var to = o0
        o0 = o1
        o1 = to

    var Vs = Array[Float32, 9](fill=0.0)
    var b0 = Array[Float32, 3](fill=0.0)
    var b1 = Array[Float32, 3](fill=0.0)
    comptime for row in range(3):
        Vs[row * 3 + 0] = V[row * 3 + o0]
        Vs[row * 3 + 1] = V[row * 3 + o1]
        Vs[row * 3 + 2] = V[row * 3 + o2]
        b0[row] = A[row * 3 + o0]
        b1[row] = A[row * 3 + o1]

    var detV = (
        Vs[0] * (Vs[4] * Vs[8] - Vs[5] * Vs[7])
        - Vs[1] * (Vs[3] * Vs[8] - Vs[5] * Vs[6])
        + Vs[2] * (Vs[3] * Vs[7] - Vs[4] * Vs[6])
    )
    if detV < 0.0:
        Vs[2] = -Vs[2]
        Vs[5] = -Vs[5]
        Vs[8] = -Vs[8]

    var n0 = sqrt(b0[0] * b0[0] + b0[1] * b0[1] + b0[2] * b0[2])
    if n0 <= 1.0e-14:
        return Mat3f.eye()
    var u0: Array[Float32, 3] = [b0[0] / n0, b0[1] / n0, b0[2] / n0]
    var proj = u0[0] * b1[0] + u0[1] * b1[1] + u0[2] * b1[2]
    b1[0] -= proj * u0[0]
    b1[1] -= proj * u0[1]
    b1[2] -= proj * u0[2]
    var n1 = sqrt(b1[0] * b1[0] + b1[1] * b1[1] + b1[2] * b1[2])
    var u1 = Array[Float32, 3](fill=0.0)
    # Relative to the largest singular value: in float32 an exact rank-1 H leaves a rotated second column of about
    # eps * n0, whose direction is noise.
    if n1 > 1.0e-14 and n1 > 8.0 * EPS * n0:
        u1[0] = b1[0] / n1
        u1[1] = b1[1] / n1
        u1[2] = b1[2] / n1
    else:
        if abs(u0[0]) < 0.9:
            u1[0] = 0.0
            u1[1] = -u0[2]
            u1[2] = u0[1]
        else:
            u1[0] = -u0[2]
            u1[1] = 0.0
            u1[2] = u0[0]
        var rn = sqrt(u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2])
        u1[0] /= rn
        u1[1] /= rn
        u1[2] /= rn
    var u2: Array[Float32, 3] = [
        u0[1] * u1[2] - u0[2] * u1[1],
        u0[2] * u1[0] - u0[0] * u1[2],
        u0[0] * u1[1] - u0[1] * u1[0],
    ]

    return Mat3f(
        u0[0] * Vs[0] + u1[0] * Vs[1] + u2[0] * Vs[2],
        u0[0] * Vs[3] + u1[0] * Vs[4] + u2[0] * Vs[5],
        u0[0] * Vs[6] + u1[0] * Vs[7] + u2[0] * Vs[8],
        u0[1] * Vs[0] + u1[1] * Vs[1] + u2[1] * Vs[2],
        u0[1] * Vs[3] + u1[1] * Vs[4] + u2[1] * Vs[5],
        u0[1] * Vs[6] + u1[1] * Vs[7] + u2[1] * Vs[8],
        u0[2] * Vs[0] + u1[2] * Vs[1] + u2[2] * Vs[2],
        u0[2] * Vs[3] + u1[2] * Vs[4] + u2[2] * Vs[5],
        u0[2] * Vs[6] + u1[2] * Vs[7] + u2[2] * Vs[8],
    )


@inline(.always)
def rot_is_valid[W: Int = 1](R: Mat3[W]) -> SIMD[DType.bool, W]:
    comptime F = SIMD[DType.float32, W]
    var fin = (
        isfinite(R.m0) & isfinite(R.m1) & isfinite(R.m2)
        & isfinite(R.m3) & isfinite(R.m4) & isfinite(R.m5)
        & isfinite(R.m6) & isfinite(R.m7) & isfinite(R.m8)
    )
    var det = R.det()
    var det_ok = isfinite(det) & det.gt(0.0) & abs(det - F(1.0)).le(1.0e-2)
    var RtR = R.tmul(R)
    var max_err = max(
        max(max(abs(RtR.m0 - F(1.0)), abs(RtR.m1)), max(abs(RtR.m2), abs(RtR.m3))),
        max(max(abs(RtR.m4 - F(1.0)), abs(RtR.m5)), max(max(abs(RtR.m6), abs(RtR.m7)), abs(RtR.m8 - F(1.0)))),
    )
    return fin & det_ok & isfinite(max_err) & max_err.le(1.0e-2)


@inline(.never)
def polar_auto_from_cov[W: Int = 1](
    H_in: Mat3[W],
    R_ref: Mat3[W],
    has_ref: Bool,
    prior_strength: Float32,
    rank_threshold: Float32,
) -> Mat3[W]:
    comptime F = SIMD[DType.float32, W]
    var H = H_in
    var r0 = abs(H.m0) + abs(H.m1) + abs(H.m2)
    var r1 = abs(H.m3) + abs(H.m4) + abs(H.m5)
    var r2 = abs(H.m6) + abs(H.m7) + abs(H.m8)
    var prior_scale = max(max(r0, max(r1, r2)), F(1.0e-8))
    var volume_score = abs(H.det()) / (prior_scale * prior_scale * prior_scale)
    var rank_weight = min(max((F(rank_threshold) - volume_score) / F(rank_threshold), F(0.0)), F(1.0))
    var prior = F(prior_strength) * rank_weight * prior_scale
    if has_ref:
        H.m0 += prior * R_ref.m0
        H.m1 += prior * R_ref.m1
        H.m2 += prior * R_ref.m2
        H.m3 += prior * R_ref.m3
        H.m4 += prior * R_ref.m4
        H.m5 += prior * R_ref.m5
        H.m6 += prior * R_ref.m6
        H.m7 += prior * R_ref.m7
        H.m8 += prior * R_ref.m8
    else:
        H.m0 += prior
        H.m4 += prior
        H.m8 += prior

    var neg_det = H.det().lt(0.0)
    comptime if W == 1:
        if neg_det[0]:
            return rebind[Mat3[W]](kabsch_svd3(H.lane(0)))

    r0 = abs(H.m0) + abs(H.m1) + abs(H.m2)
    r1 = abs(H.m3) + abs(H.m4) + abs(H.m5)
    r2 = abs(H.m6) + abs(H.m7) + abs(H.m8)
    var max_sum = max(max(r0, max(r1, r2)), F(1.0e-8))
    var inv_s = F(1.0) / max_sum
    var R = Mat3[W](
        H.m0 * inv_s, H.m1 * inv_s, H.m2 * inv_s,
        H.m3 * inv_s, H.m4 * inv_s, H.m5 * inv_s,
        H.m6 * inv_s, H.m7 * inv_s, H.m8 * inv_s,
    )

    for _ in range(30):
        var RtR = R.tmul(R)
        var term = Mat3[W](
            F(3.0) - RtR.m0, -RtR.m1, -RtR.m2,
            -RtR.m3, F(3.0) - RtR.m4, -RtR.m5,
            -RtR.m6, -RtR.m7, F(3.0) - RtR.m8,
        )
        var Rn = R.mul(term)
        R = Mat3[W](
            Rn.m0 * F(0.5), Rn.m1 * F(0.5), Rn.m2 * F(0.5),
            Rn.m3 * F(0.5), Rn.m4 * F(0.5), Rn.m5 * F(0.5),
            Rn.m6 * F(0.5), Rn.m7 * F(0.5), Rn.m8 * F(0.5),
        )

    var flip = R.det().lt(0.0)
    R.m2 = flip.select(-R.m2, R.m2)
    R.m5 = flip.select(-R.m5, R.m5)
    R.m8 = flip.select(-R.m8, R.m8)

    var needs = neg_det | ~rot_is_valid(R)
    if needs.reduce_or():
        comptime if W == 1:
            return rebind[Mat3[W]](kabsch_svd3(H.lane(0)))
        else:
            comptime for l in range(W):
                if needs[l]:
                    R.set_lane(l, kabsch_svd3(H.lane(l)))
    return R


@inline(.always)
def mat3_to_rotvec(R: Mat3f) -> Vec3f:
    """SciPy's ``Rotation.from_matrix(R).as_rotvec()`` in float32: Shepperd's quaternion (the largest of w, x, y, z
    first, ties to the earlier one, as SciPy's argmax), normalised with w >= 0, then ``2 atan2(|v|, w) v / |v|``, a series
    below 1e-3 rad. Its input is float32 already, so float32 arithmetic adds a few ulp to SciPy's float64 result."""
    var m00 = R.m0
    var m01 = R.m1
    var m02 = R.m2
    var m10 = R.m3
    var m11 = R.m4
    var m12 = R.m5
    var m20 = R.m6
    var m21 = R.m7
    var m22 = R.m8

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
    if qn > 0.0:
        var inv = 1.0 / qn
        qx *= inv
        qy *= inv
        qz *= inv
        qw *= inv
    if qw < 0.0:
        qx = -qx
        qy = -qy
        qz = -qz
        qw = -qw
    var vn = sqrt(qx * qx + qy * qy + qz * qz)
    var angle = 2.0 * atan2(vn, qw)
    var scale: Float32
    if angle <= 1.0e-3:
        var a2 = angle * angle
        scale = 2.0 + a2 / 12.0 + (7.0 * a2 * a2) / 2880.0
    else:
        scale = angle / vn
    return Vec3f(qx * scale, qy * scale, qz * scale)


# ---------------------------------------------------------------- 3x4 row-major SE(3) (16-byte float4 rows)


@inline(.always)
def load_xf[W: Int, A: AddressSpace](p: Pointer[Float32, _, address_space=A], idx: Int) -> SE3[W]:
    """Load 3x4 row-major rigid transform [R00 R01 R02 tx, R10 R11 R12 ty, R20 R21 R22 tz]."""
    var base = idx * 12
    comptime if W == 1:
        var r0 = p.unsafe_offset(base + 0).unsafe_load[width=4]()
        var r1 = p.unsafe_offset(base + 4).unsafe_load[width=4]()
        var r2 = p.unsafe_offset(base + 8).unsafe_load[width=4]()
        return SE3[W](
            Mat3[W](
                SIMD[DType.float32, W](r0[0]), SIMD[DType.float32, W](r0[1]), SIMD[DType.float32, W](r0[2]),
                SIMD[DType.float32, W](r1[0]), SIMD[DType.float32, W](r1[1]), SIMD[DType.float32, W](r1[2]),
                SIMD[DType.float32, W](r2[0]), SIMD[DType.float32, W](r2[1]), SIMD[DType.float32, W](r2[2]),
            ),
            Vec3[W](SIMD[DType.float32, W](r0[3]), SIMD[DType.float32, W](r1[3]), SIMD[DType.float32, W](r2[3])),
        )
    else:
        return SE3[W](
            Mat3[W](
                lload[W](p, base + 0), lload[W](p, base + 1), lload[W](p, base + 2),
                lload[W](p, base + 4), lload[W](p, base + 5), lload[W](p, base + 6),
                lload[W](p, base + 8), lload[W](p, base + 9), lload[W](p, base + 10),
            ),
            Vec3[W](lload[W](p, base + 3), lload[W](p, base + 7), lload[W](p, base + 11)),
        )


@inline(.always)
def store_xf[W: Int, A: AddressSpace](p: MutPointer[Float32, _, address_space=A], idx: Int, xf: SE3[W]):
    """Store 3x4 row-major rigid transform [R00 R01 R02 tx, R10 R11 R12 ty, R20 R21 R22 tz]."""
    var base = idx * 12
    comptime if W == 1:
        var r0 = SIMD[DType.float32, 4](rebind[Float32](xf.R.m0), rebind[Float32](xf.R.m1), rebind[Float32](xf.R.m2), rebind[Float32](xf.t.x))
        var r1 = SIMD[DType.float32, 4](rebind[Float32](xf.R.m3), rebind[Float32](xf.R.m4), rebind[Float32](xf.R.m5), rebind[Float32](xf.t.y))
        var r2 = SIMD[DType.float32, 4](rebind[Float32](xf.R.m6), rebind[Float32](xf.R.m7), rebind[Float32](xf.R.m8), rebind[Float32](xf.t.z))
        p.unsafe_offset(base + 0).unsafe_store(r0)
        p.unsafe_offset(base + 4).unsafe_store(r1)
        p.unsafe_offset(base + 8).unsafe_store(r2)
    else:
        lstore[W](p, base + 0, xf.R.m0)
        lstore[W](p, base + 1, xf.R.m1)
        lstore[W](p, base + 2, xf.R.m2)
        lstore[W](p, base + 3, xf.t.x)
        lstore[W](p, base + 4, xf.R.m3)
        lstore[W](p, base + 5, xf.R.m4)
        lstore[W](p, base + 6, xf.R.m5)
        lstore[W](p, base + 7, xf.t.y)
        lstore[W](p, base + 8, xf.R.m6)
        lstore[W](p, base + 9, xf.R.m7)
        lstore[W](p, base + 10, xf.R.m8)
        lstore[W](p, base + 11, xf.t.z)


@inline(.always)
def xf_apply4_f(p: Pointer[Float32, _, address_space=_], idx: Int, x: Float32, y: Float32, z: Float32) -> Vec3f:
    """Apply 16-byte aligned 3x4 rigid transform using three float4 loads (GPU hot path)."""
    var base = idx * 12
    var r0 = p.unsafe_offset(base + 0).unsafe_load[width=4]()
    var r1 = p.unsafe_offset(base + 4).unsafe_load[width=4]()
    var r2 = p.unsafe_offset(base + 8).unsafe_load[width=4]()
    return Vec3f(
        r0[0] * x + r0[1] * y + r0[2] * z + r0[3],
        r1[0] * x + r1[1] * y + r1[2] * z + r1[3],
        r2[0] * x + r2[1] * y + r2[2] * z + r2[3],
    )


@inline(.always)
def inv3_spd_f(D: Mat3f) -> Tuple[Bool, Mat3f]:
    """Invert 3x3 SPD block; returns (ok, D^-1)."""
    var c00 = D.m4 * D.m8 - D.m5 * D.m7
    var c01 = D.m5 * D.m6 - D.m3 * D.m8
    var c02 = D.m3 * D.m7 - D.m4 * D.m6
    var det = D.m0 * c00 + D.m1 * c01 + D.m2 * c02
    if not (det > 0.0) or not isfinite(det) or not (D.m0 > 0.0):
        return (False, Mat3f.zero())
    var id = Float32(1.0) / det
    return (
        True,
        Mat3f(
            c00 * id,
            (D.m2 * D.m7 - D.m1 * D.m8) * id,
            (D.m1 * D.m5 - D.m2 * D.m4) * id,
            c01 * id,
            (D.m0 * D.m8 - D.m2 * D.m6) * id,
            (D.m2 * D.m3 - D.m0 * D.m5) * id,
            c02 * id,
            (D.m1 * D.m6 - D.m0 * D.m7) * id,
            (D.m0 * D.m4 - D.m1 * D.m3) * id,
        ),
    )
