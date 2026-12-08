"""Cooperative execution team abstraction for single-source CPU + GPU Mojo phases.

- `Serial`: one CPU thread operating on `W` frames in SIMD lanes (`SIZE = 1`, `ADDR = GENERIC`, no-op sync/sum).
- `Block[N]`: one GPU thread block of `N` threads operating on 1 frame (`SIZE = N`, `ADDR = SHARED`, barrier + warp/block sum).
"""

from max.gpu import WARP_SIZE, thread_idx
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from max.gpu.sync import barrier

from math3d import ScratchPtr, Vec3, Vec3f


trait Team(TrivialRegisterPassable):
    comptime SIZE: Int
    comptime ADDR: AddressSpace

    def rank(self) -> Int:
        ...

    def sync(self):
        ...

    def sum[W: Int](self, v: SIMD[DType.float32, W]) -> SIMD[DType.float32, W]:
        ...

    def sum_vec3[W: Int](self, v: Vec3[W]) -> Vec3[W]:
        ...


@fieldwise_init
struct Serial(Team):
    """One CPU thread works on one SIMD lane group of W frames."""

    comptime SIZE: Int = 1
    comptime ADDR: AddressSpace = AddressSpace.GENERIC

    @inline(.always)
    def rank(self) -> Int:
        return 0

    @inline(.always)
    def sync(self):
        pass

    @inline(.always)
    def sum[W: Int](self, v: SIMD[DType.float32, W]) -> SIMD[DType.float32, W]:
        return v

    @inline(.always)
    def sum_vec3[W: Int](self, v: Vec3[W]) -> Vec3[W]:
        return v


@fieldwise_init
struct Block[N: Int](Team):
    """One GPU thread block of N threads (N = 256) works on one frame (W = 1)."""

    comptime SIZE: Int = Self.N
    comptime ADDR: AddressSpace = AddressSpace.SHARED
    var red: ScratchPtr[AddressSpace.SHARED]  # >= 24 floats of shared memory

    @inline(.always)
    def rank(self) -> Int:
        return thread_idx.x

    @inline(.always)
    def sync(self):
        barrier()

    @inline(.always)
    def sum[W: Int](self, v: SIMD[DType.float32, W]) -> SIMD[DType.float32, W]:
        comptime assert W == 1, "GPU Block team runs W = 1 frame per block"
        comptime assert Self.N == 256 and WARP_SIZE == 32, "Block[256] uses an 8-warp reduction of 32 lanes"
        return rebind[SIMD[DType.float32, W]](block_reduce_sum_f_8(rebind[Float32](v), self.red, thread_idx.x))

    @inline(.always)
    def sum_vec3[W: Int](self, v: Vec3[W]) -> Vec3[W]:
        comptime assert W == 1, "GPU Block team runs W = 1 frame per block"
        comptime assert Self.N == 256 and WARP_SIZE == 32, "Block[256] uses an 8-warp reduction of 32 lanes"
        var vf = Vec3[1](rebind[Float32](v.x), rebind[Float32](v.y), rebind[Float32](v.z))
        var res = block_reduce_sum_v3_8(vf, self.red, thread_idx.x)
        return Vec3[W](rebind[SIMD[DType.float32, W]](res.x), rebind[SIMD[DType.float32, W]](res.y), rebind[SIMD[DType.float32, W]](res.z))


# ---------------------------------------------------------------- GPU warp / block reductions


@inline(.always)
def warp_reduce_sum_f(v_in: Float32) -> Float32:
    comptime assert WARP_SIZE == 32, "a 32-lane shuffle reduction"
    var v = v_in
    v += warp.shuffle_down(v, UInt32(16))
    v += warp.shuffle_down(v, UInt32(8))
    v += warp.shuffle_down(v, UInt32(4))
    v += warp.shuffle_down(v, UInt32(2))
    v += warp.shuffle_down(v, UInt32(1))
    return v


@inline(.always)
def block_reduce_sum_f_8(val_in: Float32, smem_buf: MutPointer[Float32, _, address_space=.SHARED], tid: Int) -> Float32:
    comptime assert WARP_SIZE == 32, "8 warps of 32 lanes"
    var val = warp_reduce_sum_f(val_in)
    var lane = tid & 31
    var w = tid >> 5
    if lane == 0:
        smem_buf[unsafe_offset=w] = val
    barrier()
    if w == 0:
        var wv: Float32 = smem_buf[unsafe_offset=lane] if lane < 8 else Float32(0.0)
        wv += warp.shuffle_down(wv, UInt32(4))
        wv += warp.shuffle_down(wv, UInt32(2))
        wv += warp.shuffle_down(wv, UInt32(1))
        if lane == 0:
            smem_buf[unsafe_offset=0] = wv
    barrier()
    return smem_buf[unsafe_offset=0]


@inline(.always)
def block_reduce_sum_v3_8(val_in: Vec3f, smem_buf: MutPointer[Float32, _, address_space=.SHARED], tid: Int) -> Vec3f:
    comptime assert WARP_SIZE == 32, "8 warps of 32 lanes"
    var vx = warp_reduce_sum_f(val_in.x)
    var vy = warp_reduce_sum_f(val_in.y)
    var vz = warp_reduce_sum_f(val_in.z)
    var lane = tid & 31
    var w = tid >> 5
    if lane == 0:
        smem_buf[unsafe_offset=w * 3 + 0] = vx
        smem_buf[unsafe_offset=w * 3 + 1] = vy
        smem_buf[unsafe_offset=w * 3 + 2] = vz
    barrier()
    if w == 0:
        var rx: Float32 = smem_buf[unsafe_offset=lane * 3 + 0] if lane < 8 else Float32(0.0)
        var ry: Float32 = smem_buf[unsafe_offset=lane * 3 + 1] if lane < 8 else Float32(0.0)
        var rz: Float32 = smem_buf[unsafe_offset=lane * 3 + 2] if lane < 8 else Float32(0.0)
        rx += warp.shuffle_down(rx, UInt32(4))
        ry += warp.shuffle_down(ry, UInt32(4))
        rz += warp.shuffle_down(rz, UInt32(4))
        rx += warp.shuffle_down(rx, UInt32(2))
        ry += warp.shuffle_down(ry, UInt32(2))
        rz += warp.shuffle_down(rz, UInt32(2))
        rx += warp.shuffle_down(rx, UInt32(1))
        ry += warp.shuffle_down(ry, UInt32(1))
        rz += warp.shuffle_down(rz, UInt32(1))
        if lane == 0:
            smem_buf[unsafe_offset=0] = rx
            smem_buf[unsafe_offset=1] = ry
            smem_buf[unsafe_offset=2] = rz
    barrier()
    return Vec3f(smem_buf[unsafe_offset=0], smem_buf[unsafe_offset=1], smem_buf[unsafe_offset=2])


@inline(.always)
def warp_xor_sum_f(v_in: Float32) -> Float32:
    comptime assert WARP_SIZE == 32, "a 32-lane shuffle reduction"
    var v = v_in
    v += warp.shuffle_xor(v, UInt32(16))
    v += warp.shuffle_xor(v, UInt32(8))
    v += warp.shuffle_xor(v, UInt32(4))
    v += warp.shuffle_xor(v, UInt32(2))
    v += warp.shuffle_xor(v, UInt32(1))
    return v
