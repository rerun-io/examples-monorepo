"""Single-source CPU + GPU execution team: `Serial` (1 CPU thread, W SIMD frames) and `Block[256]` (GPU block, 1 frame)."""

from max.gpu import WARP_SIZE, thread_idx
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from max.gpu.sync import barrier
from std.atomic import Atomic, Ordering

from math3d import ScratchPtr, Vec3, lload, lstore


trait Team(TrivialRegisterPassable):
    comptime SIZE: Int
    comptime ADDR: AddressSpace
    comptime NWARPS: Int
    comptime WARP: Int

    def rank(self) -> Int:
        ...

    def warp_id(self) -> Int:
        ...

    def lane_id(self) -> Int:
        ...

    def sync(self):
        ...

    def sum_arr[K: Int, W: Int](self, vals: Array[SIMD[DType.float32, W], K]) -> Array[SIMD[DType.float32, W], K]:
        ...

    def warp_add[K: Int, W: Int](self, dst: ScratchPtr[Self.ADDR], seg: Int, vals: Array[SIMD[DType.float32, W], K]):
        ...

    def atomic_add[K: Int, W: Int](self, dst: ScratchPtr[Self.ADDR], idx: Int, vals: Array[SIMD[DType.float32, W], K]):
        ...


@inline(.always)
def sum_vec3[W: Int, T: Team](team: T, v: Vec3[W]) -> Vec3[W]:
    var r = team.sum_arr[3, W]([v.x, v.y, v.z])
    return Vec3[W](r[0], r[1], r[2])


@fieldwise_init
struct Serial(Team):
    comptime SIZE: Int = 1
    comptime ADDR: AddressSpace = AddressSpace.GENERIC
    comptime NWARPS: Int = 1
    comptime WARP: Int = 1

    @inline(.always)
    def rank(self) -> Int:
        return 0

    @inline(.always)
    def warp_id(self) -> Int:
        return 0

    @inline(.always)
    def lane_id(self) -> Int:
        return 0

    @inline(.always)
    def sync(self):
        pass

    @inline(.always)
    def sum_arr[K: Int, W: Int](self, vals: Array[SIMD[DType.float32, W], K]) -> Array[SIMD[DType.float32, W], K]:
        return vals.copy()

    @inline(.always)
    def warp_add[K: Int, W: Int](self, dst: ScratchPtr[Self.ADDR], seg: Int, vals: Array[SIMD[DType.float32, W], K]):
        self.atomic_add[K, W](dst, seg, vals)

    @inline(.always)
    def atomic_add[K: Int, W: Int](self, dst: ScratchPtr[Self.ADDR], idx: Int, vals: Array[SIMD[DType.float32, W], K]):
        comptime for m in range(K):
            lstore[W](dst, idx * K + m, lload[W](dst, idx * K + m) + vals[m])


@inline(.always)
def warp_sum(v_in: Float32) -> Float32:
    comptime assert WARP_SIZE == 32
    var v = v_in
    v += warp.shuffle_down(v, UInt32(16))
    v += warp.shuffle_down(v, UInt32(8))
    v += warp.shuffle_down(v, UInt32(4))
    v += warp.shuffle_down(v, UInt32(2))
    v += warp.shuffle_down(v, UInt32(1))
    return v


@fieldwise_init
struct Block[N: Int](Team):
    comptime SIZE: Int = Self.N
    comptime ADDR: AddressSpace = AddressSpace.SHARED
    comptime NWARPS: Int = Self.N // 32
    comptime WARP: Int = 32
    var red: ScratchPtr[AddressSpace.SHARED]

    @inline(.always)
    def rank(self) -> Int:
        return thread_idx.x

    @inline(.always)
    def warp_id(self) -> Int:
        return thread_idx.x >> 5

    @inline(.always)
    def lane_id(self) -> Int:
        return thread_idx.x & 31

    @inline(.always)
    def sync(self):
        barrier()

    @inline(.always)
    def sum_arr[K: Int, W: Int](self, vals: Array[SIMD[DType.float32, W], K]) -> Array[SIMD[DType.float32, W], K]:
        comptime assert Self.N == 256 and WARP_SIZE == 32 and W == 1
        var lane = thread_idx.x & 31
        var w = thread_idx.x >> 5
        comptime for m in range(K):
            var s = warp_sum(rebind[Float32](vals[m]))
            if lane == 0:
                self.red[unsafe_offset=w * K + m] = s
        barrier()
        if w == 0:
            comptime for m in range(K):
                var v = self.red[unsafe_offset=lane * K + m] if lane < 8 else Float32(0.0)
                v += warp.shuffle_down(v, UInt32(4))
                v += warp.shuffle_down(v, UInt32(2))
                v += warp.shuffle_down(v, UInt32(1))
                if lane == 0:
                    self.red[unsafe_offset=m] = v
        barrier()
        var out = Array[SIMD[DType.float32, W], K](fill=SIMD[DType.float32, W](0.0))
        comptime for m in range(K):
            out[m] = rebind[SIMD[DType.float32, W]](self.red[unsafe_offset=m])
        return out^

    @inline(.always)
    def warp_add[K: Int, W: Int](self, dst: ScratchPtr[Self.ADDR], seg: Int, vals: Array[SIMD[DType.float32, W], K]):
        comptime assert W == 1
        var lane = thread_idx.x & 31
        comptime for m in range(K):
            var s = warp_sum(rebind[Float32](vals[m]))
            if lane == 0:
                _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](dst.unsafe_offset(seg * K + m), s)

    @inline(.always)
    def atomic_add[K: Int, W: Int](self, dst: ScratchPtr[Self.ADDR], idx: Int, vals: Array[SIMD[DType.float32, W], K]):
        comptime assert W == 1
        comptime for m in range(K):
            _ = Atomic[Float32, scope="block"].fetch_add[ordering=Ordering.RELAXED](dst.unsafe_offset(idx * K + m), rebind[Float32](vals[m]))
