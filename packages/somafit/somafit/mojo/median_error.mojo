"""Phase 7, single-source for CPU and GPU (`[W: Int, T: Team]`, as `phases.mojo`): the fit error, the exact median vertex
distance over the kept vertices (a 4-pass 8-bit radix select on the GPU, a quickselect per lane on the CPU)."""

from max.gpu.sync import barrier
from std.atomic import Atomic, Ordering
from std.memory import bitcast
from std.sys import is_gpu

from hand import KEPT_VERTS, MID_VERTS
from math3d import ImmF32Ptr, ImmI32Ptr, ImmU8Ptr, ScratchPtr, Vec3, Vec3f, load_vec3, load_xf, xf_apply4_f
from team import Team


# ---------------------------------------------------------------- Phase 7: Exact 4-pass 8-bit radix-select median


@inline(.always)
def phase_median_error[W: Int, T: Team](
    team: T,
    tgt: Pointer[Float32, _],
    rest: ImmF32Ptr,
    rest4: ImmF32Ptr,
    l8n: ImmI32Ptr,
    l8i: ImmI32Ptr,
    l8w: ImmF32Ptr,
    kept: ImmU8Ptr,
    kept_vids: ImmI32Ptr,
    s_D: ScratchPtr[T.ADDR],
    s_big: ScratchPtr[T.ADDR],
    s_hist: MutPointer[UInt32, _, address_space=T.ADDR],
    s_prefix: MutPointer[UInt32, _, address_space=T.ADDR],
    s_ints: MutPointer[Int32, _, address_space=T.ADDR],
) -> SIMD[DType.float32, W]:
    """Compute exact median per-vertex top-8 LBS error (mm) over the 2,821 kept mid vertices."""
    var tid = team.rank()
    var s_ev = s_big.unsafe_bitcast[UInt32]()

    comptime if is_gpu():
        comptime assert W == 1
        for v in range(tid, MID_VERTS, T.SIZE):
            var x4 = rest4.unsafe_offset(v * 4).unsafe_load[width=4]()
            var x = x4[0]
            var y = x4[1]
            var z = x4[2]
            var rec = Vec3f.zero()
            var n8 = Int(l8n[unsafe_offset=v])
            for s in range(n8):
                var wt = l8w[unsafe_offset=s * MID_VERTS + v]
                var bi = Int(l8i[unsafe_offset=s * MID_VERTS + v])
                rec = rec + xf_apply4_f(s_D, bi, x, y, z) * wt
            var err = (load_vec3[1](tgt, v) - rec).norm()
            s_ev[unsafe_offset=v] = bitcast[.uint32](err) if kept[unsafe_offset=v] != 0 else UInt32(0xFFFFFFFF)
        if tid == 0:
            s_prefix[unsafe_offset=0] = UInt32(0)
            s_ints[unsafe_offset=1] = Int32(KEPT_VERTS // 2)
        barrier()

        for pass_idx in range(4):
            var shift = UInt32(24 - pass_idx * 8)
            var prefix_mask: UInt32 = UInt32(0) if pass_idx == 0 else ~((UInt32(1) << (shift + UInt32(8))) - UInt32(1))
            var cur_prefix = s_prefix[unsafe_offset=0]
            s_hist[unsafe_offset=tid] = UInt32(0)
            barrier()

            for v in range(tid, MID_VERTS, 256):
                var val = s_ev[unsafe_offset=v]
                if val != UInt32(0xFFFFFFFF) and (val & prefix_mask) == cur_prefix:
                    var bucket = Int((val >> shift) & UInt32(0xFF))
                    _ = Atomic[UInt32, scope="block"].fetch_add[ordering=Ordering.RELAXED](
                        s_hist.unsafe_offset(bucket), UInt32(1)
                    )
            barrier()

            if tid == 0:
                var rem = Int(s_ints[unsafe_offset=1])
                var acc: Int = 0
                var chosen: UInt32 = 0
                for bkt in range(256):
                    var c = Int(s_hist[unsafe_offset=bkt])
                    if acc + c > rem:
                        chosen = UInt32(bkt)
                        s_ints[unsafe_offset=1] = Int32(rem - acc)
                        break
                    acc += c
                s_prefix[unsafe_offset=0] = cur_prefix | (chosen << shift)
            barrier()

        return SIMD[DType.float32, W](bitcast[.float32](s_prefix[unsafe_offset=0]) * 1000.0)
    else:
        for i in range(KEPT_VERTS):
            var v = Int(kept_vids[unsafe_offset=i])
            var bx = rest[unsafe_offset=v * 3 + 0]
            var by = rest[unsafe_offset=v * 3 + 1]
            var bz = rest[unsafe_offset=v * 3 + 2]
            var rec = Vec3[W].zero()
            var n8 = Int(l8n[unsafe_offset=v])
            for s in range(n8):
                var wt = l8w[unsafe_offset=s * MID_VERTS + v]
                var bi = Int(l8i[unsafe_offset=s * MID_VERTS + v])
                rec = rec + load_xf[W](s_D, bi).transform_scalar(bx, by, bz).scale(wt)
            var err = (load_vec3[W](tgt, v) - rec).norm()
            var bits = bitcast[DType.uint32, W](err)
            comptime if W == 1:
                s_ev[unsafe_offset=i] = bits[0]
            else:
                s_ev.unsafe_offset(i * W).unsafe_store(bits)

        # Bit-exact O(N) Hoare quickselect per lane on L1-resident contiguous UInt32 buffer
        var out_mm = SIMD[DType.float32, W](0.0)
        var buf = Array[UInt32, KEPT_VERTS](fill=0)
        comptime TARGET_K: Int = KEPT_VERTS // 2
        for l in range(W):
            for i in range(KEPT_VERTS):
                buf[i] = s_ev[unsafe_offset=i * W + l]
            var lo: Int = 0
            var hi: Int = KEPT_VERTS - 1
            while lo < hi:
                var mid = (lo + hi) >> 1
                if buf[mid] < buf[lo]:
                    var tmp = buf[lo]
                    buf[lo] = buf[mid]
                    buf[mid] = tmp
                if buf[hi] < buf[lo]:
                    var tmp = buf[lo]
                    buf[lo] = buf[hi]
                    buf[hi] = tmp
                if buf[hi] < buf[mid]:
                    var tmp = buf[mid]
                    buf[mid] = buf[hi]
                    buf[hi] = tmp
                var pivot = buf[mid]
                var i = lo
                var j = hi
                while True:
                    while buf[i] < pivot:
                        i += 1
                    while buf[j] > pivot:
                        j -= 1
                    if i >= j:
                        break
                    var tmp = buf[i]
                    buf[i] = buf[j]
                    buf[j] = tmp
                    i += 1
                    j -= 1
                if TARGET_K <= j:
                    hi = j
                else:
                    lo = j + 1
            out_mm[l] = bitcast[.float32](buf[TARGET_K]) * 1000.0
        return out_mm
