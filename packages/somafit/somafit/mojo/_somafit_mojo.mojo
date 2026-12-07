"""CPython extension (`somafit._somafit_mojo`): unified GPU runtime (NVIDIA & Apple), CPU runtime and Python bindings."""

from max.gpu.host import DeviceBuffer, DeviceContext, DeviceEvent, DeviceStream, HostBuffer
from max.runtime.asyncrt import parallelism_level
from std.math import ceildiv
from std.memory import unsafe_memcpy
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder

from drivers import (
    cpu_worker_scratch_floats,
    fit_chunk_cpu,
    fr_gn_kernel,
    fr_out_kernel,
    fr_refit_kernel,
    fr_skel_kernel,
    fr_target_kernel,
    mano_pose_kernel,
    pose_mano_cpu,
    test_kabsch_svd3_cpu,
    test_kabsch_svd3_kernel,
    test_mat3_to_rotvec_cpu,
    test_mat3_to_rotvec_kernel,
)
from identity import CPU_RBF_PER_JOINT, prepare_identity_cpu
from math3d import (
    HAND_PARENTS,
    KEPT_VERTS,
    LBS_K,
    MANO_JOINTS,
    MANO_OUT_JOINTS,
    MANO_POSE_FEATURES,
    MANO_ROT_FLOATS,
    MANO_VERTS,
    MID_VERTS,
    NPAIR_MAX,
    NUM_BETAS,
    NUM_JOINTS,
    RBF_MAX_N,
    REFIT_K,
    REFIT_LEVELS,
    REFIT_LEVEL_JOINTS,
    XLO_VERTS,
    F32Ptr,
    ImmF32Ptr,
    parent_id,
)
from slots import (
    ARENA_SLOTS,
    CPU_ID_SLOTS,
    NUM_ARENA_SLOTS,
    NUM_CPU_ID_SLOTS,
    NUM_ID_OUT_SLOTS,
    OUT_WIDTH,
    ArenaSlot,
    ArenaTable,
    HostBuffers,
    TableCounts,
    TableSet,
    count_of,
    counts_from_py,
    plan_arena,
)

comptime APPLE_GPU: Bool = DeviceContext.target.is_apple_gpu()
comptime CHUNK_FRAMES: Int = 256
comptime NUM_WORKERS: Int = 3
comptime CPU_LANES: Array[Int, 3] = [16, 8, 1]


def gpu_count() raises -> Int:
    return DeviceContext.number_of_devices(api=String(DeviceContext.default_device_info.api))


def open_gpu() raises -> DeviceContext:
    if gpu_count() == 0:
        raise Error(t"somafit: device='gpu' needs a GPU ({DeviceContext.default_device_info.api}), and this process sees none")
    return DeviceContext()


@inline(.always)
def _if32(ptrs: PythonObject, i: Int) raises -> ImmF32Ptr:
    return ImmF32Ptr(unsafe_from_address=Int(py=ptrs[i]))


@inline(.always)
def _mf32(ptrs: PythonObject, i: Int) raises -> F32Ptr:
    return F32Ptr(unsafe_from_address=Int(py=ptrs[i]))


struct PinnedBlock(Movable, Writable):
    var buffer: HostBuffer[DType.float32]
    var floats: Int

    def __init__(out self, ctx: DeviceContext, floats: Int) raises:
        self.buffer = ctx.enqueue_create_host_buffer[DType.float32](floats)
        ctx.synchronize()
        self.floats = floats

    def write_to(self, mut w: Some[Writer]):
        w.write("PinnedBlock(", self.floats, ")")

    def write_repr_to(self, mut w: Some[Writer]):
        self.write_to(w)

    def address(self) -> Int:
        return Int(self.buffer.unsafe_ptr())


struct SomafitGpuRuntime(Movable, Writable):
    """One GPU fitter (NVIDIA or Apple): CPU identity overlapped with input H2D, chunked multi-stream frame kernels on NVIDIA."""

    var ctx: DeviceContext
    var copy: DeviceContext
    var workers: List[DeviceStream]
    var id_done: DeviceEvent
    var ready: DeviceEvent
    var finished: List[DeviceEvent]
    var arena: DeviceBuffer[DType.float32]
    var id_stage: HostBuffer[DType.float32]
    var id_floats: Int
    var table: ArenaTable
    var slots: List[ArenaSlot]
    var host: HostBuffers
    var counts: TableCounts
    var cpu: DeviceContext.CPU
    var rbf_ws: List[Float32]
    var cap: Int
    var staging: HostBuffer[DType.float32]
    var rots: DeviceBuffer[DType.float32]
    var wrist: DeviceBuffer[DType.float32]
    var target: DeviceBuffer[DType.float32]
    var rl: DeviceBuffer[DType.float32]
    var root: DeviceBuffer[DType.float32]
    var err: DeviceBuffer[DType.float32]
    var out: DeviceBuffer[DType.float32]
    var failure: String
    var retained: List[DeviceBuffer[DType.float32]]
    var fault_chunk: Int
    var fault_drain: Bool

    def __init__(out self, slots: PythonObject, owners: PythonObject, counts: PythonObject) raises:
        self.ctx = open_gpu()
        self.copy = DeviceContext()
        self.host = HostBuffers(slots, owners)
        self.counts = counts_from_py(counts)
        self.workers = List[DeviceStream]()
        self.finished = List[DeviceEvent]()
        for _ in range(NUM_WORKERS):
            self.workers.append(self.ctx.create_stream())
            self.finished.append(self.ctx.create_event())
        self.id_done = self.ctx.create_event()
        self.ready = self.ctx.create_event()
        self.cpu = DeviceContext.cpu()
        self.rbf_ws = List[Float32](length=NUM_JOINTS * CPU_RBF_PER_JOINT, fill=0.0)
        var hosts = List[Int]()
        var sizes = List[Int]()
        for k in range(NUM_ARENA_SLOTS):
            hosts.append(Int(self.host.addrs[k]))
            sizes.append(Int(py=slots[k][1]))
        var planned = plan_arena(hosts, sizes)
        self.slots = planned[0].copy()
        self.arena = self.ctx.enqueue_create_buffer[DType.float32](planned[1])
        self.id_floats = self.slots[NUM_ID_OUT_SLOTS].start
        self.id_stage = self.ctx.enqueue_create_host_buffer[DType.float32](self.id_floats)
        self.table = ArenaTable()
        var base = Int(self.arena.unsafe_ptr())
        for k in range(NUM_ARENA_SLOTS):
            var s = self.slots[k]
            self.table[k] = UInt64(s.start) if APPLE_GPU else UInt64(base + s.start * 4)
        self.cap = 0
        self.staging = self.ctx.enqueue_create_host_buffer[DType.float32](4)
        self.rots = self.copy.enqueue_create_buffer[DType.float32](4)
        self.wrist = self.copy.enqueue_create_buffer[DType.float32](4)
        self.target = self.ctx.enqueue_create_buffer[DType.float32](4)
        self.rl = self.ctx.enqueue_create_buffer[DType.float32](4)
        self.root = self.ctx.enqueue_create_buffer[DType.float32](4)
        self.err = self.ctx.enqueue_create_buffer[DType.float32](4)
        self.out = self.ctx.enqueue_create_buffer[DType.float32](4)
        self.failure = String()
        self.retained = List[DeviceBuffer[DType.float32]]()
        self.fault_chunk = -1
        self.fault_drain = False
        var uploads = List[DeviceBuffer[DType.uint8]]()
        for k in range(NUM_ARENA_SLOTS):
            var s = self.slots[k]
            if s.copy_bytes > 0:
                uploads.append(self.arena.create_sub_buffer[DType.uint8](s.start * 4, s.copy_bytes))
                self.ctx.enqueue_copy(uploads[len(uploads) - 1], ImmPointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=s.host))
        self.ctx.synchronize()
        self.copy.synchronize()
        _ = uploads^

    def write_to(self, mut w: Some[Writer]):
        w.write("SomafitGpuRuntime(", self.ctx.name(), ")")

    def write_repr_to(self, mut w: Some[Writer]):
        self.write_to(w)

    def check_usable(self) raises:
        if self.failure:
            raise Error(self.failure)

    def ensure_capacity(mut self, n: Int) raises:
        if n <= self.cap:
            return
        var cap = max(n, 2 * self.cap, CHUNK_FRAMES)
        self.staging = self.ctx.enqueue_create_host_buffer[DType.float32](cap * (MANO_ROT_FLOATS + 3))
        self.rots = self.copy.enqueue_create_buffer[DType.float32](cap * MANO_ROT_FLOATS)
        self.wrist = self.copy.enqueue_create_buffer[DType.float32](cap * 3)
        self.target = self.ctx.enqueue_create_buffer[DType.float32](cap * MID_VERTS * 3)
        self.rl = self.ctx.enqueue_create_buffer[DType.float32](cap * NUM_JOINTS * 9)
        self.root = self.ctx.enqueue_create_buffer[DType.float32](cap * 3)
        self.err = self.ctx.enqueue_create_buffer[DType.float32](cap)
        self.out = self.ctx.enqueue_create_buffer[DType.float32](cap * OUT_WIDTH)
        self.ctx.synchronize()
        self.copy.synchronize()
        self.cap = cap

    def _identity(mut self, mut views: List[DeviceBuffer[DType.float32]]) raises:
        prepare_identity_cpu(self.cpu, F32Ptr(unsafe_from_address=Int(self.rbf_ws.unsafe_ptr())), self.host, self.counts)
        var dst = self.id_stage.unsafe_ptr()
        for k in range(NUM_ID_OUT_SLOTS):
            var s = self.slots[k]
            if s.floats > 0:
                unsafe_memcpy(dest=dst.unsafe_offset(s.start), src=ImmF32Ptr(unsafe_from_address=s.host), count=s.floats)
        views.append(self.arena.create_sub_buffer[DType.float32](0, self.id_floats))
        self.ctx.enqueue_copy(views[len(views) - 1], dst)
        self.ctx.stream().record_event(self.id_done)

    def _drain(self) raises:
        if self.fault_drain:
            raise Error("somafit: injected drain fault")
        self.ctx.synchronize()
        self.copy.synchronize()
        for w in range(NUM_WORKERS):
            self.workers[w].synchronize()

    def fit(mut self, n: Int, rots: ImmF32Ptr, wrist: ImmF32Ptr, dst: F32Ptr) raises:
        self.check_usable()
        self.ensure_capacity(n)
        var views = List[DeviceBuffer[DType.float32]]()
        try:
            self._submit(n, rots, wrist, dst, views)
            self.ctx.synchronize()
        except e:
            var failure = String(e)
            self.fault_chunk = -1
            try:
                self._drain()
            except drain_err:
                self.failure = String(
                    t"somafit: this GPU runtime is unusable: a fit failed ({failure}) and its queued work could not be drained ({drain_err})"
                )
                self.retained = views^
            raise Error(failure)
        _ = views^

    def _submit(mut self, n: Int, rots: ImmF32Ptr, wrist: ImmF32Ptr, dst: F32Ptr, mut views: List[DeviceBuffer[DType.float32]]) raises:
        var stage = self.staging.unsafe_ptr()
        var n_rots = n * MANO_ROT_FLOATS
        unsafe_memcpy(dest=stage, src=rots, count=n_rots)
        unsafe_memcpy(dest=stage.unsafe_offset(n_rots), src=wrist, count=3 * n)
        views.append(self.rots.create_sub_buffer[DType.float32](0, n_rots))
        self.copy.enqueue_copy(views[len(views) - 1], stage)
        views.append(self.wrist.create_sub_buffer[DType.float32](0, 3 * n))
        self.copy.enqueue_copy(views[len(views) - 1], stage.unsafe_offset(n_rots))
        self.copy.stream().record_event(self.ready)
        self._identity(views)
        var chunk_frames = n if APPLE_GPU else CHUNK_FRAMES
        var chunk = 0
        for c0 in range(0, n, chunk_frames):
            var m = min(chunk_frames, n - c0)
            var worker = self.workers[chunk % NUM_WORKERS]
            worker.enqueue_wait_for(self.ready)
            worker.enqueue_wait_for(self.id_done)
            var r_v = self.rots.create_sub_buffer[DType.float32](c0 * MANO_ROT_FLOATS, m * MANO_ROT_FLOATS)
            var w_v = self.wrist.create_sub_buffer[DType.float32](c0 * 3, m * 3)
            var t_v = self.target.create_sub_buffer[DType.float32](c0 * MID_VERTS * 3, m * MID_VERTS * 3)
            var rl_v = self.rl.create_sub_buffer[DType.float32](c0 * NUM_JOINTS * 9, m * NUM_JOINTS * 9)
            var rt_v = self.root.create_sub_buffer[DType.float32](c0 * 3, m * 3)
            var e_v = self.err.create_sub_buffer[DType.float32](c0, m)
            worker.enqueue_function(
                self.ctx.compile_function[fr_target_kernel](),
                r_v,
                w_v,
                t_v,
                self.out,
                self.arena,
                self.table,
                self.counts,
                Int32(n),
                Int32(c0),
                grid_dim=m,
                block_dim=256,
            )
            worker.enqueue_function(
                self.ctx.compile_function[fr_skel_kernel](), t_v, rl_v, rt_v, self.arena, self.table, self.counts, grid_dim=m, block_dim=256
            )
            worker.enqueue_function(
                self.ctx.compile_function[fr_refit_kernel](), t_v, rl_v, rt_v, self.arena, self.table, self.counts, grid_dim=m, block_dim=256
            )
            worker.enqueue_function(
                self.ctx.compile_function[fr_gn_kernel](), t_v, rl_v, rt_v, e_v, self.arena, self.table, self.counts, grid_dim=m, block_dim=256
            )
            worker.enqueue_function(
                self.ctx.compile_function[fr_out_kernel](),
                rl_v,
                rt_v,
                w_v,
                e_v,
                self.out,
                self.arena,
                self.table,
                self.counts,
                Int32(n),
                Int32(c0),
                grid_dim=m,
                block_dim=128,
            )
            views.append(r_v^)
            views.append(w_v^)
            views.append(t_v^)
            views.append(rl_v^)
            views.append(rt_v^)
            views.append(e_v^)
            worker.record_event(self.finished[chunk % NUM_WORKERS])
            if chunk == self.fault_chunk:
                raise Error(t"somafit: injected submission fault after chunk {chunk}")
            chunk += 1
        var main = self.ctx.stream()
        for w in range(min(chunk, NUM_WORKERS)):
            main.enqueue_wait_for(self.finished[w])
        views.append(self.out.create_sub_buffer[DType.float32](0, n * OUT_WIDTH))
        self.ctx.enqueue_copy(dst, views[len(views) - 1])

    def pose_mano(mut self, n: Int, rots: ImmF32Ptr, wrist: ImmF32Ptr, verts: F32Ptr, joints: F32Ptr) raises:
        self.check_usable()
        var views = List[DeviceBuffer[DType.float32]]()
        self._identity(views)
        var rd = self.ctx.enqueue_create_buffer[DType.float32](n * MANO_ROT_FLOATS)
        var wd = self.ctx.enqueue_create_buffer[DType.float32](n * 3)
        var vd = self.ctx.enqueue_create_buffer[DType.float32](n * MANO_VERTS * 3)
        var jd = self.ctx.enqueue_create_buffer[DType.float32](n * MANO_OUT_JOINTS * 3)
        self.ctx.enqueue_copy(rd, rots)
        self.ctx.enqueue_copy(wd, wrist)
        self.ctx.enqueue_function(
            self.ctx.compile_function[mano_pose_kernel](), rd, wd, vd, jd, self.arena, self.table, self.counts, grid_dim=n, block_dim=256
        )
        self.ctx.enqueue_copy(verts, vd)
        self.ctx.enqueue_copy(joints, jd)
        self.ctx.synchronize()
        _ = views^
        _ = rd^
        _ = wd^
        _ = vd^
        _ = jd^


struct SomafitCpuRuntime(Movable, Writable):
    var ctx: DeviceContext.CPU
    var n_threads: Int
    var lanes: Int
    var host: HostBuffers
    var counts: TableCounts
    var table: TableSet
    var rbf_ws: List[Float32]
    var worker_ws: List[Float32]

    def __init__(out self, slots: PythonObject, owners: PythonObject, counts: PythonObject, lanes: Int) raises:
        self.ctx = DeviceContext.cpu()
        self.n_threads = parallelism_level(self.ctx)
        self.lanes = 0
        self.host = HostBuffers(slots, owners)
        self.counts = counts_from_py(counts)
        self.table = self.host.frame_table(self.counts)
        self.rbf_ws = List[Float32](length=NUM_JOINTS * CPU_RBF_PER_JOINT, fill=0.0)
        self.worker_ws = List[Float32]()
        self.set_lanes(lanes)

    def write_to(self, mut w: Some[Writer]):
        w.write("SomafitCpuRuntime(threads=", self.n_threads, ", lanes=", self.lanes, ")")

    def write_repr_to(self, mut w: Some[Writer]):
        self.write_to(w)

    def set_lanes(mut self, lanes: Int) raises:
        comptime for i in range(len(CPU_LANES)):
            comptime W = CPU_LANES[i]
            if lanes == W:
                self.lanes = lanes
                return
        raise Error(t"somafit: CPU lanes must be one of 16, 8, 1, got {lanes}")

    def ensure_ws(mut self, needed: Int) -> F32Ptr:
        if len(self.worker_ws) < needed:
            self.worker_ws = List[Float32](length=needed, fill=0.0)
        return F32Ptr(unsafe_from_address=Int(self.worker_ws.unsafe_ptr()))


def create_cpu_runtime_py(s: PythonObject, o: PythonObject, c: PythonObject, l: PythonObject) raises -> PythonObject:
    return PythonObject(alloc=SomafitCpuRuntime(s, o, c, Int(py=l)))


def set_cpu_lanes_py(rt: PythonObject, l: PythonObject) raises -> PythonObject:
    rt.downcast_value_ptr[SomafitCpuRuntime]()[].set_lanes(Int(py=l))
    return Python.none()


def cpu_lanes_py(rt: PythonObject) raises -> PythonObject:
    return PythonObject(rt.downcast_value_ptr[SomafitCpuRuntime]()[].lanes)


def prepare_identity_cpu_py(rt_obj: PythonObject) raises -> PythonObject:
    var rt = rt_obj.downcast_value_ptr[SomafitCpuRuntime]()
    var ws = F32Ptr(unsafe_from_address=Int(rt[].rbf_ws.unsafe_ptr()))
    with GILReleased(Python()):
        prepare_identity_cpu(rt[].ctx, ws, rt[].host, rt[].counts)
    return Python.none()


def pose_mano_cpu_py(rt_obj: PythonObject, n_obj: PythonObject, ptrs: PythonObject) raises -> PythonObject:
    var rt = rt_obj.downcast_value_ptr[SomafitCpuRuntime]()
    var n = Int(py=n_obj)
    var r = _if32(ptrs, 0)
    var w = _if32(ptrs, 1)
    var v = _mf32(ptrs, 2)
    var j = _mf32(ptrs, 3)
    with GILReleased(Python()):
        pose_mano_cpu[16](rt[].ctx, rt[].n_threads, rt[].table, n, r, w, v, j)
    return Python.none()


def fit_chunk_cpu_py(rt_obj: PythonObject, n_obj: PythonObject, ptrs: PythonObject) raises -> PythonObject:
    var rt = rt_obj.downcast_value_ptr[SomafitCpuRuntime]()
    var n = Int(py=n_obj)
    var r = _if32(ptrs, 0)
    var w = _if32(ptrs, 1)
    var o = _mf32(ptrs, 2)
    var needed = 0
    comptime for i in range(len(CPU_LANES)):
        comptime W = CPU_LANES[i]
        if rt[].lanes == W:
            needed = min(ceildiv(n, W), rt[].n_threads) * cpu_worker_scratch_floats[W](count_of["chol_nblocks"](rt[].counts))
    var ws = rt[].ensure_ws(needed)
    with GILReleased(Python()):
        comptime for i in range(len(CPU_LANES)):
            comptime W = CPU_LANES[i]
            if rt[].lanes == W:
                fit_chunk_cpu[W](rt[].ctx, rt[].n_threads, ws, rt[].table, n, r, w, o)
    return Python.none()


def create_gpu_runtime_py(s: PythonObject, o: PythonObject, c: PythonObject) raises -> PythonObject:
    return PythonObject(alloc=SomafitGpuRuntime(s, o, c))


def fit_gpu_py(rt_obj: PythonObject, n_obj: PythonObject, ptrs: PythonObject) raises -> PythonObject:
    var rt = rt_obj.downcast_value_ptr[SomafitGpuRuntime]()
    var n = Int(py=n_obj)
    var r = _if32(ptrs, 0)
    var w = _if32(ptrs, 1)
    var dst = _mf32(ptrs, 2)
    var failure = String()
    with GILReleased(Python()):
        try:
            rt[].fit(n, r, w, dst)
        except e:
            failure = String(e)
    if failure:
        raise Error(failure)
    return Python.none()


def pose_mano_gpu_py(rt_obj: PythonObject, n_obj: PythonObject, ptrs: PythonObject) raises -> PythonObject:
    rt_obj.downcast_value_ptr[SomafitGpuRuntime]()[].pose_mano(Int(py=n_obj), _if32(ptrs, 0), _if32(ptrs, 1), _mf32(ptrs, 2), _mf32(ptrs, 3))
    return Python.none()


def pinned_block_py(rt_obj: PythonObject, floats: PythonObject) raises -> PythonObject:
    var rt = rt_obj.downcast_value_ptr[SomafitGpuRuntime]()
    rt[].check_usable()
    return PythonObject(alloc=PinnedBlock(rt[].ctx, Int(py=floats)))


def block_address_py(b: PythonObject) raises -> PythonObject:
    return PythonObject(b.downcast_value_ptr[PinnedBlock]()[].address())


def gpu_runtime_usable_py(rt_obj: PythonObject) raises -> PythonObject:
    return PythonObject(not rt_obj.downcast_value_ptr[SomafitGpuRuntime]()[].failure)


def inject_gpu_fault_py(rt_obj: PythonObject, c: PythonObject, d: PythonObject) raises -> PythonObject:
    var rt = rt_obj.downcast_value_ptr[SomafitGpuRuntime]()
    rt[].fault_chunk = Int(py=c)
    rt[].fault_drain = Bool(py=d)
    return Python.none()


def gpu_count_py() raises -> PythonObject:
    return PythonObject(gpu_count())


def host_slots_py() raises -> PythonObject:
    var out = Python.list()
    comptime for k in range(NUM_ARENA_SLOTS):
        comptime s = ARENA_SLOTS[k]
        out.append(PythonObject(s))
    comptime for k in range(NUM_CPU_ID_SLOTS):
        comptime s = CPU_ID_SLOTS[k]
        out.append(PythonObject(s))
    return out


def arena_slots_py() raises -> PythonObject:
    var out = Python.list()
    comptime for k in range(NUM_ARENA_SLOTS):
        comptime s = ARENA_SLOTS[k]
        out.append(PythonObject(s))
    return out


def plan_arena_py(slots: PythonObject) raises -> PythonObject:
    var hosts = List[Int]()
    var sizes = List[Int]()
    for k in range(len(slots)):
        hosts.append(Int(py=slots[k][0]))
        sizes.append(Int(py=slots[k][1]))
    var p = plan_arena(hosts, sizes)
    var out = Python.list()
    for s in p[0]:
        out.append(Python.tuple(s.start, s.floats, s.copy_bytes))
    return Python.tuple(out, p[1])


def compiled_dims_py() raises -> PythonObject:
    var d = Python.dict()
    d["num_joints"] = NUM_JOINTS
    d["mid_verts"] = MID_VERTS
    d["xlo_verts"] = XLO_VERTS
    d["kept_verts"] = KEPT_VERTS
    d["mano_verts"] = MANO_VERTS
    d["mano_joints"] = MANO_JOINTS
    d["mano_pose_features"] = MANO_POSE_FEATURES
    d["num_betas"] = NUM_BETAS
    d["lbs_k"] = LBS_K
    d["refit_k"] = REFIT_K
    d["refit_levels"] = REFIT_LEVELS
    d["refit_level_joints"] = REFIT_LEVEL_JOINTS
    d["rbf_max_n"] = RBF_MAX_N
    d["npair_max"] = NPAIR_MAX
    d["out_width"] = OUT_WIDTH
    return d


def hand_parents_py() raises -> PythonObject:
    var out = Python.list()
    comptime for j in range(NUM_JOINTS):
        comptime p = HAND_PARENTS[j]
        comptime assert parent_id(j) == p
        out.append(p)
    return out


def test_kabsch_svd3_py(h_a: PythonObject, r_a: PythonObject, n_o: PythonObject) raises -> PythonObject:
    var n = Int(py=n_o)
    var ctx = open_gpu()
    var h = ctx.enqueue_create_buffer[DType.float32](n * 9)
    var r = ctx.enqueue_create_buffer[DType.float32](n * 9)
    ctx.enqueue_copy(h, ImmF32Ptr(unsafe_from_address=Int(py=h_a)))
    ctx.enqueue_function(ctx.compile_function[test_kabsch_svd3_kernel](), h, r, Int32(n), grid_dim=ceildiv(n, 256), block_dim=256)
    ctx.enqueue_copy(F32Ptr(unsafe_from_address=Int(py=r_a)), r)
    ctx.synchronize()
    _ = h^
    _ = r^
    return Python.none()


def test_mat3_to_rotvec_py(r_a: PythonObject, rv_a: PythonObject, n_o: PythonObject) raises -> PythonObject:
    var n = Int(py=n_o)
    var ctx = open_gpu()
    var r = ctx.enqueue_create_buffer[DType.float32](n * 9)
    var rv = ctx.enqueue_create_buffer[DType.float32](n * 3)
    ctx.enqueue_copy(r, ImmF32Ptr(unsafe_from_address=Int(py=r_a)))
    ctx.enqueue_function(ctx.compile_function[test_mat3_to_rotvec_kernel](), r, rv, Int32(n), grid_dim=ceildiv(n, 256), block_dim=256)
    ctx.enqueue_copy(F32Ptr(unsafe_from_address=Int(py=rv_a)), rv)
    ctx.synchronize()
    _ = r^
    _ = rv^
    return Python.none()


def test_kabsch_svd3_cpu_py(h_a: PythonObject, r_a: PythonObject, n_o: PythonObject) raises -> PythonObject:
    test_kabsch_svd3_cpu(ImmF32Ptr(unsafe_from_address=Int(py=h_a)), F32Ptr(unsafe_from_address=Int(py=r_a)), Int(py=n_o))
    return Python.none()


def test_mat3_to_rotvec_cpu_py(r_a: PythonObject, rv_a: PythonObject, n_o: PythonObject) raises -> PythonObject:
    test_mat3_to_rotvec_cpu(ImmF32Ptr(unsafe_from_address=Int(py=r_a)), F32Ptr(unsafe_from_address=Int(py=rv_a)), Int(py=n_o))
    return Python.none()


@export
def PyInit__somafit_mojo() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("_somafit_mojo")
        _ = m.add_type[SomafitCpuRuntime]("SomafitCpuRuntime")
        _ = m.add_type[SomafitGpuRuntime]("SomafitGpuRuntime")
        _ = m.add_type[PinnedBlock]("PinnedBlock")
        m.def_function[create_cpu_runtime_py]("create_cpu_runtime")
        m.def_function[set_cpu_lanes_py]("set_cpu_lanes")
        m.def_function[cpu_lanes_py]("cpu_lanes")
        m.def_function[prepare_identity_cpu_py]("prepare_identity_cpu")
        m.def_function[pose_mano_cpu_py]("pose_mano_cpu")
        m.def_function[fit_chunk_cpu_py]("fit_chunk_cpu")
        m.def_function[gpu_count_py]("gpu_count")
        m.def_function[create_gpu_runtime_py]("create_gpu_runtime")
        m.def_function[fit_gpu_py]("fit_gpu")
        m.def_function[pose_mano_gpu_py]("pose_mano_gpu")
        m.def_function[pinned_block_py]("pinned_block")
        m.def_function[block_address_py]("block_address")
        m.def_function[gpu_runtime_usable_py]("gpu_runtime_usable")
        m.def_function[inject_gpu_fault_py]("inject_gpu_fault")
        m.def_function[host_slots_py]("host_slots")
        m.def_function[arena_slots_py]("arena_slots")
        m.def_function[plan_arena_py]("plan_arena")
        m.def_function[compiled_dims_py]("compiled_dims")
        m.def_function[hand_parents_py]("hand_parents")
        m.def_function[test_kabsch_svd3_py]("test_kabsch_svd3")
        m.def_function[test_mat3_to_rotvec_py]("test_mat3_to_rotvec")
        m.def_function[test_kabsch_svd3_cpu_py]("test_kabsch_svd3_cpu")
        m.def_function[test_mat3_to_rotvec_cpu_py]("test_mat3_to_rotvec_cpu")
        return m.finalize()
    except e:
        abort(t"failed to create _somafit_mojo: {e}")
