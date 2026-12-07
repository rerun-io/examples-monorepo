"""CPython entry point for somafit's Mojo runtimes (`somafit._somafit_mojo`): the GPU runtime (`gpu_runtime.mojo`, NVIDIA
or Apple, whichever accelerator the build targets) and the SIMD CPU runtime (`fit_cpu.mojo`)."""

from max.gpu.host import DeviceContext
from max.runtime.asyncrt import parallelism_level
from std.math import ceildiv
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder

from fit_cpu import CpuFrameTables, cpu_worker_scratch_floats, fit_chunk_cpu, pose_mano_cpu, test_kabsch_svd3_cpu, test_mat3_to_rotvec_cpu
from fit_kernels import test_kabsch_svd3_kernel, test_mat3_to_rotvec_kernel
from gpu_runtime import PinnedBlock, SomafitGpuRuntime, gpu_count, open_gpu
from hand import (
    HAND_PARENTS,
    KEPT_VERTS,
    LBS_K,
    MANO_JOINTS,
    MANO_POSE_FEATURES,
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
    parent_id,
)
from identity_cpu import CPU_RBF_PER_JOINT, CpuIdentityTables, prepare_identity_cpu
from math3d import F32Ptr, ImmF32Ptr
from slots import ARENA_SLOTS, CPU_ONLY_SLOTS, NUM_ARENA_SLOTS, NUM_CPU_ONLY_SLOTS, OUT_WIDTH, HostTables, TableCounts, plan_arena


comptime CPU_LANES: Array[Int, 3] = [16, 8, 1]
"""SIMD lane widths the CPU fitter is built for (frames per lane group)."""


@inline(.always)
def _if32(ptrs: PythonObject, i: Int) raises -> ImmF32Ptr:
    return ImmF32Ptr(unsafe_from_address=Int(py=ptrs[i]))


@inline(.always)
def _mf32(ptrs: PythonObject, i: Int) raises -> F32Ptr:
    return F32Ptr(unsafe_from_address=Int(py=ptrs[i]))


struct SomafitCpuRuntime(Movable, Writable):
    """One CPU fitter: its tables bound by name once (`slots.HostTables`, with their Python owners), its SIMD lane width,
    and the scratch buffers its GIL-free calls write."""

    var ctx: DeviceContext.CPU
    var n_threads: Int
    var lanes: Int
    var host: HostTables
    var identity: CpuIdentityTables
    var frames: CpuFrameTables
    var rbf_ws: List[Float32]
    var worker_ws: List[Float32]

    def __init__(out self, slots: PythonObject, owners: PythonObject, counts: PythonObject, lanes: Int) raises:
        self.ctx = DeviceContext.cpu()
        self.n_threads = parallelism_level(self.ctx)
        self.lanes = 0
        self.host = HostTables(slots, owners)
        var c = TableCounts.from_py(counts)
        self.identity = CpuIdentityTables.from_host(self.host, c)
        self.frames = CpuFrameTables.from_host(self.host, c)
        self.rbf_ws = List[Float32](length=NUM_JOINTS * CPU_RBF_PER_JOINT, fill=0.0)
        self.worker_ws = List[Float32]()
        self.set_lanes(lanes)

    def write_to(self, mut writer: Some[Writer]):
        writer.write("SomafitCpuRuntime(threads=", self.n_threads, ", lanes=", self.lanes, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)

    def set_lanes(mut self, lanes: Int) raises:
        comptime for i in range(len(CPU_LANES)):
            comptime W = CPU_LANES[i]
            if lanes == W:
                self.lanes = lanes
                return
        raise Error(t"somafit: CPU lanes must be one of 16, 8, 1, got {lanes}")

    def ensure_worker_ws(mut self, needed: Int) -> F32Ptr:
        if len(self.worker_ws) < needed:
            self.worker_ws = List[Float32](length=needed, fill=0.0)
        return F32Ptr(unsafe_from_address=Int(self.worker_ws.unsafe_ptr()))


def create_cpu_runtime_py(slots: PythonObject, owners: PythonObject, counts: PythonObject, lanes: PythonObject) raises -> PythonObject:
    """One fitter's CPU runtime: `slots` one `(host address, bytes)` per `host_slots()` name, `owners` the Python objects
    that own those buffers (held by the runtime), `counts` the table counts by name (`slots.TableCounts`), `lanes` frames
    per SIMD lane group (16, 8 or 1)."""
    return PythonObject(alloc=SomafitCpuRuntime(slots, owners, counts, Int(py=lanes)))


def set_cpu_lanes_py(runtime: PythonObject, lanes: PythonObject) raises -> PythonObject:
    """Frames per SIMD lane group of a CPU runtime's next calls (16, 8 or 1)."""
    runtime.downcast_value_ptr[SomafitCpuRuntime]()[].set_lanes(Int(py=lanes))
    return Python.none()


def cpu_lanes_py(runtime: PythonObject) raises -> PythonObject:
    return PythonObject(runtime.downcast_value_ptr[SomafitCpuRuntime]()[].lanes)


def pose_mano_cpu_py(runtime: PythonObject, n_obj: PythonObject, ptrs: PythonObject) raises -> PythonObject:
    """Pose MANO for `n` frames on every core with the GIL released: `ptrs` = (rots, wrist, verts, joints)."""
    var rt = runtime.downcast_value_ptr[SomafitCpuRuntime]()
    var n = Int(py=n_obj)
    var rots = _if32(ptrs, 0)
    var wrist = _if32(ptrs, 1)
    var verts = _mf32(ptrs, 2)
    var joints = _mf32(ptrs, 3)
    with GILReleased(Python()):
        pose_mano_cpu[16](rt[].ctx, rt[].n_threads, rt[].frames, n, rots, wrist, verts, joints)
    return Python.none()


def prepare_identity_cpu_py(runtime: PythonObject) raises -> PythonObject:
    """The identity of the betas the fitter wrote into its `betas` buffer, with the GIL released."""
    var rt = runtime.downcast_value_ptr[SomafitCpuRuntime]()
    var rbf_ws_base = F32Ptr(unsafe_from_address=Int(rt[].rbf_ws.unsafe_ptr()))
    with GILReleased(Python()):
        prepare_identity_cpu(rt[].ctx, rbf_ws_base, rt[].identity)
    return Python.none()


def fit_chunk_cpu_py(runtime: PythonObject, n_obj: PythonObject, ptrs: PythonObject) raises -> PythonObject:
    """Fit `n` frames on every core with the GIL released: `ptrs` = (rots, wrist, out), `out` n * OUT_WIDTH floats."""
    var rt = runtime.downcast_value_ptr[SomafitCpuRuntime]()
    var n = Int(py=n_obj)
    var rots = _if32(ptrs, 0)
    var wrist = _if32(ptrs, 1)
    var out = _mf32(ptrs, 2)
    var needed = 0
    comptime for i in range(len(CPU_LANES)):
        comptime W = CPU_LANES[i]
        if rt[].lanes == W:
            needed = min(ceildiv(n, W), rt[].n_threads) * cpu_worker_scratch_floats[W](rt[].frames.chol_nblocks)
    var ws_base = rt[].ensure_worker_ws(needed)
    with GILReleased(Python()):
        comptime for i in range(len(CPU_LANES)):
            comptime W = CPU_LANES[i]
            if rt[].lanes == W:
                fit_chunk_cpu[W](rt[].ctx, rt[].n_threads, ws_base, rt[].frames, n, rots, wrist, out)
    return Python.none()


def create_gpu_runtime_py(slots: PythonObject, owners: PythonObject, counts: PythonObject) raises -> PythonObject:
    """One fitter's GPU runtime: `slots` one `(host address, bytes)` per `host_slots()` name, `owners` the Python objects
    that own those buffers (held by the runtime), `counts` the table counts by name (`slots.TableCounts`)."""
    return PythonObject(alloc=SomafitGpuRuntime(slots, owners, counts))


def fit_gpu_py(runtime: PythonObject, n_obj: PythonObject, ptrs: PythonObject) raises -> PythonObject:
    """Fit n frames on the GPU with the GIL released: `ptrs` = (betas, rots, wrist, out); `out` holds n * OUT_WIDTH floats
    of pinned memory (`pinned_block`)."""
    var rt = runtime.downcast_value_ptr[SomafitGpuRuntime]()
    var n = Int(py=n_obj)
    var betas = _if32(ptrs, 0)
    var rots = _if32(ptrs, 1)
    var wrist = _if32(ptrs, 2)
    var dst = _mf32(ptrs, 3)
    var failure = String()
    with GILReleased(Python()):
        try:
            rt[].fit(n, betas, rots, wrist, dst)
        except e:
            failure = String(e)
    if failure:
        raise Error(failure)
    return Python.none()


def pose_mano_gpu_py(runtime: PythonObject, n_obj: PythonObject, ptrs: PythonObject) raises -> PythonObject:
    """MANO posed for n frames on the GPU: `ptrs` = (betas, rots, wrist, verts, joints)."""
    var rt = runtime.downcast_value_ptr[SomafitGpuRuntime]()
    rt[].pose_mano(Int(py=n_obj), _if32(ptrs, 0), _if32(ptrs, 1), _if32(ptrs, 2), _mf32(ptrs, 3), _mf32(ptrs, 4))
    return Python.none()


def pinned_block_py(runtime: PythonObject, floats: PythonObject) raises -> PythonObject:
    """`floats` float32s of page-locked host memory, allocated through `runtime`'s context (refused by an unusable one)."""
    var rt = runtime.downcast_value_ptr[SomafitGpuRuntime]()
    rt[].check_usable()
    return PythonObject(alloc=PinnedBlock(rt[].ctx, Int(py=floats)))


def gpu_runtime_usable_py(runtime: PythonObject) raises -> PythonObject:
    """Whether the GPU runtime still takes calls (`SomafitGpuRuntime.failure`)."""
    return PythonObject(not runtime.downcast_value_ptr[SomafitGpuRuntime]()[].failure)


def inject_gpu_fault_py(runtime: PythonObject, chunk: PythonObject, drain_fails: PythonObject) raises -> PythonObject:
    """Test seam: the runtime's next fit fails after submitting chunk `chunk`, and its drain too with `drain_fails`."""
    runtime.downcast_value_ptr[SomafitGpuRuntime]()[].inject_fault(Int(py=chunk), Bool(py=drain_fails))
    return Python.none()


def block_address_py(block: PythonObject) raises -> PythonObject:
    return PythonObject(block.downcast_value_ptr[PinnedBlock]()[].address())


def gpu_count_py() raises -> PythonObject:
    """GPUs this build can drive that the process sees (`gpu_runtime.gpu_count`)."""
    return PythonObject(gpu_count())


def test_kabsch_svd3_py(h_addr: PythonObject, r_addr: PythonObject, n_obj: PythonObject) raises -> PythonObject:
    """`math3d.kabsch_svd3` of n 3x3 matrices on the GPU, numpy in and out (a test oracle)."""
    var n = Int(py=n_obj)
    var ctx = open_gpu()
    var h = ctx.enqueue_create_buffer[DType.float32](n * 9)
    var r = ctx.enqueue_create_buffer[DType.float32](n * 9)
    ctx.enqueue_copy(h, ImmF32Ptr(unsafe_from_address=Int(py=h_addr)))
    ctx.enqueue_function(ctx.compile_function[test_kabsch_svd3_kernel](), h, r, Int32(n), grid_dim=ceildiv(n, 256), block_dim=256)
    ctx.enqueue_copy(F32Ptr(unsafe_from_address=Int(py=r_addr)), r)
    ctx.synchronize()
    _ = h^
    _ = r^
    return Python.none()


def test_mat3_to_rotvec_py(r_addr: PythonObject, rv_addr: PythonObject, n_obj: PythonObject) raises -> PythonObject:
    """`math3d.mat3_to_rotvec` of n rotation matrices on the GPU, numpy in and out (a test oracle)."""
    var n = Int(py=n_obj)
    var ctx = open_gpu()
    var r = ctx.enqueue_create_buffer[DType.float32](n * 9)
    var rv = ctx.enqueue_create_buffer[DType.float32](n * 3)
    ctx.enqueue_copy(r, ImmF32Ptr(unsafe_from_address=Int(py=r_addr)))
    ctx.enqueue_function(ctx.compile_function[test_mat3_to_rotvec_kernel](), r, rv, Int32(n), grid_dim=ceildiv(n, 256), block_dim=256)
    ctx.enqueue_copy(F32Ptr(unsafe_from_address=Int(py=rv_addr)), rv)
    ctx.synchronize()
    _ = r^
    _ = rv^
    return Python.none()


def test_kabsch_svd3_cpu_py(h_addr: PythonObject, r_addr: PythonObject, n_obj: PythonObject) raises -> PythonObject:
    test_kabsch_svd3_cpu(
        ImmF32Ptr(unsafe_from_address=Int(py=h_addr)),
        F32Ptr(unsafe_from_address=Int(py=r_addr)),
        Int(py=n_obj),
    )
    return Python.none()


def test_mat3_to_rotvec_cpu_py(r_addr: PythonObject, rv_addr: PythonObject, n_obj: PythonObject) raises -> PythonObject:
    test_mat3_to_rotvec_cpu(
        ImmF32Ptr(unsafe_from_address=Int(py=r_addr)),
        F32Ptr(unsafe_from_address=Int(py=rv_addr)),
        Int(py=n_obj),
    )
    return Python.none()


def host_slots_py() raises -> PythonObject:
    """`slots.HOST_SLOTS`: the names of the host buffers the runtimes take, in order (the first `len(arena_slots())` are
    the GPU arena's slots)."""
    var names = Python.list()
    comptime for k in range(NUM_ARENA_SLOTS):
        comptime name = ARENA_SLOTS[k]
        names.append(PythonObject(name))
    comptime for k in range(NUM_CPU_ONLY_SLOTS):
        comptime name = CPU_ONLY_SLOTS[k]
        names.append(PythonObject(name))
    return names


def arena_slots_py() raises -> PythonObject:
    """`slots.ARENA_SLOTS`: the names of the GPU arena's slots, in order."""
    var names = Python.list()
    comptime for k in range(NUM_ARENA_SLOTS):
        comptime name = ARENA_SLOTS[k]
        names.append(PythonObject(name))
    return names


def plan_arena_py(slots: PythonObject, identity_on_gpu: PythonObject) raises -> PythonObject:
    """`slots.plan_arena` of `(host address, bytes)` descriptors: `(slots, total floats)`, a slot as `(start float, floats,
    copy bytes)`. What the GPU runtime lays out and uploads, without a device (for tests)."""
    var hosts = List[Int]()
    var sizes = List[Int]()
    for k in range(len(slots)):
        hosts.append(Int(py=slots[k][0]))
        sizes.append(Int(py=slots[k][1]))
    var plan = plan_arena(hosts, sizes, Bool(py=identity_on_gpu))
    var planned = Python.list()
    for s in plan.slots:
        planned.append(Python.tuple(s.start, s.floats, s.copy_bytes))
    return Python.tuple(planned, plan.total_floats)


def compiled_dims_py() raises -> PythonObject:
    """The dimensions and capacities the kernels are compiled for, by name (`somafit._static_tables.CompiledDims`): the
    tables Python hands over must fit them."""
    var dims = Python.dict()
    dims["num_joints"] = NUM_JOINTS
    dims["mid_verts"] = MID_VERTS
    dims["xlo_verts"] = XLO_VERTS
    dims["kept_verts"] = KEPT_VERTS
    dims["mano_verts"] = MANO_VERTS
    dims["mano_joints"] = MANO_JOINTS
    dims["mano_pose_features"] = MANO_POSE_FEATURES
    dims["num_betas"] = NUM_BETAS
    dims["lbs_k"] = LBS_K
    dims["refit_k"] = REFIT_K
    dims["refit_levels"] = REFIT_LEVELS
    dims["refit_level_joints"] = REFIT_LEVEL_JOINTS
    dims["rbf_max_n"] = RBF_MAX_N
    dims["npair_max"] = NPAIR_MAX
    dims["out_width"] = OUT_WIDTH
    return dims


def hand_parents_py() raises -> PythonObject:
    """`math3d.HAND_PARENTS`, the joint tree the kernels hold (`parent_id`), for the tables to check SOMA-X's against."""
    var parents = Python.list()
    comptime for j in range(NUM_JOINTS):
        comptime p = HAND_PARENTS[j]
        comptime assert parent_id(j) == p, "parent_id walks HAND_PARENTS"
        parents.append(p)
    return parents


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
