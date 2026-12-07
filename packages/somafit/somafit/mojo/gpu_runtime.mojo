"""somafit's GPU runtime: one source for NVIDIA and Apple GPUs.

The runtime owns every device buffer, stream and event of one fitter:

- the arena: one buffer of every fixed-size table (`slots.ARENA_SLOTS`, each slot 16-byte aligned), the static tables
  uploaded once, the identity's outputs written by the identity on every fit;
- the per-frame buffers, grown to the largest call, and a pinned staging buffer for the frames' MANO parameters;
- the streams: `ctx`'s (the identity, the wait for the workers, the copy out), `copy`'s (the uploads of the frames) and
  `NUM_WORKERS` worker streams that run the frame kernels on `CHUNK_FRAMES` frames each, so on NVIDIA the upload of a
  chunk overlaps the fit of the ones before it.

A copy runs on the stream of the context that owns its device buffer, whichever context enqueues it: `copy` owns `rots`
and `wrist`, so their uploads run on its stream. Kernels launch on a `DeviceStream` given explicitly.

The targets differ in three places (`APPLE_GPU`), each measured:

- where the identity runs: on NVIDIA its four kernels run on `ctx`'s stream; on an Apple GPU it runs on the CPU
  (`id_rbf_kernel` needs 69 KB of threadgroup memory, an Apple GPU has 32 KB) and its outputs are uploaded before the
  frame kernels;
- the chunks: an Apple GPU fits every frame in one (`CHUNK_FRAMES`);
- what the arena table holds (`slots.ArenaTable`): device addresses on NVIDIA, offsets on an Apple GPU.

Every buffer a kernel uses is held by the runtime, or by a list that lives past the `synchronize()` that ends the call: a
Metal buffer is freed at its last use in the program, not in stream order, and a kernel then reads zeros.
"""

from max.gpu.host import DeviceBuffer, DeviceContext, DeviceEvent, DeviceStream, FuncAttribute, HostBuffer
from std.memory import unsafe_memcpy
from std.python import PythonObject

from fit_kernels import fr_gn_kernel, fr_out_kernel, fr_refit_kernel, fr_skel_kernel, fr_target_kernel, mano_pose_kernel
from hand import MANO_OUT_JOINTS, MANO_ROT_FLOATS, MANO_VERTS, MID_VERTS, NUM_BETAS, NUM_JOINTS, RBF_SMEM_BYTES
from identity_cpu import CPU_RBF_PER_JOINT, CpuIdentityTables, prepare_identity_cpu
from identity_kernels import id_derive_kernel, id_mano_kernel, id_rbf_kernel, id_template_skel_kernel
from math3d import F32Ptr, ImmF32Ptr
from slots import NUM_ARENA_SLOTS, NUM_IDENTITY_OUT_SLOTS, OUT_WIDTH, ArenaSlot, ArenaTable, HostTables, TableCounts, plan_arena, slot


comptime APPLE_GPU: Bool = DeviceContext.target.is_apple_gpu()
"""This build drives an Apple GPU (else NVIDIA): the identity runs on the CPU, the frames go in one chunk, the arena table
holds offsets (`fit_kernels._arena_f32`)."""
comptime IDENTITY_ON_GPU: Bool = not APPLE_GPU
"""The identity's kernels run on this GPU; on an Apple GPU the identity runs on the CPU (see the module docstring)."""
comptime CHUNK_FRAMES: Int = 256
"""Frames per chunk on NVIDIA: the unit of upload and of a worker's launch sequence. An Apple GPU fits all frames in one
chunk: its memory is the host's, so there is no upload to hide, and 256-frame chunks made its fit 5 % slower."""
comptime NUM_WORKERS: Int = 3
"""Worker streams the chunks rotate over."""


def gpu_count() raises -> Int:
    """GPUs of this build's accelerator (CUDA on Linux, Metal on a Mac) that the process sees; 0 on a machine without one.
    Ask before `DeviceContext()`: in Mojo 1.2.0 it segfaults when no device is visible."""
    return DeviceContext.number_of_devices(api=String(DeviceContext.default_device_info.api))


def open_gpu() raises -> DeviceContext:
    """A context on GPU 0, or an error that says there is none."""
    if gpu_count() == 0:
        raise Error(t"somafit: device='gpu' needs a GPU ({DeviceContext.default_device_info.api}), and this process sees none")
    return DeviceContext()


struct SomafitGpuRuntime(Movable, Writable):
    """One fitter's GPU state (module docstring)."""

    var ctx: DeviceContext
    var copy: DeviceContext
    var workers: List[DeviceStream]
    var identity_done: DeviceEvent
    var ready: DeviceEvent
    var finished: List[DeviceEvent]

    var arena: DeviceBuffer[DType.float32]
    var table: ArenaTable
    """Where each slot is, as `fr_gn_kernel` reads it (`slots.ArenaTable`: addresses on NVIDIA, offsets on an Apple GPU)."""
    var f32: List[DeviceBuffer[DType.float32]]
    """Each arena slot as the kernels read it."""
    var i32: List[DeviceBuffer[DType.int32]]
    var slots: List[ArenaSlot]
    """Each slot's host buffer, the exact bytes copied from it, and its place in the arena (`slots.plan_arena`)."""
    var host: HostTables
    """The fitter's host buffers by name, and their Python owners, held for the runtime's life."""
    var counts: TableCounts

    var cpu: DeviceContext.CPU
    var rbf_ws: List[Float32]
    var cpu_identity: CpuIdentityTables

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
    """Empty while the runtime is usable; else why it is not: a fit failed after it had queued work, and the streams could
    not be drained. An unusable runtime refuses every later call and keeps the failed fit's buffers (`retained_*`)."""
    var retained_bytes: List[DeviceBuffer[DType.uint8]]
    var retained_floats: List[DeviceBuffer[DType.float32]]
    var fault_chunk: Int
    """Test seam (`inject_fault`): the chunk after whose submission the next fit fails; -1 for none."""
    var fault_drain: Bool
    """Test seam: the drain after that failure fails too."""

    def __init__(out self, slots: PythonObject, owners: PythonObject, counts: PythonObject) raises:
        """Lay the arena out from the fitter's host buffers (`slots`: one `(address, bytes)` per `HOST_SLOTS` name, address
        0 for a device-only buffer; `owners`: the Python objects that own them) and upload the tables; the identity's CPU
        tables (used where the identity runs on the CPU) are bound by name from the same buffers."""
        self.ctx = open_gpu()
        self.host = HostTables(slots, owners)
        self.copy = DeviceContext()
        self.workers = List[DeviceStream]()
        self.finished = List[DeviceEvent]()
        for _ in range(NUM_WORKERS):
            self.workers.append(self.ctx.create_stream())
            self.finished.append(self.ctx.create_event())
        self.identity_done = self.ctx.create_event()
        self.ready = self.ctx.create_event()
        self.counts = TableCounts.from_py(counts)
        self.cpu = DeviceContext.cpu()
        self.rbf_ws = List[Float32](length=NUM_JOINTS * CPU_RBF_PER_JOINT if not IDENTITY_ON_GPU else 0, fill=0.0)
        self.cpu_identity = CpuIdentityTables.from_host(self.host, self.counts)

        var hosts = List[Int]()
        var sizes = List[Int]()
        for k in range(NUM_ARENA_SLOTS):
            hosts.append(self.host.addresses[k])
            sizes.append(Int(py=slots[k][1]))
        var plan = plan_arena(hosts, sizes, IDENTITY_ON_GPU)
        self.slots = plan.slots.copy()
        self.arena = self.ctx.enqueue_create_buffer[DType.float32](plan.total_floats)
        self.table = ArenaTable()
        self.f32 = List[DeviceBuffer[DType.float32]]()
        self.i32 = List[DeviceBuffer[DType.int32]]()
        for k in range(NUM_ARENA_SLOTS):
            var s = self.slots[k]
            self.f32.append(self.arena.create_sub_buffer[DType.float32](s.start, max(s.floats, 1)))
            self.i32.append(self.arena.create_sub_buffer[DType.int32](s.start, max(s.floats, 1)))
            comptime if APPLE_GPU:
                self.table[k] = UInt64(s.start)
            else:
                self.table[k] = UInt64(Int(self.f32[k].unsafe_ptr()))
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
        self.retained_bytes = List[DeviceBuffer[DType.uint8]]()
        self.retained_floats = List[DeviceBuffer[DType.float32]]()
        self.fault_chunk = -1
        self.fault_drain = False

        var uploads = List[DeviceBuffer[DType.uint8]]()
        for k in range(NUM_ARENA_SLOTS):
            self._upload(k, uploads)
        self.ctx.synchronize()
        self.copy.synchronize()
        _ = uploads^

    def write_to(self, mut writer: Some[Writer]):
        writer.write("SomafitGpuRuntime(", self.ctx.name(), ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)

    def _upload(self, k: Int, mut uploads: List[DeviceBuffer[DType.uint8]]) raises:
        """Enqueue the copy of slot k's host buffer into the arena on `ctx`'s stream: exactly the buffer's bytes, not the
        slot's padded size (the view stays in `uploads`)."""
        var s = self.slots[k]
        if s.copy_bytes == 0:
            return
        uploads.append(self.f32[k].create_sub_buffer[DType.uint8](0, s.copy_bytes))
        self.ctx.enqueue_copy(uploads[len(uploads) - 1], ImmPointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=s.host))

    def view_f32[name: StaticString](self) -> DeviceBuffer[DType.float32]:
        return self.f32[slot[name]()]

    def view_i32[name: StaticString](self) -> DeviceBuffer[DType.int32]:
        return self.i32[slot[name]()]

    def ensure_capacity(mut self, n: Int) raises:
        """Grow the per-frame buffers and the staging to `n` frames (between calls: the last one synchronized)."""
        if n <= self.cap:
            return
        var cap = max(n, 2 * self.cap, CHUNK_FRAMES)
        self.staging = self.ctx.enqueue_create_host_buffer[DType.float32](cap * (MANO_ROT_FLOATS + 3) + NUM_BETAS)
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

    def identity(mut self, betas: ImmF32Ptr, mut keep: List[DeviceBuffer[DType.uint8]]) raises:
        """The identity of `betas` into the arena, on `ctx`'s stream; `identity_done` recorded after it."""
        comptime if IDENTITY_ON_GPU:
            keep.append(self.view_f32["betas"]().create_sub_buffer[DType.uint8](0, NUM_BETAS * 4))
            self.ctx.enqueue_copy(keep[len(keep) - 1], betas.unsafe_bitcast[UInt8]())
            self._identity_kernels()
        else:
            # The fitter wrote the betas into its host buffer, which the CPU identity reads.
            prepare_identity_cpu(self.cpu, F32Ptr(unsafe_from_address=Int(self.rbf_ws.unsafe_ptr())), self.cpu_identity)
            var rest = ImmF32Ptr(unsafe_from_address=self.slots[slot["rest"]()].host)
            var rest4 = F32Ptr(unsafe_from_address=self.slots[slot["rest4"]()].host)
            for v in range(MID_VERTS):
                rest4[unsafe_offset=4 * v] = rest[unsafe_offset=3 * v]
                rest4[unsafe_offset=4 * v + 1] = rest[unsafe_offset=3 * v + 1]
                rest4[unsafe_offset=4 * v + 2] = rest[unsafe_offset=3 * v + 2]
                rest4[unsafe_offset=4 * v + 3] = 1.0
            for k in range(NUM_IDENTITY_OUT_SLOTS):
                self._upload(k, keep)
        self.ctx.stream().record_event(self.identity_done)

    def _identity_kernels(self) raises:
        comptime if IDENTITY_ON_GPU:
            var c = self.counts
            self.ctx.enqueue_function(
                self.ctx.compile_function[id_mano_kernel](),
                self.view_f32["betas"](), self.view_f32["mano_v_template"](), self.view_f32["mano_shapedirs"](), self.view_f32["mano_J_regressor"](),
                self.view_i32["mano_tri"](), self.view_f32["mano_bary"](), self.view_i32["xlo_tri"](), self.view_f32["xlo_bary"](),
                self.view_f32["shaped"](), self.view_f32["rest0"](), self.view_f32["rest0x"](), self.view_f32["mano_J"](),
                grid_dim=1,
                block_dim=1024,
            )
            self.ctx.enqueue_function(
                self.ctx.compile_function[id_template_skel_kernel](),
                self.view_f32["rest0"](), self.view_f32["tmpl_bind"](), self.view_f32["tmpl_local"](),
                self.view_i32["mid_tmpl.reg_off"](), self.view_i32["mid_tmpl.reg_col"](), self.view_f32["mid_tmpl.reg_val"](), c.m_reg_nc,
                self.view_i32["mid_tmpl.reg_chunks.seg"](), self.view_i32["mid_tmpl.reg_chunks.start"](), self.view_i32["mid_tmpl.reg_chunks.length"](), c.m_rs_nk,
                self.view_i32["mid_tmpl.rs_joint"](), self.view_i32["mid_tmpl.rs_seg_off"](), self.view_i32["mid_tmpl.rs_vid"](), self.view_f32["mid_tmpl.rs_centered"](),
                c.m_rs_nc, self.view_i32["mid_tmpl.rs_chunks.seg"](), self.view_i32["mid_tmpl.rs_chunks.start"](), self.view_i32["mid_tmpl.rs_chunks.length"](),
                self.view_i32["mlbs_idx"](), self.view_f32["mlbs_w"](), self.view_f32["rest"](), self.view_f32["bind"](),
                self.view_i32["xlo_tmpl.reg_off"](), self.view_i32["xlo_tmpl.reg_col"](), self.view_f32["xlo_tmpl.reg_val"](), c.x_reg_nc,
                self.view_i32["xlo_tmpl.reg_chunks.seg"](), self.view_i32["xlo_tmpl.reg_chunks.start"](), self.view_i32["xlo_tmpl.reg_chunks.length"](), c.x_rs_nk,
                self.view_i32["xlo_tmpl.rs_joint"](), self.view_i32["xlo_tmpl.rs_seg_off"](), self.view_i32["xlo_tmpl.rs_vid"](), self.view_f32["xlo_tmpl.rs_centered"](),
                c.x_rs_nc, self.view_i32["xlo_tmpl.rs_chunks.seg"](), self.view_i32["xlo_tmpl.rs_chunks.start"](), self.view_i32["xlo_tmpl.rs_chunks.length"](),
                self.view_f32["rest0x"](), self.view_i32["x_lbs_idx"](), self.view_f32["x_lbs_w"](), self.view_f32["restx"](), self.view_f32["bindx"](),
                grid_dim=2,
                block_dim=256,
            )
            self.ctx.enqueue_function(
                self.ctx.compile_function[id_derive_kernel](),
                self.view_f32["rest"](), self.view_f32["bind"](), self.view_f32["bindx"](),
                c.npairs, self.view_i32["pair_v"](), self.view_f32["pair_w"](), c.pair_nc,
                self.view_i32["pair_chunks.seg"](), self.view_i32["pair_chunks.start"](), self.view_i32["pair_chunks.length"](),
                self.view_i32["r5_v"](), self.view_f32["r5_w"](), c.r5_nc,
                self.view_i32["r5_chunks.seg"](), self.view_i32["r5_chunks.start"](), self.view_i32["r5_chunks.length"](),
                self.view_f32["rest4"](), self.view_f32["binv"](), self.view_f32["bind_lt"](),
                self.view_f32["bindx_inv"](), self.view_f32["bindx_lt"](), self.view_f32["moments"](), self.view_f32["mu"](),
                grid_dim=1,
                block_dim=256,
            )
            self.ctx.enqueue_function(
                self.ctx.compile_function[id_rbf_kernel](func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(UInt32(RBF_SMEM_BYTES))),
                self.view_f32["rest"](), self.view_f32["bind"](), self.view_i32["rbf_off"](), self.view_i32["rbf_col"](),
                self.view_i32["rbf_A_off"](), self.view_f32["rbf_A"](), self.view_f32["rbf_val"](),
                grid_dim=NUM_JOINTS,
                block_dim=1024,
                shared_mem_bytes=RBF_SMEM_BYTES,
            )

    def check_usable(self) raises:
        """Raise when an earlier failure left work queued that could not be drained (`failure`)."""
        if self.failure:
            raise Error(self.failure)

    def inject_fault(mut self, chunk: Int, drain_fails: Bool):
        """Test seam: the next fit fails after submitting chunk `chunk` (its drain too, with `drain_fails`)."""
        self.fault_chunk = chunk
        self.fault_drain = drain_fails

    def _drain(self) raises:
        """Wait for every stream that can hold this runtime's work: the identity's and the copy-out's, the uploads', the
        workers'."""
        if self.fault_drain:
            raise Error("somafit: injected drain fault")
        self.ctx.synchronize()
        self.copy.synchronize()
        for w in range(NUM_WORKERS):
            self.workers[w].synchronize()

    def fit(mut self, n: Int, betas: ImmF32Ptr, rots: ImmF32Ptr, wrist: ImmF32Ptr, dst: F32Ptr) raises:
        """Fit `n` frames: the identity, then each chunk's upload on `copy`'s stream and its five frame kernels on a worker
        stream, then the packed output (`slots.OUT_*`, n_total = n) copied to `dst` (pinned host memory). Blocks until done.

        A failure after the first submission (a compile, a launch, the wait) drains every stream before it is raised, so the
        next call starts on idle streams; if the drain fails as well, the runtime keeps the call's buffers and is unusable
        from then on (`failure`)."""
        self.check_usable()
        self.ensure_capacity(n)
        var keep = List[DeviceBuffer[DType.uint8]]()
        var views = List[DeviceBuffer[DType.float32]]()
        try:
            self._submit(n, betas, rots, wrist, dst, keep, views)
            self.ctx.synchronize()
        except e:
            var failure = String(e)
            self.fault_chunk = -1
            try:
                self._drain()
            except drain_error:
                self.failure = String(t"somafit: this GPU runtime is unusable: a fit failed ({failure}) and its queued work could not be drained ({drain_error})")
                self.retained_bytes = keep^
                self.retained_floats = views^
            raise Error(failure)
        _ = keep^
        _ = views^

    def _submit(
        mut self,
        n: Int,
        betas: ImmF32Ptr,
        rots: ImmF32Ptr,
        wrist: ImmF32Ptr,
        dst: F32Ptr,
        mut keep: List[DeviceBuffer[DType.uint8]],
        mut views: List[DeviceBuffer[DType.float32]],
    ) raises:
        """Queue `fit`'s work on the streams (the views it creates stay in `keep` and `views`)."""
        var stage = self.staging.unsafe_ptr()
        var o_wrist = n * MANO_ROT_FLOATS
        var o_betas = o_wrist + 3 * n
        unsafe_memcpy(dest=stage.unsafe_offset(o_wrist), src=wrist, count=3 * n)
        unsafe_memcpy(dest=stage.unsafe_offset(o_betas), src=betas, count=NUM_BETAS)
        views.append(self.wrist.create_sub_buffer[DType.float32](0, 3 * n))
        self.copy.enqueue_copy(views[len(views) - 1], stage.unsafe_offset(o_wrist))
        self.identity(stage.unsafe_offset(o_betas), keep)

        var chunk_frames = n if APPLE_GPU else CHUNK_FRAMES
        var chunk = 0
        for c0 in range(0, n, chunk_frames):
            var m = min(chunk_frames, n - c0)
            unsafe_memcpy(dest=stage.unsafe_offset(c0 * MANO_ROT_FLOATS), src=rots.unsafe_offset(c0 * MANO_ROT_FLOATS), count=m * MANO_ROT_FLOATS)
            views.append(self.rots.create_sub_buffer[DType.float32](c0 * MANO_ROT_FLOATS, m * MANO_ROT_FLOATS))
            self.copy.enqueue_copy(views[len(views) - 1], stage.unsafe_offset(c0 * MANO_ROT_FLOATS))
            self.copy.stream().record_event(self.ready)
            var worker = self.workers[chunk % NUM_WORKERS]
            worker.enqueue_wait_for(self.ready)
            worker.enqueue_wait_for(self.identity_done)
            self._frames(worker, c0, m, n, views)
            worker.record_event(self.finished[chunk % NUM_WORKERS])
            if chunk == self.fault_chunk:
                raise Error(t"somafit: injected submission fault after chunk {chunk}")
            chunk += 1

        var main = self.ctx.stream()
        for w in range(min(chunk, NUM_WORKERS)):
            main.enqueue_wait_for(self.finished[w])
        views.append(self.out.create_sub_buffer[DType.float32](0, n * OUT_WIDTH))
        self.ctx.enqueue_copy(dst, views[len(views) - 1])

    def _frames(self, stream: DeviceStream, f0: Int, m: Int, n_total: Int, mut views: List[DeviceBuffer[DType.float32]]) raises:
        """Enqueue the five frame kernels of frames [f0, f0 + m) on `stream` (their per-frame views stay in `views`)."""
        var c = self.counts
        var rots = self.rots.create_sub_buffer[DType.float32](f0 * MANO_ROT_FLOATS, m * MANO_ROT_FLOATS)
        var wrist = self.wrist.create_sub_buffer[DType.float32](f0 * 3, m * 3)
        var target = self.target.create_sub_buffer[DType.float32](f0 * MID_VERTS * 3, m * MID_VERTS * 3)
        var rl = self.rl.create_sub_buffer[DType.float32](f0 * NUM_JOINTS * 9, m * NUM_JOINTS * 9)
        var root = self.root.create_sub_buffer[DType.float32](f0 * 3, m * 3)
        var err = self.err.create_sub_buffer[DType.float32](f0, m)
        stream.enqueue_function(
            self.ctx.compile_function[fr_target_kernel](),
            rots, wrist, self.view_f32["shaped"](), self.view_f32["mano_J"](), self.view_f32["mano_posedirs_t"](), self.view_f32["mano_weights"](),
            self.view_i32["tips"](), self.view_i32["mano_tri"](), self.view_f32["mano_bary"](), target, self.out, Int32(n_total), Int32(f0),
            grid_dim=m,
            block_dim=256,
        )
        stream.enqueue_function(
            self.ctx.compile_function[fr_skel_kernel](),
            target, self.view_f32["rest"](), self.view_f32["bind"](),
            self.view_i32["rbf_off"](), self.view_i32["rbf_col"](), self.view_f32["rbf_val"](), c.rbf_nc,
            self.view_i32["rbf_chunks.seg"](), self.view_i32["rbf_chunks.start"](), self.view_i32["rbf_chunks.length"](), c.rs_nk,
            self.view_i32["rs_joint"](), self.view_i32["rs_seg_off"](), self.view_i32["rs_vid"](), c.rs_nc,
            self.view_i32["rs_chunks.seg"](), self.view_i32["rs_chunks.start"](), self.view_i32["rs_chunks.length"](),
            rl, root,
            grid_dim=m,
            block_dim=256,
        )
        stream.enqueue_function(
            self.ctx.compile_function[fr_refit_kernel](),
            target, self.view_f32["rest"](), self.view_f32["rest4"](), self.view_f32["binv"](), self.view_f32["bind_lt"](), self.view_f32["mu"](),
            self.view_i32["lvl_joint_off"](), self.view_i32["lvl_joints"](), self.view_i32["lvl_jrow_off"](), self.view_i32["lvl_chunk_off"](),
            self.view_i32["refit_chunks.seg"](), self.view_i32["refit_chunks.start"](), self.view_i32["refit_chunks.length"](),
            self.view_i32["row_vid"](), self.view_f32["row_subw"](), self.view_i32["row_subi"](),
            self.view_f32["row_nonw"](), self.view_i32["row_noni"](), self.view_f32["row_sw"](), c.nrows,
            rl, root,
            grid_dim=m,
            block_dim=256,
        )
        stream.enqueue_function(
            self.ctx.compile_function[fr_gn_kernel](),
            target, rl, root, err, self.arena, self.table, c.bw_nc, c.npairs, c.blkc_n,
            grid_dim=m,
            block_dim=256,
        )
        stream.enqueue_function(
            self.ctx.compile_function[fr_out_kernel](),
            self.view_f32["restx"](), self.view_f32["bindx_inv"](), self.view_f32["bindx_lt"](),
            self.view_i32["x_lbs_idx"](), self.view_f32["x_lbs_w"](), self.view_i32["x_lbs_n"](),
            rl, root, wrist, err, self.out, Int32(n_total), Int32(f0),
            grid_dim=m,
            block_dim=128,
        )
        views.append(rots^)
        views.append(wrist^)
        views.append(target^)
        views.append(rl^)
        views.append(root^)
        views.append(err^)

    def pose_mano(mut self, n: Int, betas: ImmF32Ptr, rots: ImmF32Ptr, wrist: ImmF32Ptr, verts: F32Ptr, joints: F32Ptr) raises:
        """MANO posed for `n` frames (the identity of `betas` first), 778 vertices and 21 joints per frame copied to `verts`
        and `joints`; everything on `ctx`'s stream. For references and tests."""
        self.check_usable()
        var keep = List[DeviceBuffer[DType.uint8]]()
        var stage = self.ctx.enqueue_create_host_buffer[DType.float32](NUM_BETAS)
        self.ctx.synchronize()
        unsafe_memcpy(dest=stage.unsafe_ptr(), src=betas, count=NUM_BETAS)
        self.identity(stage.unsafe_ptr(), keep)
        var rots_dev = self.ctx.enqueue_create_buffer[DType.float32](n * MANO_ROT_FLOATS)
        var wrist_dev = self.ctx.enqueue_create_buffer[DType.float32](n * 3)
        var verts_dev = self.ctx.enqueue_create_buffer[DType.float32](n * MANO_VERTS * 3)
        var joints_dev = self.ctx.enqueue_create_buffer[DType.float32](n * MANO_OUT_JOINTS * 3)
        self.ctx.enqueue_copy(rots_dev, rots)
        self.ctx.enqueue_copy(wrist_dev, wrist)
        self.ctx.enqueue_function(
            self.ctx.compile_function[mano_pose_kernel](),
            rots_dev, wrist_dev, self.view_f32["shaped"](), self.view_f32["mano_J"](), self.view_f32["mano_posedirs_t"](),
            self.view_f32["mano_weights"](), self.view_i32["tips"](), verts_dev, joints_dev,
            grid_dim=n,
            block_dim=256,
        )
        self.ctx.enqueue_copy(verts, verts_dev)
        self.ctx.enqueue_copy(joints, joints_dev)
        self.ctx.synchronize()
        _ = keep^
        _ = stage^
        _ = rots_dev^
        _ = wrist_dev^
        _ = verts_dev^
        _ = joints_dev^


struct PinnedBlock(Movable, Writable):
    """Page-locked host memory the GPU copies its output into; Python reads it as a numpy array without a copy
    (`somafit.fitter`'s block pool)."""

    var buffer: HostBuffer[DType.float32]
    var floats: Int

    def __init__(out self, ctx: DeviceContext, floats: Int) raises:
        self.buffer = ctx.enqueue_create_host_buffer[DType.float32](floats)
        ctx.synchronize()
        self.floats = floats

    def write_to(self, mut writer: Some[Writer]):
        writer.write("PinnedBlock(", self.floats, " floats)")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)

    def address(self) -> Int:
        return Int(self.buffer.unsafe_ptr())
