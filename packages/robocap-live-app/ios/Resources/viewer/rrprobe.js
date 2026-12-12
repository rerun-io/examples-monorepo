// rrprobe: per-stage timing of the Rerun web viewer's video path, measured from inside the page.
//
// Install BEFORE the viewer starts. It wraps (without changing behaviour):
//   - VideoDecoder: the config the viewer passes (hardwareAcceleration), decode() call cost, decode latency
//     (decode() -> output callback for the same timestamp), queue size, errors.
//   - GPUQueue.copyExternalImageToTexture: synchronous cost of the VideoFrame -> texture upload on the page thread (of
//     whatever implements it: WebKit's, or zerocopy_video.js when installed first).
//   - VideoFrame.copyTo / createImageBitmap: counts any CPU readback of a frame.
//   - requestAnimationFrame: duration of each viewer frame callback (Wasm UI + queries + render submission) and the
//     interval between frames.
//   - WebAssembly instantiation: grabs the Wasm memory to sample its size (growth = allocator pressure).
//   - A 4 ms MessageChannel heartbeat: main-thread stalls outside rAF (ingest, GC, decode callbacks).
// snapshot() returns a window summary and resets the window.

function pct(values, p) {
  if (!values.length) return null;
  const s = Float64Array.from(values).sort();
  return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))];
}
function sum(values) {
  let t = 0;
  for (const v of values) t += v;
  return t;
}
function round(v, d = 2) {
  return v == null ? null : Math.round(v * 10 ** d) / 10 ** d;
}

export function installProbe() {
  const w = {
    decodeCallMs: [],
    decodeLatencyMs: [],
    outputs: 0,
    decodes: 0,
    queueMax: 0,
    errors: 0,
    copyExtMs: [],
    cpuReadbacks: 0,
    rafCbMs: [],
    rafIntervals: [],
    stallsMs: [],
    ingestBytes: 0,
    ingestReads: 0,
    ingestCbMs: [],
  };
  const state = {
    configs: [],
    decoders: 0,
    wasmMemory: null,
    wasmMaxBytes: 0,
    t0: performance.now(),
    winStart: performance.now(),
  };

  // --- VideoDecoder ---
  const NativeDecoder = globalThis.VideoDecoder;
  if (NativeDecoder) {
    class ProbedDecoder extends NativeDecoder {
      constructor(init) {
        const pending = new Map();
        const output = (frame) => {
          const t = pending.get(frame.timestamp);
          if (t !== undefined) {
            w.decodeLatencyMs.push(performance.now() - t);
            pending.delete(frame.timestamp);
          }
          w.outputs++;
          return init.output(frame);
        };
        const error = (e) => {
          w.errors++;
          return init.error(e);
        };
        super({ output, error });
        this.__pending = pending;
        state.decoders++;
      }
      configure(config) {
        state.configs.push({
          codec: config.codec,
          codedWidth: config.codedWidth,
          codedHeight: config.codedHeight,
          hardwareAcceleration: config.hardwareAcceleration ?? "(unset)",
          optimizeForLatency: config.optimizeForLatency,
          description: config.description ? config.description.byteLength : 0,
        });
        if (state.configs.length > 64) state.configs.shift();
        return super.configure(config);
      }
      decode(chunk) {
        const t = performance.now();
        this.__pending.set(chunk.timestamp, t);
        if (this.__pending.size > 256) this.__pending.delete(this.__pending.keys().next().value);
        const r = super.decode(chunk);
        w.decodeCallMs.push(performance.now() - t);
        w.decodes++;
        w.queueMax = Math.max(w.queueMax, this.decodeQueueSize);
        return r;
      }
    }
    globalThis.VideoDecoder = ProbedDecoder;
  }

  // --- WebGPU device health: a lost device or an uncaptured validation error goes to console.error ---
  if (globalThis.GPUAdapter) {
    const origReq = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (...a) {
      const device = await origReq.apply(this, a);
      device.lost.then((info) => console.error(`rrprobe: WebGPU device lost (${info.reason}): ${info.message}`));
      device.addEventListener("uncapturederror", (e) => console.error(`rrprobe: WebGPU uncaptured error: ${e.error?.message}`));
      return device;
    };
  }

  // --- VideoFrame -> texture ---
  if (globalThis.GPUQueue) {
    const orig = GPUQueue.prototype.copyExternalImageToTexture;
    GPUQueue.prototype.copyExternalImageToTexture = function (src, dst, size) {
      const t = performance.now();
      const r = orig.call(this, src, dst, size);
      w.copyExtMs.push(performance.now() - t);
      return r;
    };
  }

  if (globalThis.VideoFrame) {
    const origCopyTo = VideoFrame.prototype.copyTo;
    VideoFrame.prototype.copyTo = function (...a) {
      w.cpuReadbacks++;
      return origCopyTo.apply(this, a);
    };
  }

  // --- rAF ---
  const origRaf = globalThis.requestAnimationFrame.bind(globalThis);
  let lastRafTs = null;
  globalThis.requestAnimationFrame = (cb) =>
    origRaf((ts) => {
      const t = performance.now();
      try {
        return cb(ts);
      } finally {
        w.rafCbMs.push(performance.now() - t);
      }
    });
  const frameTick = (ts) => {
    if (lastRafTs != null) w.rafIntervals.push(ts - lastRafTs);
    lastRafTs = ts;
    origRaf(frameTick);
  };
  origRaf(frameTick);

  // --- Wasm memory ---
  for (const name of ["instantiate", "instantiateStreaming"]) {
    const orig = WebAssembly[name];
    if (!orig) continue;
    WebAssembly[name] = async function (...a) {
      const r = await orig.apply(this, a);
      const inst = r.instance ?? r;
      const mem = inst?.exports?.memory;
      if (mem instanceof WebAssembly.Memory && (!state.wasmMemory || mem.buffer.byteLength > state.wasmMemory.buffer.byteLength)) {
        state.wasmMemory = mem;
      }
      return r;
    };
  }

  // --- gRPC-web ingest (fetch body reads) ---
  if (globalThis.ReadableStreamDefaultReader) {
    const origRead = ReadableStreamDefaultReader.prototype.read;
    ReadableStreamDefaultReader.prototype.read = function () {
      return origRead.call(this).then((r) => {
        if (r && r.value && r.value.byteLength !== undefined) {
          w.ingestBytes += r.value.byteLength;
          w.ingestReads++;
        }
        return r;
      });
    };
  }

  // --- main-thread heartbeat ---
  const ch = new MessageChannel();
  let beatSent = 0;
  ch.port1.onmessage = () => {
    const lag = performance.now() - beatSent;
    if (lag > 16) w.stallsMs.push(lag);
    setTimeout(beat, 4);
  };
  function beat() {
    beatSent = performance.now();
    ch.port2.postMessage(0);
  }
  beat();

  function snapshot() {
    const now = performance.now();
    const secs = (now - state.winStart) / 1000;
    const mem = state.wasmMemory ? state.wasmMemory.buffer.byteLength : 0;
    state.wasmMaxBytes = Math.max(state.wasmMaxBytes, mem);
    const intervals = w.rafIntervals;
    const s = {
      t: round((now - state.t0) / 1000, 1),
      window_s: round(secs, 2),
      fps: round(intervals.length / secs, 1),
      fps_p50: intervals.length ? round(1000 / pct(intervals, 50), 1) : null,
      fps_p5: intervals.length ? round(1000 / pct(intervals, 95), 1) : null,
      frame_gap_max_ms: round(intervals.length ? Math.max(...intervals) : null, 1),
      raf_cb_ms_p50: round(pct(w.rafCbMs, 50)),
      raf_cb_ms_p95: round(pct(w.rafCbMs, 95)),
      raf_cb_busy_pct: round((100 * sum(w.rafCbMs)) / (secs * 1000), 1),
      decodes_per_s: round(w.decodes / secs, 1),
      outputs_per_s: round(w.outputs / secs, 1),
      decode_call_ms_p50: round(pct(w.decodeCallMs, 50), 3),
      decode_call_busy_pct: round((100 * sum(w.decodeCallMs)) / (secs * 1000), 2),
      decode_latency_ms_p50: round(pct(w.decodeLatencyMs, 50)),
      decode_latency_ms_p95: round(pct(w.decodeLatencyMs, 95)),
      decode_queue_max: w.queueMax,
      decode_errors: w.errors,
      copy_ext_per_s: round(w.copyExtMs.length / secs, 1),
      copy_ext_ms_p50: round(pct(w.copyExtMs, 50), 3),
      copy_ext_ms_p95: round(pct(w.copyExtMs, 95), 3),
      copy_ext_busy_pct: round((100 * sum(w.copyExtMs)) / (secs * 1000), 1),
      cpu_readbacks: w.cpuReadbacks,
      stalls_gt16ms: w.stallsMs.length,
      stall_max_ms: round(w.stallsMs.length ? Math.max(...w.stallsMs) : 0, 1),
      ingest_mbit_s: round((w.ingestBytes * 8) / 1e6 / secs, 2),
      ingest_reads_per_s: round(w.ingestReads / secs, 1),
      wasm_mem_mb: round(mem / 1048576, 1),
      decoders: state.decoders,
      configs: state.configs.length,
    };
    for (const k of Object.keys(w)) {
      if (Array.isArray(w[k])) w[k] = [];
      else w[k] = 0;
    }
    state.winStart = now;
    return s;
  }

  return { snapshot, configs: () => state.configs.slice() };
}
