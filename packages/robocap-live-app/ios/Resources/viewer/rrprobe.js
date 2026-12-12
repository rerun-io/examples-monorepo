// Per-stage timing of the Rerun web viewer's video path; installed before viewer start.

const pct = (xs, p) => {
  if (!xs.length) return null;
  const s = Float64Array.from(xs).sort();
  return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))];
};
const round = (v, d = 2) => (v == null ? null : Math.round(v * 10 ** d) / 10 ** d);

export function installProbe() {
  const w = { lat: [], copy: [], raf: [], out: 0, dec: 0, bytes: 0 };
  const configs = [];
  let wasmMem = null, lastRaf = null, winStart = performance.now();
  const t0 = winStart;

  if (globalThis.VideoDecoder) {
    const Native = globalThis.VideoDecoder;
    globalThis.VideoDecoder = class extends Native {
      constructor(init) {
        const pending = new Map();
        super({
          output: (f) => {
            const t = pending.get(f.timestamp);
            if (t !== undefined) { w.lat.push(performance.now() - t); pending.delete(f.timestamp); }
            w.out++;
            return init.output(f);
          },
          error: init.error,
        });
        this.__p = pending;
      }
      configure(c) {
        configs.push({
          codec: c.codec, codedWidth: c.codedWidth, codedHeight: c.codedHeight,
          hardwareAcceleration: c.hardwareAcceleration ?? "(unset)",
        });
        if (configs.length > 6) configs.shift();
        return super.configure(c);
      }
      decode(chunk) {
        this.__p.set(chunk.timestamp, performance.now());
        if (this.__p.size > 256) this.__p.delete(this.__p.keys().next().value);
        w.dec++;
        return super.decode(chunk);
      }
    };
  }

  if (globalThis.GPUQueue) {
    const orig = GPUQueue.prototype.copyExternalImageToTexture;
    GPUQueue.prototype.copyExternalImageToTexture = function (...args) {
      const t = performance.now(), r = orig.apply(this, args);
      w.copy.push(performance.now() - t);
      return r;
    };
  }

  const tick = (ts) => { if (lastRaf != null) w.raf.push(ts - lastRaf); lastRaf = ts; requestAnimationFrame(tick); };
  requestAnimationFrame(tick);

  for (const fn of ["instantiate", "instantiateStreaming"]) {
    const orig = WebAssembly[fn];
    if (!orig) continue;
    WebAssembly[fn] = async function (...args) {
      const r = await orig.apply(this, args);
      const mem = (r.instance ?? r)?.exports?.memory;
      if (mem instanceof WebAssembly.Memory && (!wasmMem || mem.buffer.byteLength > wasmMem.buffer.byteLength)) wasmMem = mem;
      return r;
    };
  }

  return {
    addBytes: (n) => { w.bytes += n; },
    configs: () => configs.slice(),
    snapshot() {
      const now = performance.now(), secs = (now - winStart) / 1000, iv = w.raf;
      const copySum = w.copy.reduce((a, b) => a + b, 0);
      const out = {
        t: round((now - t0) / 1000, 1),
        fps: round(iv.length / secs, 1),
        fps_p5: iv.length ? round(1000 / pct(iv, 95), 1) : null,
        decodes_per_s: round(w.dec / secs, 1),
        outputs_per_s: round(w.out / secs, 1),
        decode_latency_ms_p50: round(pct(w.lat, 50)),
        copy_ext_per_s: round(w.copy.length / secs, 1),
        copy_ext_ms_p50: round(pct(w.copy, 50), 3),
        copy_ext_busy_pct: round((100 * copySum) / (secs * 1000), 1),
        ingest_mbit_s: round((w.bytes * 8) / 1e6 / secs, 2),
        wasm_mem_mb: round((wasmMem?.buffer.byteLength ?? 0) / 1048576, 1),
      };
      for (const k of Object.keys(w)) w[k] = Array.isArray(w[k]) ? [] : 0;
      winStart = now;
      return out;
    },
  };
}
