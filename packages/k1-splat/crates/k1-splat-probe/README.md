# K1 Vulkan training probe

Build from this directory on aarch64 Linux. The crate has a standalone Cargo
workspace and uses the patched Brush tree at `../../target/brush-src`.
The parent workspace's `crates/*` glob also matches this workspace. Its owner
must add `crates/k1-splat-probe` to the parent `exclude` list for parent Cargo
commands to work.

## Build

Seed the local lock from the parent on the first build. This pins the Git
revisions used by Brush, including Burn `faec3983`. Cargo prunes the copy.
The explicit target keeps target flags away from host procedural macros.

```sh
export RUSTUP_TOOLCHAIN=1.98.1
export CARGO_TARGET_DIR=/home/pablo/work/k1-splat-target-w8
test -f Cargo.lock || cp ../../Cargo.lock Cargo.lock
CARGO_PROFILE_TEST_DEBUG=0 cargo test
mkdir -p "$CARGO_TARGET_DIR"
printf '%s\n' 'SECTIONS { /DISCARD/ : { *(.eh_frame .eh_frame_hdr) } } INSERT AFTER .text;' > "$CARGO_TARGET_DIR/no-unwind.ld"
RUSTFLAGS="-C link-arg=-Wl,--gc-sections -C link-arg=-Wl,--as-needed -C relocation-model=static -C force-unwind-tables=no" cargo rustc --release --target aarch64-unknown-linux-gnu -- -C link-arg=-Wl,--no-eh-frame-hdr -C link-arg=-Wl,-T,"$CARGO_TARGET_DIR/no-unwind.ld"
cd "$CARGO_TARGET_DIR/aarch64-unknown-linux-gnu/release"
strip --strip-all k1-splat-probe
stat -c %s k1-splat-probe
ldd k1-splat-probe
objdump -T k1-splat-probe | grep -oE 'GLIBC_[0-9.]+' | sort -V | tail -1
sha256sum k1-splat-probe
```

The transfer build uses a fixed executable address, so the main executable
loses ASLR. It still links system libraries dynamically. Disabling unwind
tables limits backtraces. The default PIE release and the `small` profile
(`opt-level = "s"`) are for comparison. Check the byte count before transfer.
The limit is 9,437,184 bytes per file, one file at a time, bwlimit 1000.

## Run

```sh
./k1-splat-probe --gaussians 10000,15000,25000 --width 544 --height 448 \
  --warmup 2 --steps 5 --sh-degree 0 --stbn-ratio 0.25 --max-gpu-temp-c 89
```

These are the defaults. The deterministic scene uses a pinhole camera with
fx = fy = 207.54, cx = 232.89, cy = 228.93 at 544 × 448. Other dimensions
scale these intrinsics. The optional `--probe-dir DIR` replaces the synthetic
gradient target with `DIR/target.rgb`, a single row-major RGB8 frame, exactly
width × height × 3 bytes without a header. Geometry stays deterministic.
No manifest, compressed image decoder, dataset or model file is needed.

The probe selects Vulkan and rejects CPU adapters. Each count starts with new
Gaussian parameters and Adam moments. Every step runs the patched Brush
differentiable render, RGB L1, backward and bias-corrected Adam for transforms,
SH and opacity. The quarter-density mask follows the core's ranked 8 × 8
noise pattern and 64-phase cycle. Inactive pixels have zero adjoints for
the patched backward kernel to compact. Use `--stbn-ratio 1` for dense loss
or `--sh-degree 1` for four SH coefficients per channel.

Each timed sample ends with a GPU barrier that checks all three parameter
buffers. Times exclude scene construction, thermal reads and warmup.
The JSON reports the median, arithmetic mean, nearest-rank p95 and mean
number of Gaussian-tile intersections over the timed steps. The first
warmup may include shader compilation.

## Thermal guard

Before each warmup and timed step the probe reads the hottest Linux thermal
zone whose type starts with `gpu`, including `gpuss`. It reads temperatures in
millidegrees Celsius. CPU temperatures are ignored. The limit may be lowered
but cannot exceed 89 °C. At or above the limit the probe stops, prints JSON
with `aborted_thermal=true` and completed counts only, and exits 2. A final
reading also sets the flag. This cannot interrupt a step already in flight.

Missing GPU zones block training except on the NVIDIA GB10 benchmark host,
where missing readings appear as `null`. An unreadable or invalid GPU sensor
causes an error exit. No override disables the K1 guard.

## Dependencies

The probe calls Brush's concrete Cube backend through Burn autodiff and uses
pollster, glam and the standard library. Brush unconditionally depends on
Clap and Tokio, and Burn and CubeCL depend on serde_json. CubeCL enables
wgpu defaults, including GLES on Linux. Cargo features are additive, so the
standalone manifest cannot remove these transitive dependencies. The probe
uses no CLI framework, async runtime or JSON library directly. It does not
build brush-train, LPIPS, image codecs, Rerun or a CUDA backend.

## DGX Spark verification

The initial stripped PIE builds measured 11,909,952 bytes at z and
14,662,456 bytes at s with explicit section GC and as-needed linking.
The z build spent 2,482,776 bytes on dynamic relocations. A fixed-address
link reduced that section to 192 bytes but left the executable at 9,485,120
bytes. Even with force-unwind-tables=no, .eh_frame and .eh_frame_hdr occupied
1,856,164 bytes. The linker script discards both. The final .text is
5,621,724 bytes and .rodata is 1,608,034 bytes.

| File | Bytes | SHA-256 |
|---|---:|---|
| ELF | 7584424 | `f2cf347b1ace5e4d68cdd34da1997920171a20cca736f898242b3cab713f36fe` |
| xz -9 | 2838504 | `ee97e4604dfd04519d4dfe76047fb3fc720c291cfeb9040be5080abd8c13d221` |
| zstd -19 | 3285127 | `ff406f1b1583046a440cfd7f4944121d12e731399a7a1b11134beedfa7e4214c` |

The highest required symbol version is GLIBC_2.35. Dynamic dependencies
are libgcc_s, libm, libc and the aarch64 loader. Vulkan requires a working
driver. This run verifies the GB10 only. Adreno compatibility and K1
temperatures remain unverified.

```json
{"gpu_name":"NVIDIA GB10","gpu_backend":"Vulkan","gpu_temp_start_c":null,"gpu_temp_end_c":null,"aborted_thermal":false,"width":544,"height":448,"sh_degree":0,"stbn_ratio":0.25,"results":[{"gaussians":10000,"warmup":2,"steps":5,"median_ms":29.632,"mean_ms":33.031,"p95_ms":49.825,"num_intersections":32349.60},{"gaussians":15000,"warmup":2,"steps":5,"median_ms":19.404,"mean_ms":28.211,"p95_ms":56.832,"num_intersections":48408.40},{"gaussians":25000,"warmup":2,"steps":5,"median_ms":27.282,"mean_ms":31.795,"p95_ms":55.289,"num_intersections":80069.20}]}
```
