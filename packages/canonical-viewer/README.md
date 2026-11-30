# canonical-viewer

`rerun-canonical` is stock Rerun 0.44 with our viewer extensions and patches built in. Native, headless, web, Gradio
apps, pages and agents all open this one build.

<table>
  <tr>
    <td width="50%"><img src="media/gaussian-splats.gif" alt="Pretrained Lego Gaussian splats turning in rerun-canonical"></td>
    <td width="50%"><img src="media/sog.gif" alt="PlayCanvas skull SOG: blurry preview in stock Rerun, full decode in rerun-canonical"></td>
  </tr>
  <tr>
    <td><b>Gaussian splats</b>: the gsplat compute renderer (pretrained NeRF-synthetic Lego, 325k splats).<br>
    <b>7.3x faster</b> than stock on Lego, <b>41x</b> on Garden (5.2M splats): viewer frame time, RTX 5090.</td>
    <td><b>SOG</b>: stock draws a 15k-splat preview; canonical decodes all 247k splats (PlayCanvas <code>skull.sog</code>).<br>
    <b>11x smaller</b> than the same splats as a PLY (5.4 MB against 61 MB).</td>
  </tr>
  <tr>
    <td><img src="media/asog.gif" alt="Animated SOG person: still preview in stock Rerun, playing clip in rerun-canonical"></td>
    <td><img src="media/av1-arm64.gif" alt="AV1 on linux-aarch64: decode error in stock Rerun, RGB and depth video in rerun-canonical"></td>
  </tr>
  <tr>
    <td><b>Animated SOG</b>: stock shows one still pose; canonical plays the clip (4DAnyone person from Pexels clip 2785536).<br>
    <b>12.3 MB</b> for 328k Gaussians over 121 frames: one PLY frame alone is 81 MB.</td>
    <td><b>AV1 on Linux arm64</b> (DGX Spark): stock cannot decode AV1 (rerun-io/rerun#7755); canonical decodes it.<br>
    <b>Works</b> where stock fails.</td>
  </tr>
  <tr>
    <td><img src="media/sog-lod.gif" alt="PlayCanvas Skatepark pulling back to a wide view, LOD off and LOD on side by side, same picture"></td>
    <td><img src="media/hexels.gif" alt="Hexels Garden scene turning in rerun-canonical"></td>
  </tr>
  <tr>
    <td><b>SOG LOD</b>: each part of the scene drawn at the coarsest level that still looks the same (PlayCanvas Skatepark, 8.2M splats).<br>
    <b>5.3x to 8.6x faster</b> on wide views of a 5.0M-splat capture, 1.2x to 1.7x close up; this Skatepark set: 3.6x wide.
    Cost: the file is 2.81x a plain SOG, GPU memory 2x; small scenes gain little.</td>
    <td><b>Hexels</b>: planar hexagons with a colour field each (Honeycomb-Surfels paper checkpoint, Mip-NeRF 360 Garden, 139k hexels).<br>
    Stock draws only their centre points.</td>
  </tr>
  <tr>
    <td colspan="2"><img src="media/depth-video.gif" alt="ARKitScenes capture: mesh and depth cloud in 3D, RGB video, colormapped depth video"></td>
  </tr>
  <tr>
    <td colspan="2"><b>Depth video</b>: depth as 10-bit lossless AV1 (<code>DepthVideoStream</code>), exact codes, drawn in 2D and as a
    3D depth cloud. Stock draws no depth (ARKitScenes 47115416).<br>
    <b>2.4x smaller</b> than per-frame PNG depth, <b>8.4x</b> smaller than raw 16-bit; decodes in about 1 ms per frame native, 5.3 ms on an iPad.</td>
  </tr>
</table>

## What it adds over stock Rerun 0.44

| Capability | Stock 0.44 | `rerun-canonical` | Gain |
|---|---|---|---|
| `GaussianSplats3D` | Rerun's splat renderer | gsplat compute renderer; the view frames the splats | viewer frame, RTX 5090: Lego 1.88 ms against 13.6 ms (**7.3x**), Garden 7.12 ms against 291 ms (**41x**); web: 2.7 ms against 28.9 ms (Lego) and 326 ms (2.9M splats) |
| SOG (`SogSplats3D`) | only the preview (every k-th splat, at most 16,384 rows) | every splat, decoded in the viewer | file **11x** smaller than a PLY of the same splats (skull: 5.4 MB against 61.2 MB) |
| SOG LOD (`SogLodSplats3D`) | only the preview | each part of the scene at the coarsest level that looks the same | wide view **5.3x to 8.6x** faster than plain SOG (a 5.0M-splat capture, five machines); close views 1.2x to 1.7x; public Skatepark set: 3.6x wide (37.2 -> 10.2 ms, RTX 3060). Cost: the file is 2.81x a plain SOG, GPU memory doubles; small scenes (Garden) gain almost nothing |
| Animated SOG (`AnimatedSogSplats3D`, `.asog`) | one still preview (the mid-clip pose) | plays the clip on any timeline | 4.84 s clip in **12.3 MB**: about 800x smaller than a PLY per frame (121 x 81.3 MB) |
| `Hexels3D` | the fallback points | planar hexagons | stock draws only the centre points (speed not measured) |
| `DepthVideoStream` (10-bit lossless AV1 depth) | not drawn | exact 10-bit codes: colormapped in `Spatial2DView`, depth cloud under a `Pinhole` in `Spatial3DView`; native and web | 11.7 kB per frame against 28.0 kB as PNG (**2.4x**) and 98.3 kB raw (**8.4x**); decode 0.6 to 1.2 ms per frame native, 5.3 ms on an iPad (640x480) |
| AV1 `VideoStream` on Linux arm64 | "Failed to decode" ([#7755](https://github.com/rerun-io/rerun/issues/7755)) | decodes (`re_rav1d`) | **works** against fails (speed not measured) |
| iPad and iPhone (WebKit) | WebGL | WebGPU when WebKit offers it, so splats use the compute renderer; desktop Safari stays on WebGL | clean splats instead of a warning and speckles (iPad mini 8; not timed) |
| A stalled live reader (background tab, sleeping iPad) | blocks the logger and every other viewer | skips its oldest messages after 1 s | the logger and other viewers keep running |

**Costs.** The web build is 17.8 MB brotli against 10.6 MB for stock 0.44.0 (+7.2 MB; depth video is 0.3 MB of it). A
depth-video step is set per capture (unit = max depth / 1023): ARKitScenes 47115416 has 9.48 mm steps, a 4.74 mm
maximum error against the source millimetres. The decoded codes are exact.

<details>
<summary>Where the numbers come from</summary>

- **Splat speed**: `packages/gsplat-rust-renderer/README.md`, "Measurements" (viewer with a moving eye at `f9c949cc`,
  1080p, RTX 5090; stock = Rerun's native renderer) and "Web viewer" (headless Chromium, RTX 5090, stock 0.42.0 web viewer).
- **SOG LOD**: PR #796 (`gsplat probe`, ms per fresh splat frame at 1920x1080, LOD level set against the plain SOG
  recording, both in the canonical viewer). RTX 5090 14.54 -> 2.29 ms, RTX 3060 5.30x, GB10 6.93x, M4 7.46x, M5 Pro 8.63x.
- **SOG LOD, Skatepark**: the gsplat LOD work's `lod-bench` (2026-11-25, RTX 3060, 1920x1080, offline renderer, levels
  1 and coarser, threshold 1 px), overview camera: 4.09M rows in 37.2 ms with LOD off, 0.72M rows in 10.2 ms with LOD on.
  The same work found that LOD saves nothing on Garden (it draws 97 % of the rows). The GIF shows the set's PlayCanvas
  levels with `GSPLAT_LOD_MODE=off` (left) and the default (right) on the same camera path.
- **Hexels**: the public Honeycomb-Surfels checkpoints (Kaushik, Paul, Yuille; Hugging Face `jhu-ccvl/Hexels`),
  `hexels_v3-sh3_fixed-sfm` on Mip-NeRF 360 Garden, exported with `packages/hexels` (`hexels_bench.apis.export`).
- **SOG size**: computed for this README. `skull.sog` is 5,431,881 B for 246,821 splats with SH degree 3. The same
  splats as a 3DGS PLY take 62 float32 per splat: 61,211,608 B.
- **ASOG size**: computed for this README from the 4DAnyone `asog.rrd` of Pexels clip 2785536: 12,295,749 B for
  328,000 Gaussians (SH degree 3), 4.84 s at 25 fps. One 3DGS PLY of 328,000 Gaussians is 81,344,000 B.
- **Depth video**: ARKitScenes 47115416 demo (2026-11-27, `canonical-viewer-demo/sizes-compare.json` on the NAS
  scratch): 1,499 frames of 256x192, the same frames as AV1 lossless (libaom, GOP 10), the source PNGs and raw u16.
  Native decode: the 10-capture ARKitScenes depth sample report (arkit_depth, `re_rav1d` with asm). Web decode:
  canonical-viewer PR 5b (re_rav1d in wasm, one thread, a 640x480 lossless depth clip: iPad 5.3, iPhone 6.6, Chromium
  7.6 ms per frame, all exact). Over the four ARKitScenes v2 depth layers, the sample extrapolates 1,954 GB -> about 1,055 GB.
- **Web build size**: canonical-viewer PR 5b.
- **iPad**: the WebKit patch PR (iPad mini 8, iPadOS 27.2.1, the 4DAnyone catalog segment, before and after the patch).
</details>

`rerun-canonical` leaves out analytics, the OSS server (`rerun server`: the catalog server stays on stock `rerun`) and
`--serve-web`. A recording with no extension data renders pixel-identical in both viewers (`tests/test_stock_parity.py`).

## Use

`rerun-canonical` takes every stock `rerun` argument. The fleet installs it beside stock `rerun`.

```bash
rerun-canonical recording.rrd                     # native viewer
rerun-canonical --headless recording.rrd          # headless (screenshots, MCP, viewer-probe)
rerun-canonical mcp                               # MCP server for agents
rerun-canonical rrd stats recording.rrd           # the stock rrd tools
```

- **Python**: `RerunTyroConfig` (simplecv) spawns `rerun-canonical` when it is on PATH, else `rerun`.
- **Gradio**: apps embed the canonical web viewer through ai-demos' conda `gradio-rerun-canonical`.
- **Pages**: `/rerun-viewer/embed.js` opens the canonical web viewer on every page without an installed `data-version`.
- **Stills and videos**: the `rerun-viewer-validation` skill's scripts use `rerun-canonical` when it is on PATH.

From the repository root:

```bash
pixi run -e canonical-viewer --frozen canonical-viewer-build                 # patched Rerun checkout, then cargo
pixi run -e canonical-viewer --frozen rerun-canonical -- recording.rrd       # any `rerun` arguments follow
# Web viewer in the stock /rerun-viewer/<version>/ layout (shell files copied from a stock 0.44.0 web viewer):
pixi run -e canonical-viewer-web --frozen canonical-viewer-web-build <stock-0.44.0-dir> <out-dir>
```

<details>
<summary><code>viewer-probe</code>: frame timing</summary>

`viewer-probe` (`rust/crates/viewer-probe`, built by `canonical-viewer-build`) times complete headless frames of the
same viewer and reports the gsplat extension's counters. It needs a recording with one 3D view, and writes its camera
path and a PNG beside the JSON report:

```bash
packages/canonical-viewer/target/release/viewer-probe recording.rrd --out frames.json --window-size 1920x1080
```

`--storage-binding-limit N` exercises the capacity fallback, and `--require-motion` rejects held views. Timing
protocol: `packages/gsplat-rust-renderer/docs/architecture.md`.
</details>

<details>
<summary>Web build</summary>

`rust/crates/web` is the web entry point. It installs the same hooks before JavaScript constructs the stock
`WebHandle`, so pages keep the stock `@rerun-io/web-viewer` API. gsplat's page flags still work:
`force_no_subgroups=1`, `profile=1`. The compute renderer needs WebGPU subgroups (Chrome or Edge 134+); without them
gsplat falls back to Rerun's splat renderer. On the web, depth video uses the same decoder (`re_rav1d`, no asm, one
thread, on the viewer's thread) and gives the same exact codes. The web build is 17.8 MB brotli (stock 0.44.0:
10.6 MB); depth video adds 0.3 MB of it.
</details>

## Extensions

An extension is a library crate that exports `pub const EXTENSION`, listed in `canonical_viewer::EXTENSIONS`
(`rust/crates/app/src/lib.rs`).

| Extension | Crate | Adds | Goldens |
|---|---|---|---|
| `gsplat` | `packages/gsplat-rust-renderer/crates/gsplat-viewer` (`setup::EXTENSION`) | compute Gaussian-splat renderer; `Spatial3DView` visualizers for `GaussianSplats3D` (compute), `Hexels3D`, SOG, SOG LOD and animated SOG; device needs: `SUBGROUP` when offered (not with `GSPLAT_NO_SUBGROUPS=1`), raised compute limits; replaces the stock 3D view's `EyeControls3D` position and look-target fallbacks (default framing on splat and hexel bounds) | `packages/gsplat-rust-renderer/tests/test_viewer_pixels.py` on `rerun-canonical` |
| `depth-video` | `packages/depth-video-viewer` (`EXTENSION`) | `DepthVideoStream` (depth as AV1 10-bit monochrome lossless video, exact 10-bit codes) in `Spatial2DView` (colormapped image) and `Spatial3DView` (depth cloud under a `Pinhole`); no device needs | `packages/depth-video-viewer/tests/test_viewer_pixels.py` on `rerun-canonical`, including the scene with gsplat splats |

## Kinds of viewer change

| Kind | Where | Rule |
|---|---|---|
| Extension: views, visualizers, renderers, loaders, archetypes, device needs | a library crate beside its domain package, exporting `pub const EXTENSION: Extension` (`rust/crates/extension`) | no `main`, no `App::new`, no Rerun patch; one line in `EXTENSIONS` (`rust/crates/app/src/lib.rs`) + one golden screenshot |
| Patch to a Rerun crate | `patches/`, listed in `RERUN_PATCHES` (`canonical_viewer/apis/prepare_rerun.py`) | only hooks, build fixes and dependency swaps; a patch over about 100 lines is logic and becomes an upstream proposal instead |
| Default | here (native + web) | one place per surface |

Design: `/mnt/nas/ssd-8tb/scratch/canonical-viewer/DESIGN.md`.

<details>
<summary>How it works</summary>

`patches/re_viewer-0.44.0-extension-hooks.patch` adds two hooks to `re_viewer`, at the two places every viewer
(native, headless, web) passes through: the device request in `wgpu_options()` (it receives the adapter and Rerun's
device descriptor) and the end of `App::with_commands` (every new `App`). `canonical_viewer::install_hooks` points them
at `EXTENSIONS`, and `rerun-canonical` then runs the stock `rerun::run`. The patch also makes `wgpu_options()` public,
so `viewer-probe` requests the same device as every viewer.

A third hook, in `re_viewer_context`, keeps Rerun from warning (a toast on every start) when an extension replaces a
stock fallback that it declares in `replaces_fallbacks`. Each declared (view, component) pair has one owner across all
extensions (unit test); any other replacement still warns.

Each extension's device needs apply in list order to Rerun's device descriptor. A change is kept only when it keeps
everything already requested and stays within the adapter's offer (`with_device_needs`). An extension that fails to
register logs an error, and the other extensions still load.

`tools/prepare_rerun.py` checks out the Rerun tag into `target/patch/rerun-<tag>/` and applies the patches, and prepares
each patched crates.io crate (`PATCHED_CRATES`: wgpu with the WebGPU subgroups patch, web backend only) into
`target/patch/<crate>-<version>/`. The Cargo workspace (`rust/`) redirects every Rerun crate there. The checkout sits
outside `rust/` because, inside it, cargo passes re_renderer's sources as relative paths and re_renderer's embedded
shader lookup breaks.
</details>

## Rerun patches

Five patches, applied in order by `tools/prepare_rerun.py` (`RERUN_PATCHES`) to the Rerun tag's checkout.

<details>
<summary>Patch list, with when to drop each</summary>

| Patch | What | Drop when |
|---|---|---|
| `re_viewer-0.44.0-extension-hooks.patch` | the device and `App::new` hooks (native, headless, web), the declared-fallback hook, and a public `wgpu_options()` for `viewer-probe` | upstream has extension hooks (Pablo wants no upstream PRs, issues or proposal drafts) |
| `re_renderer-0.44.0-remapped-shader-path.patch` | embedded shaders resolve when the compiler remaps a dependency's root to `/proc/self/cwd` in `file!()` (kache does this for crates outside the workspace; the web build crashed on its first shader) | Rerun's `include_file!` strips a remapped root |
| `re_renderer-0.44.0-webkit-webgpu.patch` | iPadOS and iOS WebKit get WebGPU when they offer it (0.44 sent every WebKit browser to WebGL, so gsplat fell back to its non-compute renderer on the iPad); desktop Safari stays on WebGL, as in 0.42 (`window.safari`) | Rerun enables WebGPU on WebKit (rerun-io/rerun#12788) |
| `rerun-0.44.0-av1-arm64.patch` | native AV1 decoding on Linux arm64 (rerun-io/rerun#7755): `re_rav1d` 0.1.4 from a pinned git revision, whose arm64 assembly tables are hidden (the workspace's `[patch.crates-io]` gives depth-video-viewer the same `re_rav1d`) | a Rerun release fixes #7755 and `re_rav1d` 0.1.4 is on crates.io |
| `rerun-0.44.0-proxy-slow-reader.patch` | the live proxy (`--serve-grpc`, and every viewer's own proxy) no longer lets one stalled reader block the logger and every other viewer: after one second of backpressure the sender overflows instead of waiting; 199 lines, over the 100-line rule, kept by Pablo's decision (design question 8). Limits below | upstream stops blocking on a stalled broadcast receiver |

`tools/prepare_rerun.py` also applies `re_rav1d-0.1.4-wasm-libc.patch` to the AV1 patch's `re_rav1d` revision
(`PATCHED_GIT_CRATES`): `libc` has none of the C types and errno values rav1d names on wasm32-unknown-unknown, so a
15-line shim crate stands in for it there. Drop it when rav1d builds for wasm32 upstream.

The AV1 and stalled-proxy-reader patches come byte-identical from ai-demos `.github/rerun-source-build/` (main
`acaa65f`), which builds the same fixes into its `rerun-sdk` wheels.

The stalled-proxy-reader patch has two limits:

1. **A stalled reader can miss data, and nothing in that reader says so.** A reader that stops reading (a web viewer
   in a background browser tab, a sleeping iPad, a suspended process) loses the oldest messages it did not read once
   1024 are queued, and its recording has a gap until it reconnects (a page reload). Only the proxy's log shows it,
   once: "a receiver stalled for over 1s; it will skip the oldest messages". A frozen native UI thread does not stall
   the reader: with the native viewer's UI thread frozen for 15 s under gdb while 6000 rows streamed in, the patched and
   the stock viewer both kept 6000 of 6000.
2. **While a reader is stalled, the byte budget is not enforced.** Only the channel's 1024 message slots bound it
   (`--server-memory-limit` is not), so very large messages can hold extra memory until the reader recovers or
   closes.
</details>

## Distribution

| Surface | How |
|---|---|
| Native, any machine | the conda package `rerun-canonical` (`recipe/recipe.yaml`), installed by the fleet beside stock `rerun`; stock `rerun` stays the catalog server and the SDK's own CLI |
| Python spawn | `RerunTyroConfig` (simplecv) spawns `rerun-canonical` when it is on PATH, else `rerun`; the SDK warns when the viewer's release differs from its own |
| Stills, videos, posters | the `rerun-viewer-validation` skill's scripts default to `rerun-canonical` when it is on PATH |
| Web pages | `canonical-viewer-web-build`, then agent-fleet `rerun_viewer_install <tag>-canonical-<sha7> --from-dir <out> --canonical`: embed.js opens it on every page without an installed `data-version` |

<details>
<summary>Build the package and release it</summary>

Build the package from the repo root on each platform (linux-64, linux-aarch64, osx-arm64). brush-src builds first:
the gsplat Cargo workspace names Brush crates, and rattler-build gives later recipes the earlier outputs.

```bash
rattler-build build --recipe recipes/brush-src/recipe.yaml --recipe packages/canonical-viewer/recipe/recipe.yaml \
  --output-dir <out> -c https://prefix.dev/conda-forge
```

The package version is the Rerun tag (`ci/tests/test_rerun_pins.py` checks it), so the SDK's version check still
applies; raise `build.number` for every extension or patch change at the same tag.

The published packages come from ai-demos: its `rerun-canonical` and `gradio-rerun-canonical` recipes build this
repository's source at a pinned commit, with these recipes' steps (`recipe/`, `recipes/gradio-rerun-src`), and its CI
uploads them to prefix.dev/ai-demos (osx-arm64 through its Mac mini staging). A release is an ai-demos pull request that
moves that commit (ai-demos README, "Canonical viewer"); after the upload, a pull request here moves the
`gradio-rerun-canonical` pins in `[feature.common]` and `[feature.fdanyone-rerun]`. The ai-demos web build uses thin
LTO to fit 16 GB hosted runners, so its wasm (158 MB) is larger than a `canonical-viewer-web-build` here (110 MB).
</details>

## Tests

<details>
<summary>What each test checks</summary>

- Rust unit tests (`canonical-viewer-rust-check`): the device-needs merge (features and limits only), unique extension
  names, one owner per replaced fallback.
- `tests/test_prepare_rerun.py`: patches apply in order; the checkout is reused until the commit or a patch changes; every
  patch names the release or crate version it applies to.
- `tests/test_build_web.py`: the npm module factory and its `deinit`.
- `tests/test_rerun_canonical.py` (integration): `--version` is the SDK's release; `mcp`, `rrd` and `--help` exist.
- `tests/test_catalog.py` (integration): a loopback `rerun server` serves the gsplat SOG fixture as a dataset; `rerun-canonical`
  decodes both SOG layers from the catalog segment and draws more than twice the stock viewer's splat pixels.
  `canonical_viewer.pixels.spawn_viewer` gives every viewer its own state (XDG directories; on macOS also `HOME`, where
  eframe keeps it), so a saved blueprint or source never leaks in.
- `tests/test_shader_paths.py` (integration): the patched `include_file!` finds an embedded shader with and without a
  crate root remapped to `/proc/self/cwd`.
- `tests/test_stock_parity.py` (golden): a 2D + 3D recording with no extension data renders pixel-identical in
  `rerun-canonical` and this environment's stock `rerun`.
</details>

<details>
<summary>How the GIFs were made</summary>

Captured from `rerun-canonical` 0.44.0 and stock `rerun` 0.44.0 with the `rerun-viewer-validation` skill's
`rrd_to_video.py`: RTX 5090 (Vulkan) for the splats, LOD, hexels and depth video; a DGX Spark (GB10, linux-aarch64, stock =
conda-forge `rerun-sdk` 0.44.0) for AV1. Splat scenes turn under a fixed eye. Sources: nerfbaselines' pretrained
NeRF-synthetic Lego, PlayCanvas engine `examples/assets/splats/skull.sog`, the PlayCanvas Skatepark streamed SOG
(`code.playcanvas.com/examples_data/example_skatepark_03`), the Hexels Garden checkpoint, the 4DAnyone ASOG of Pexels
clip 2785536, and ARKitScenes capture 47115416.
</details>
