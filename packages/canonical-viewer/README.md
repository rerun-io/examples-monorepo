# canonical-viewer

`rerun-canonical` is stock Rerun 0.46 with our viewer extensions and patches built in. Native, headless, web, Gradio
apps, pages and agents all open this one build.

<table>
  <tr>
    <td width="50%"><img src="media/gaussian-splats.gif" alt="Pretrained Lego Gaussian splats turning in rerun-canonical"></td>
    <td width="50%"><img src="media/sog.gif" alt="PlayCanvas skull SOG: blurry preview in stock Rerun, full decode in rerun-canonical"></td>
  </tr>
  <tr>
    <td><b>Gaussian splats</b> (NeRF-synthetic Lego): the gsplat compute renderer, <b>7.3x faster</b> than stock.</td>
    <td><b>SOG</b> (PlayCanvas skull): all 247k splats, where stock draws a 15k-splat preview; the file is <b>about 11x smaller</b> than a PLY.</td>
  </tr>
  <tr>
    <td><img src="media/asog.gif" alt="Animated SOG person: still preview in stock Rerun, playing clip in rerun-canonical"></td>
    <td><img src="media/av1-arm64.gif" alt="AV1 on linux-aarch64: decode error in stock Rerun, RGB and depth video in rerun-canonical"></td>
  </tr>
  <tr>
    <td><b>Animated SOG</b> (Pexels clip 2785536): the clip plays, where stock shows one pose; 121 frames in a <b>12.3 MB</b> payload.</td>
    <td><b>AV1 on Linux arm64</b> (DGX Spark, ARKitScenes 47115416): canonical decoded AV1 where stock 0.44 failed
    (<a href="https://github.com/rerun-io/rerun/issues/7755">rerun#7755</a>); stock decodes it too since 0.46.</td>
  </tr>
  <tr>
    <td><img src="media/sog-lod.gif" alt="PlayCanvas Skatepark pulling back to a wide view, LOD off and LOD on side by side, same picture"></td>
    <td><img src="media/hexels.gif" alt="Hexels Garden: zoom onto the table, every hexel shrinks to 60 % so the hexagon tiles show, the scene turns a little, then they grow back"></td>
  </tr>
  <tr>
    <td><b>SOG LOD</b> (PlayCanvas Skatepark): coarser levels where splats project below 1 px; <b>3.6x faster</b> at this wide view.</td>
    <td><b>Hexels</b> (Mip-NeRF 360 Garden): flat hexagons, each with its own colour gradient, tile the surface (shrunk to 60 % here); stock draws only their centres.</td>
  </tr>
  <tr>
    <td colspan="2"><img src="media/depth-video.gif" alt="ARKitScenes capture: mesh and depth cloud in 3D, RGB video, colormapped depth video"></td>
  </tr>
  <tr>
    <td colspan="2"><b>Depth video</b> (ARKitScenes 47115416): exact 10-bit depth in 2D and as a 3D cloud, where stock draws none;
    <b>2.4x smaller</b> than the source PNGs.</td>
  </tr>
</table>

## What it adds over stock Rerun 0.46

Beyond the GIFs:

- **Previews.** For SOG, SOG LOD and animated SOG, stock draws only the `GaussianSplats3D` preview stored beside the
  payload (every k-th splat, at most 16,384 rows; animated SOG: the mid-clip pose). Animated SOG plays on any timeline.
- **SOG LOD rule.** Per region, the coarsest level whose 90th-percentile splat projects to at most 1 px
  (`GSPLAT_LOD_PX`). At 1 px some sets soften slightly (Skatepark: 0.5 px is safe and gives 1.9x). On a 5.0M-splat scan,
  wide views are 5.3x to 8.6x faster on five machines and close views 1.2x to 1.7x; small scenes such as Garden gain
  almost nothing. Cost on that scan: the file is 2.81x a plain SOG, and the GPU scene buffers take 2.34 GB against 1.18 GB.
- **Depth step.** Codes are linear with a step per capture (maximum depth / 1023): 9.48 mm in the GIF's recording, so
  up to 4.74 mm from the source millimetres. The decoded codes are exact. Sizes and decode times:
  [depth-video-viewer, Measurements](../depth-video-viewer/README.md#measurements).
- **iPad and iPhone.** WebGPU when WebKit offers it, so splats use the compute renderer; stock 0.46 sends every WebKit
  browser to WebGL. Desktop Safari stays on WebGL.
- **Live proxy.** A stalled or stuttering reader (a background tab, a sleeping iPad) no longer blocks the logger and every other
  viewer; after 100 ms it skips its oldest messages until drained below half capacity ([limits](#rerun-patches)).

<details>
<summary>Where the numbers come from</summary>

- **7.3x (splats)**: [gsplat-rust-renderer, Measurements](../gsplat-rust-renderer/README.md#measurements): viewer frame
  with a moving eye at `f9c949cc`, 1080p, RTX 5090, against stock's native renderer: Lego 1.88 ms against 13.6 ms
  (7.3x), Garden (5.2M splats) 7.12 ms against 291 ms (41x). The web pairs, headless Chromium on the same GPU, are
  against the **stock 0.42.0** web viewer: 2.7 ms against 28.9 ms (325k-splat Lego) and 2.7 ms against 326 ms (2.9M
  splats) ([Web viewer](../gsplat-rust-renderer/README.md#web-viewer)).
- **11x (SOG)**: an estimate. `skull.sog` is 5,431,881 B for 246,821 splats with SH degree 3; the same splats as a
  binary 3DGS PLY need 62 float32 per splat, a 61,211,608 B vertex payload.
- **12.3 MB (animated SOG)**: the embedded `.asog` payload, 12,295,749 B (its `.rrd` is 12,934,456 B), for 328,000
  Gaussians (SH degree 3) over 4.84 s at 25 fps. As an estimate, 121 full binary PLY snapshots of 328,000 rows would be
  9.84 GB, about 800x more.
- **3.6x (SOG LOD)**: the LOD work's `lod-bench` on the Skatepark set (2026-11-25, RTX 3060, 1920x1080, offline
  renderer, levels 1 and coarser, 1 px), overview camera: 4.09M rows in 37.2 ms with LOD off, 0.72M rows in 10.2 ms
  with LOD on. The same work measured that LOD draws 97 % of the rows on Garden. 5.3x to 8.6x and the costs:
  [#796](https://github.com/rerun-io/examples-monorepo/pull/796) (`gsplat probe`, ms per fresh splat frame at
  1920x1080, the level set against the plain SOG recording; RTX 5090 14.54 to 2.29 ms; RTX 3060 5.30x, GB10 6.93x,
  M4 7.46x, M5 Pro 8.63x).
- **2.4x (depth)**: Arrow chunk bytes of the same 1,499 frames, 17.5 MB as AV1 against 42.0 MB as the source PNGs
  ([Measurements](../depth-video-viewer/README.md#measurements) also gives raw u16 and on-disk sizes).
- **iPad**: [#876](https://github.com/rerun-io/examples-monorepo/pull/876), before and after the patch on an iPad
  mini 8 (iPadOS 27.2.1).
</details>

## Use

`rerun-canonical` is the stock `rerun` command line with the extensions. Its entry points:

```bash
rerun-canonical recording.rrd                     # native viewer
rerun-canonical --headless recording.rrd          # headless (screenshots, MCP, viewer-probe)
rerun-canonical mcp                               # MCP server for agents
rerun-canonical rrd stats recording.rrd           # the stock rrd tools
rerun-canonical server --port <port>              # OSS catalog server, with the server patches
```

It leaves out analytics and `--serve-web`. Stock `rerun` stays the SDK's CLI and the fallback catalog server; a catalog
that needs the server patches runs `rerun-canonical server`.

- **Install**: the fleet installs the conda package `rerun-canonical` beside stock `rerun`.
- **Python**: `RerunTyroConfig` (simplecv) spawns `rerun-canonical` when it is on PATH, else `rerun`.
- **Gradio**: apps embed the canonical web viewer through ai-demos' conda `gradio-rerun-canonical`.
- **Pages**: `/rerun-viewer/embed.js` opens the canonical web viewer on every page without an installed `data-version`.
- **Stills and videos**: the `rerun-viewer-validation` skill's scripts default to `--rerun-bin rerun`; pass
  `--rerun-bin rerun-canonical`.

From the repository root:

```bash
pixi run -e canonical-viewer --frozen canonical-viewer-build                 # patched Rerun checkout, then cargo
pixi run -e canonical-viewer --frozen rerun-canonical -- recording.rrd       # any `rerun` arguments follow
# Web viewer in the stock /rerun-viewer/<version>/ layout (shell files copied from a stock 0.46.1 web viewer):
pixi run -e canonical-viewer-web --frozen canonical-viewer-web-build <stock-0.46.1-dir> <out-dir>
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
gsplat falls back to Rerun's splat renderer. Depth video uses the same decoder as native (`re_rav1d`, no asm, one
thread, on the viewer's thread) and gives the same exact codes.

Size: 17.77 MB brotli, of which depth video is 0.30 MB ([#847](https://github.com/rerun-io/examples-monorepo/pull/847)),
against 10.59 MB for the stock 0.44.0 web viewer ([#835](https://github.com/rerun-io/examples-monorepo/pull/835)).
</details>

## Extensions

| Extension | Crate | Device needs, replaced fallbacks | Goldens |
|---|---|---|---|
| `gsplat` | `packages/gsplat-rust-renderer/crates/gsplat-viewer` (`setup::EXTENSION`) | `SUBGROUP` when offered (not with `GSPLAT_NO_SUBGROUPS=1`), raised compute limits; replaces the stock 3D view's `EyeControls3D` position and look-target fallbacks (default framing on splat and hexel bounds) | `packages/gsplat-rust-renderer/tests/test_viewer_pixels.py` on `rerun-canonical` |
| `depth-video` | `packages/depth-video-viewer` (`EXTENSION`) | none; needs `re_view_spatial-0.46.1-pickable-rect-exports.patch` (2D hover readout, selection, bounds) | `packages/depth-video-viewer/tests/test_viewer_pixels.py` on `rerun-canonical`, including the scene with gsplat splats; `tests/test_viewer_hover.py` (2D hover tooltip) |

## Kinds of viewer change

| Kind | Where | Rule |
|---|---|---|
| Extension: views, visualizers, renderers, loaders, archetypes, device needs | a library crate beside its domain package, exporting `pub const EXTENSION: Extension` (`rust/crates/extension`) | no `main`, no `App::new`, no Rerun logic of its own: it may rely on a hook or export patch registered below; one line in `EXTENSIONS` (`rust/crates/app/src/lib.rs`) + one golden screenshot |
| Patch to a Rerun crate | `patches/`, listed in `RERUN_PATCHES` (`canonical_viewer/apis/prepare_rerun.py`) | only hooks, build fixes and dependency swaps; a patch that adds more than 100 lines is logic: an upstream proposal, kept only as an approved exception (`APPROVED_LARGE_PATCHES`) with its proof in the patch registry |
| Default | here (native + web) | one place per surface |

Design notes: `canonical-viewer/DESIGN.md` in the shared scratch area, outside this repository.

## How it works

<details>
<summary>Hooks, device needs and the patched checkout</summary>

`patches/re_viewer-0.46.1-extension-hooks.patch` adds two hooks to `re_viewer`, at the two places every viewer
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
each patched crates.io crate (`PATCHED_CRATES`: wgpu with the WebGPU subgroups patch, web backend only, and re_rav1d
with the wasm32 libc shim) into `target/patch/<crate>-<version>/`. The Cargo workspace (`rust/`) takes the Rerun crates from crates.io and redirects
each one, and re_rav1d, there with `[patch.crates-io]`. The checkout sits
outside `rust/` because, inside it, cargo passes re_renderer's sources as relative paths and re_renderer's embedded
shader lookup breaks.
</details>

## Rerun patches

The patches in `RERUN_PATCHES`, applied in order by `tools/prepare_rerun.py` to the Rerun tag's checkout, and the
patches of `PATCHED_CRATES`. This table is their registry: `tests/test_prepare_rerun.py` checks
that each patch file has exactly one row, and enforces the size rule of "Kinds of viewer change". Owner: Pablo.

<details>
<summary>Patch registry: surface, upstream, proof, when to drop each</summary>

Surface is what the patch changes at run time: `viewer` (drawing, decoding, the live proxy), `server` (the catalog
server, `rerun-canonical server`) or `both`. A `viewer` patch is proven by the stock-parity golden and its own test, a
`server` patch by `tests/test_server_parity.py` and `tools/server_ab.py`, a `both` patch by all of them.

| Patch | Surface | What | Upstream | Proof | Drop when |
|---|---|---|---|---|---|
| `re_viewer-0.46.1-extension-hooks.patch` | viewer | the device and `App::new` hooks (native, headless, web), the declared-fallback hook, and a public `wgpu_options()` for `viewer-probe` | none: Pablo wants no upstream PRs, issues or proposal drafts | `canonical-viewer-rust-check`; the extension goldens ("Extensions") | upstream has extension hooks |
| `re_renderer-0.46.1-remapped-shader-path.patch` | viewer | embedded shaders resolve when the compiler remaps a dependency's root to `/proc/self/cwd` in `file!()` (kache does this for crates outside the workspace; the web build crashed on its first shader). Rerun 0.46's `crate_relative_path` handles remaps that keep the crate's directory name, not this one | none | `tests/test_shader_paths.py` | Rerun's `crate_relative_path` resolves a crate root remapped to `/proc/self/cwd` |
| `re_renderer-0.46.1-webkit-webgpu.patch` | viewer | iPadOS and iOS WebKit get WebGPU when they offer it (0.44 to 0.46 send every WebKit browser to WebGL, so gsplat falls back to its non-compute renderer on the iPad); desktop Safari stays on WebGL, as in 0.42 (`window.safari`) | rerun-io/rerun#12788 | `tests/test_webkit_backend.py`; iPad screenshots (#876) | Rerun enables WebGPU on WebKit |
| `re_renderer-0.46.1-zero-copy-video-frame.patch` | viewer | a WebCodecs frame reaches its video texture through `importExternalTexture` and one render pass (wgpu 30's raw WebGPU handles, a cached JS function), not `copyExternalImageToTexture`, which blocks WebKit's page thread ~3 ms per 1080p frame; falls back to the copy on WebGL, on a page whose CSP forbids `eval`, or when the upload throws. macOS Safari 27.2, six 1080p30 streams: 23-29 -> 59-60 fps | none: Pablo wants no upstream PRs, issues or proposal drafts | `canonical-viewer-web-build` (wasm32, Rerun 0.46.1 / wgpu 30) in macOS Safari 27.2 (`render_backend: "webgpu"`) playing 1920x1080 30 fps H.264 `.rrd`: 200 `GPUDevice.importExternalTexture` calls, 0 `GPUQueue.copyExternalImageToTexture` calls, `globalThis.__rerun_zero_copy_upload` active, 59-60 fps (#1077) | WebKit's `copyExternalImageToTexture` stops blocking, or Rerun uploads web video frames without it |
| `rerun-0.46.1-proxy-slow-reader.patch` | viewer | the live proxy (`--serve-grpc`, and every viewer's own proxy) no longer lets one stalled or stuttering reader block the logger and every other viewer: after 100 ms of backpressure the sender overflows instead of waiting, and stays overflowing until both counts drain below half their limits. Over the 100-line rule, kept by Pablo's decision (design question 8). Limits below | none | `tests/test_proxy_slow_reader.py`; Cap A & B 10-cycle `SIGSTOP`/`SIGCONT` slow-reader tests (#1023) | upstream stops blocking on a stalled broadcast receiver |
| `re_chunk_store-0.46.1-time-index-inline-ids.patch` | both | catalog index memory 1 of 3: the time index keeps the chunk id of a time that has only one chunk inline, not in a B-tree node of its own | none filed: an upstream proposal | `tests/test_server_parity.py`, `tests/test_stock_parity.py`; `tools/server_ab.py` (below) | an equivalent change lands in rerun-io/rerun, or Rerun removes the `ChunkStore` from `LazyStore` (then the patch helps only the viewer) |
| `rerun-0.46.1-footer-manifest-compact.patch` | both | catalog index memory 2 of 3: the parsed footer manifest keeps compact copies of its columns, and the raw manifest stays LZ4-compressed until a client asks for it (its schema stays decoded, so a GetRrdManifest decodes only the record batch) | none filed: an upstream proposal | as above | an equivalent change lands in rerun-io/rerun |
| `re_log_encoding-0.46.1-shared-schema-fields.patch` | both | catalog index memory 3 of 3: files with equal schemas share the schemas' Arrow fields | none filed: an upstream proposal | as above | an equivalent change lands in rerun-io/rerun |
| `rerun-0.46.1-headless-render-every-step.patch` | viewer | the headless viewer draws every step, as a window does; without it a GPU pick reads a readback slot no draw wrote, so a hover or click in a 2D or 3D view picks nothing or another entity | an upstream fix is in review | the measured repro: hover, then click, through the headless MCP viewer, 40 of 40 wrong without the patch, 0 of 40 with it (patch header); the upstream fix carries a regression test | the headless harness renders every step upstream |
| `re_view_spatial-0.46.1-pickable-rect-exports.patch` | viewer | exports `PickableTexturedRect`, `PickableRectSourceData` and `SpatialViewVisualizerData`, so an extension visualizer attaches the data the spatial views read for the 2D hover tooltip, click selection and scene bounds (depth-video: the depth readout a PNG depth image has) | none | `packages/depth-video-viewer/tests/test_viewer_hover.py` (golden): headless MCP hover on a depth-only 2D view, the video's Position, Depth and Val equal the PNG's in two GOPs; it fails on the released `canonical_015a91b_8` (no tooltip, "No data available."). `tests/test_stock_parity.py` checks that views without extension data are unchanged (its 2D view flakes on pablo-dl-server with and without this patch) | Rerun exports these types or ships `DepthVideoStream` |
| `rerun-0.46.1-ios-build.patch` | viewer | the viewer builds for iOS (`aarch64-apple-ios`, `aarch64-apple-ios-sim`): swaps `rfd` for `rust/crates/rfd-ios-stub` on iOS (zero source hunks), eframe's `clipboard` off on iOS and `wayland`/`x11` only on Linux, `MainThreadToken` accepts the unnamed main thread of a staticlib under a C `main()`, no GL backend on iOS | none | `canonical-viewer-ios-check` / `canonical-viewer-ios-build` (device and simulator); stock parity on Linux | Rerun builds for iOS |
| `re_viewer-0.46.1-ios-host-bridge.patch` | viewer | for a native host app around the viewer (`crates/ios`): extra top/bottom insets added to the OS safe area and narrow top-bar cleanup (active only when the host sets `extra_safe_area_insets`, keeping stock parity on desktop/web), plus no mobile warning on native iOS | none | SlamViewer screenshots on the iPad and the simulator (`packages/slam-rs/apple/README.md`) | the host overlay moves into the viewer, or Rerun has these APIs |
| `re_video-0.46.1-videotoolbox.patch` | viewer | external decoder registration hook (`register_external_decoder`, public `SyncDecoder`/`SyncDecoderWrapper`) and opt-in `videotoolbox` feature exposing `FrameContent::ApplePixelBuffer` (`CVPixelBuffer` handle) on iOS; the VideoToolbox H.264/H.265/AV1 decoder itself lives in our crates (`kornia-staging-vt` + `rust/crates/ios/src/videotoolbox.rs`). Over the 100-line rule only for the `ApplePixelBuffer` handle + hook boilerplate | none | `kornia-staging-vt` unit tests + `canonical-viewer-ios-check`; SlamViewer catalog AV1 (ARKitScenes) and live H.264 runs on iPad mini (A20 Pro) | Rerun exposes an external decoder hook or decodes via VideoToolbox natively |
| `re_renderer-0.46.1-ios-metal-video.patch` | viewer | opt-in `videotoolbox` feature on iOS: imports an `ApplePixelBuffer` into wgpu without a CPU copy (`CVMetalTextureCache` created once in `RenderContext::new`) and converts bi-planar NV12 to RGBA through `YuvFormatConverter` sharing `shader/conversions/yuv_to_srgb.wgsl` with the stock YUV converter. Over the 100-line rule: Metal texture import + pipeline | none | as above | Rerun uploads VideoToolbox `CVPixelBuffer` frames natively |
| `re_viewport-0.46.1-hide-if-empty.patch` | viewer | a view that opts in gets no tile while the open recording has nothing it can visualize, and the other tiles fill the space, so one dataset blueprint can hold a fixed view per camera slot. Opt in from Python: `view.properties["HideIfEmpty"] = rr.DynamicArchetype("HideIfEmpty", components={"enabled": [True]})`. It reads which entities the recording has, not the time cursor; the blueprint panel still lists the view; when every view is hidden the viewport is blank. Views without the flag are laid out as in stock | none: Pablo wants no upstream PRs, issues or proposal drafts | `tests/test_hide_if_empty.py`: 2 cameras in 4 opted-in views give 2 tiles, 4 without the flag; `tests/test_stock_parity.py` | Rerun can hide empty views from the blueprint |
| `wgpu-30.0.0-webgpu-subgroups.patch` (`PATCHED_CRATES`) | viewer | maps `Features::SUBGROUP` to WebGPU "subgroups" (web backend only), so the splat kernels use subgroups in browsers | none | the web build in GPU Chrome: gsplat's compute renderer ("Web build") | wgpu maps the feature on its web backend |
| `winit-0.30.13-ios-uiscene.patch` (`PATCHED_CRATES`) | viewer | winit's iOS window joins the `UIWindowScene` that UIKit connects after launch (apps built with a current iOS SDK must adopt scenes; a window without one is never shown) and fills it | none | `canonical-viewer-ios-build`; SlamViewer shows on the iPad and the simulator | winit 0.30 adopts UIScene |
| `re_rav1d-0.1.3-wasm-libc.patch` (`PATCHED_CRATES`) | viewer | `re_rav1d` 0.1.3, the crates.io release Rerun 0.46.1 takes, builds for wasm32: `libc` has none of the C types and errno values rav1d names on wasm32-unknown-unknown, so a 15-line shim crate stands in for it there. `[patch.crates-io]` gives Rerun's re_video and depth-video-viewer this one copy. **Note on `re_video`'s `nasm` feature:** `nasm` maps to `dav1d?/default`, which enables x86-64 NASM assembly on x86-64 and ARM64 NEON + dotprod + i8mm `.S` assembly compiled via clang/cc (no `nasm` binary) on aarch64 (Linux ARM64 and iOS); `re_video`'s `SyncDav1dDecoder::new` rejects decoding with `Dav1dWithoutNasm` on every non-macOS platform (including iOS) unless `nasm` is enabled, so `crates/app` and `crates/ios` both enable it | none | the web viewer decodes depth video to the native codes (#847); iOS Simulator / `PreferSoftware` AV1 decode | rav1d builds for wasm32 upstream |

The three catalog index memory patches cut the heap of `rerun-canonical server` against stock `rerun server` after
registration by 58 % (1,350 files: 6,461 to 2,729 B per chunk), with identical query results. Costs, measured on the same
files: GetRrdManifest +3 % (3.01 to 3.10 ms, ranges overlap), registration +8 % (3.50 to 3.79 s). FetchChunks: no cost in
a paired test (both servers at once, patched/stock 1.00 per segment); the A/B's sequential row read +30 % on
`rerun-canonical server` and is an open item (#942). On the A/B's default synthetic input (200 files x 1,000 chunks),
the heap per chunk is 3,240 B on stock and about 1,425 B on `rerun-canonical server`.

**TODO:** remove each catalog index memory patch when its "Drop when" holds. Each one is over the 100-line rule. We
carry them as a fork, like the viewer patches, and there is no expected date for the upstream change.

Server A/B, before a release or after a server patch changes (canonical-viewer-dev; Linux, it reads `smaps_rollup`),
from `packages/canonical-viewer`:

```bash
nice -n 19 pixi run -e canonical-viewer-dev --frozen python tools/server_ab.py --patched target/release/rerun-canonical \
  --out-dir <dir>        # optional: --inputs <inputs.toml> (server_ab.Inputs), --stock <another stock rerun executable>
```

It alternates stock and patched servers (A B A B), requires every query to match the first stock run (stock against
stock first, then each patched run), and writes `report.json` and `summary.md` (median [min..max] per metric). The stock
server defaults to this environment's real `rerun` executable (`server_ab.STOCK_SERVER`); another `--stock` must also be
the executable, not a `bin/rerun` Python wrapper. Without `--inputs` it writes and registers synthetic recordings.

The AV1 and stalled-proxy-reader patches come byte-identical from ai-demos `.github/rerun-source-build/` (main
`acaa65f`), which builds the same fixes into its `rerun-sdk` wheels.

The stalled-proxy-reader patch has two limits:

1. **A stalled reader can miss data, and nothing in that reader says so.** A reader that stops reading (a web viewer
   in a background browser tab, a sleeping iPad, a suspended process) loses the oldest messages it did not read once
   1024 are queued, and its recording has a gap until it reconnects (a page reload). Only the proxy's log shows it,
   once: "a receiver stalled for over 100ms; it will skip the oldest messages". A frozen native UI thread does not stall
   the reader: with the native viewer's UI thread frozen for 15 s under gdb while 6000 rows streamed in, the patched and
   the stock viewer both kept 6000 of 6000.
2. **While a reader is stalled, the byte budget is not enforced.** Only the channel's 1024 message slots bound it
   (`--server-memory-limit` is not), so very large messages can hold extra memory until the reader recovers or
   closes.
</details>

## Distribution

One conda package, `rerun-canonical`, for linux-64, linux-aarch64 and osx-arm64, published from ai-demos. Pages get the
web build through agent-fleet's shared viewer.

<details>
<summary>Build, publish and release</summary>

The recipe is `recipe/recipe.yaml`; stock `rerun` stays the SDK's own CLI and the fallback catalog server. The SDK warns when the
viewer's release differs from its own.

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

For pages, run `canonical-viewer-web-build`, then agent-fleet
`rerun_viewer_install <tag>-canonical-<sha7> --from-dir <out> --canonical`.
</details>

## Tests

<details>
<summary>What each test checks</summary>

- Rust unit tests (`canonical-viewer-rust-check`): the device-needs merge (features and limits only), unique extension
  names, one owner per replaced fallback.
- `tests/test_prepare_rerun.py`: patches apply in order; the checkout is reused until the commit or a patch changes; every
  patch names the release or crate version it applies to, has one row in the patch registry, and adds 100 lines or
  fewer unless it is an approved exception.
- `tests/test_build_web.py`: the npm module factory and its `deinit`.
- `tests/test_rerun_canonical.py` (integration): `--version` is the SDK's release; `mcp`, `rrd`, `server` and `--help` exist.
- `tests/test_catalog.py` (integration): a loopback `rerun server` serves the gsplat SOG fixture as a dataset; `rerun-canonical`
  decodes both SOG layers from the catalog segment and draws more than twice the stock viewer's splat pixels.
  `canonical_viewer.pixels.spawn_viewer` gives every viewer its own state (XDG directories; on macOS also `HOME`, where
  eframe keeps it), so a saved blueprint or source never leaks in.
- `tests/test_shader_paths.py` (integration): the patched `include_file!` and `crate_relative_path` find an embedded
  shader with and without a crate root remapped to `/proc/self/cwd`.
- `tests/test_server_parity.py` (integration): stock `rerun server` and `rerun-canonical server` register the same
  synthetic recordings and give identical results for every query of the server A/B's battery (`server_ab`).
- `tests/test_hide_if_empty.py` (integration): four camera views and recordings with 4, 2 and 0 cameras: opted-in views without
  data get no tile, views without the flag keep it, and a maximized view that is empty in one recording is maximized again in
  the next one that has its data.
- `tests/test_stock_parity.py` (golden): a 2D + 3D recording with no extension data renders pixel-identical in
  `rerun-canonical` and this environment's stock `rerun`.
</details>

<details>
<summary>How the GIFs were made</summary>

Captured with the `rerun-viewer-validation` skill's `rrd_to_video.py`, from `rerun-canonical` 0.44.0 and stock
`rerun` 0.44.0 (`--rerun-bin rerun-canonical` or `--rerun-bin rerun`). The splats, LOD, hexels and depth video come
from an RTX 5090 (Vulkan). AV1 comes from a DGX Spark (GB10, linux-aarch64), where stock is conda-forge `rerun-sdk`
0.44.0. Splat scenes turn under a fixed eye. The LOD GIF runs one binary twice on the same camera path:
`GSPLAT_LOD_MODE=off` (left) and the default (right). The hexels GIF changes only the logged data, not the renderer:
the eye moves onto the table, then later frames log the entity's `Hexels3D:scales` again, down to 60 % (with sharper edges),
so gaps open between the tiles; it is captured at `--fps 6`, and `mpdecimate` merges the still frames.

```bash
python rrd_to_video.py --rrd scene.rrd --rbl scene.rbl --rerun-bin rerun-canonical --timeline frame --fps 15 \
  --size 960x720 --keep-frames --out scene.mp4      # then ffmpeg: crop, palettegen/paletteuse to GIF
```

Public inputs:
- Lego: [NerfBaselines pretrained Gaussian splatting](https://nerfbaselines.github.io/m-gaussian-splatting) (NeRF-synthetic).
- Skull: [PlayCanvas engine `skull.sog`](https://github.com/playcanvas/engine/blob/main/examples/assets/splats/skull.sog).
- Skatepark: [PlayCanvas streamed SOG](https://code.playcanvas.com/examples_data/example_skatepark_03/lod-meta.json).
- Hexels: [Honeycomb-Surfels checkpoints](https://huggingface.co/jhu-ccvl/Hexels) ([paper](https://arxiv.org/abs/2610.37668)),
  `hexels_v3-sh3_fixed-sfm` on Mip-NeRF 360 Garden (139k hexels), exported with `packages/hexels`.
- Animated SOG: the 4DAnyone person of [Pexels clip 2785536](https://www.pexels.com/video/woman-doing-a-jump-rope-exercise-2785536/).
- Both room GIFs (AV1, depth video): [ARKitScenes](https://github.com/apple/ARKitScenes) capture 47115416.
</details>
