# depth-video-viewer

A canonical-viewer extension that shows depth stored as AV1 10-bit video (`DepthVideoStream`) in the built-in 2D and
3D spatial views. New encodes default to log codes written losslessly by libaom; NVENC (lossy, fast) and linear codes
stay available, and older linear recordings still load. In 2D the depth is a colormapped image; under a `Pinhole` in 3D it is a depth cloud,
exactly as for `DepthImage`/`EncodedDepthImage`.

It is an out-of-tree extension of the canonical viewer (`packages/canonical-viewer`): the library exports
`EXTENSION`, which adds one visualizer to `Spatial2DView` and `Spatial3DView` through `App::extend_view_class`, and
`rerun-canonical` lists it beside gsplat; there is no standalone binary. Rerun's crates come from git tag `0.44.0`
(not on crates.io) with a `[patch.crates-io]` for its unreleased egui, no Rerun fork.

The Rust archetype, decoder and visualizer and the Python `log.py` are out-of-tree scaffolding for checking depth as
video end to end. They are deleted once `DepthVideoStream` ships in Rerun; the encoder settings, the comparison tool
and the evidence stay here.

## Why an extension

Stock Rerun keeps only 8 bits of 10-bit AV1 luma: rav1d decodes 10-bit streams in every build, and `re_video` then
right-shifts the samples to 8 bits (`decode/av1.rs:295-297`, TODO #7594). This extension decodes with the same crate
(`re_rav1d`) and copies the Y plane as is, so every 10-bit code comes back as it was coded. Linear codes then go through
the same public upload as `DepthImage` (`gpu_bridge::image_to_gpu`, an `R16Uint` texture), so the pixels equal those of
a PNG `EncodedDepthImage` of the same codes; log codes become metres on the CPU and upload as an `F32` depth image, so
the pixels equal those of an `F32` `DepthImage` of the float64 reference decode.

## Use

`rerun-canonical` draws `DepthVideoStream` (`pixi run -e canonical-viewer --frozen rerun-canonical -- recording.rrd`).
`tests/test_viewer_pixels.py` (`pixi run -e depth-video-viewer-dev --frozen tests-golden`) checks that it draws the
video pixel-identical to stock Rerun drawing the decoded depths, in 2D, as a 3D cloud and beside gsplat splats, for
linear codes (libaom), log codes (libaom) and log codes written by NVENC.

Log from Python with the stock rerun-sdk (`depth_video_viewer/log.py`, `encode.py`):

```python
from depth_video_viewer.encode import LogCodes, Nvenc, encode_av1, to_log_codes
from depth_video_viewer.log import DepthVideoProperties, log_depth_video

log = LogCodes()  # 0.1-20 m, shift 0
codes = to_log_codes(depth_mm / 1000.0, log)  # (n, h, w) metres -> 10-bit log codes; 0 = no depth
encoder = Libaom()  # lossless, exact codes
samples = encode_av1(codes, gop=10, encoder=encoder)  # one AV1 temporal unit per frame
log_depth_video("world/cam/pinhole/depth_video", samples, times_ns, DepthVideoProperties(log, encoder=encoder))
```

NVENC (lossy) needs the guard band: `log = LogCodes(guard=NVENC_GUARD)` and `encoder = Nvenc(qp=1)`;
`DepthVideoProperties` rejects a lossy encoder without a guard.

Linear codes, as before: `codes, unit_mm = to_codes(depth_mm)` and `DepthVideoProperties(LinearCodes(1000.0 / unit_mm), encoder)`.

`tools/make_comparison_rrd.py` builds a test recording from a published millimetre depth layer: raw uint16 mm
(`DepthImage`), the PNG layer as published and the `DepthVideoStream` (`--codes log|linear`, `--encoder nvenc|libaom`,
`--qp`; NVENC log codes get the `NVENC_GUARD` guard), with a per-pixel error map |video - raw| in mm and per-frame max/p99 error plots (the PNG error is zero by
construction). Its default blueprint shows raw / PNG / video in 2D and as 3D clouds from one eye, then the error map
and the plot; view names carry bytes per frame and the largest error. It also logs the control the viewer must draw
pixel-identical to the video: for log codes the decoded depth in metres (`depth_decoded_m`, `F32`), for linear codes
the decoded codes as 16-bit PNG (`depth_codes_png`).

## The archetype

`DepthVideoStream` uses built-in component types: `codec` (`VideoCodec`, required, AV1 only), `sample`
(`VideoSample`, one temporal unit per frame), the code mapping, `colormap` (default: Rerun's depth colormap),
`depth_range` (`ValueRange` in decoded units: codes for linear codes, default `[0, 2^bit_depth - 1]`; metres for log
codes, default `[depth_min, depth_max]`), `point_fill_ratio` (`FillRatio`), and what wrote the samples: `encoder`
(`Text`, the encoder and its settings, e.g. `av1_nvenc constqp 1 preset p4 (p010le, lossy)`) and `exact` (`Bool`,
true for libaom, false for NVENC), so a reader knows when the depth is lossy. The descriptors are those of the in-tree prototype,
`rerun.archetypes.DepthVideoStream` / `DepthVideoStream:<field>`, so one recording works in both viewers (log codes
and the guard only in this one).

The code mapping:

- **Log codes** (the default for new encodes): `use_log` (`Bool`, true) with `depth_min`, `depth_max`, `shift`
  (`Scalar`, metres, float64), LeRobot's names and quantizer (`lerobot.datasets.depth_utils`) at 10 bits. With
  `a = ln(depth_min + shift)`, `b = ln(depth_max + shift)` and `k = 1022 - guard`, depth `d` gets code
  `guard + 1 + rint(k (ln(d + shift) - a) / (b - a))`; depths outside the range clamp to its ends, as in LeRobot.
  Differences from LeRobot on purpose: 10 bits, not 12; code 0 means no depth (LeRobot's code 0 is `depth_min`).
- **Linear codes** (recordings from before log codes): `meter` (`DepthMeter`, codes per metre, default 1000); without
  `use_log` a recording is read as linear.
- **Guard** (`guard`, `Scalar`, a whole number, default 0 when absent): codes 1 to `guard` also mean no depth. Only
  lossy streams carry one. A lossy encoder turns a hole (code 0) into a small code; without the guard that is a point
  at `depth_min`, at the camera (139k such points in 300 HO-Cap frames at NVENC QP 1). A lossless stream returns
  code 0 exactly, so a guard would only cost depth codes: 32 guard codes make every log step 3 % coarser. NVENC
  streams use `NVENC_GUARD` = 32: the largest code a hole became on real depth was 13 with the default log codes and
  19 with linear codes (QP 1-4), and 22 on a synthetic noise band. With the guard, no NVENC run below made a single
  false point.

Log codes decode on the CPU: a table of the 1024 depths computed in float64 (libm `ln`/`exp`, as the Python reference
`LogCodes.metres_per_code`) and rounded once to `f32`, so every decoded depth is the `f32` nearest the float64 reference
(`codes::tests` checks values the Python encoder printed). Rerun's depth shaders only scale samples linearly; decoding
there would need a patch to both the rectangle and the depth-cloud shader, WGSL's `exp` is not exact, and the CPU table
costs one lookup per pixel per decoded frame. The texture is `F32`, twice the bytes of the `U16` codes.

### Defaults: libaom lossless, log codes 0.1-20 m, shift 0

Pure log keeps the step a fixed fraction of depth (0.52 % per code over 0.1-20 m, so the largest rounding error is
0.26 % of depth): fine near the camera, where manipulation happens and sensors are best, and coarse far away, where
depth sensors are noisy anyway. On the four datasets in Measurements, p99 error stays at 0.24-0.26 % of depth in
every depth bin. Below 1 m it is 1.1-2.4 mm, against 2.2-2.9 mm with LeRobot's parameters (0.01-10 m, shift 3.5, which
make the codes nearly linear: 5.0 mm steps at 0.3 m) and 4.6-15.8 mm with linear codes (the step follows the clip's
largest depth). The range ends at 20 m, not LeRobot's 10 m: 4.6 % of the valid pixels of `lerobot/outdoor-depth` lie
beyond 10 m and none beyond 20 m (0.0001 % sit at the sensor's 32.767 m saturation value); a 10 m range clamps them,
with errors in metres (p99 4.2 m), while 20 m costs steps 15 % coarser. Steps with code 0 kept for no depth, 0.1-20 m:
1.6 / 2.6 / 5.2 / 10.4 / 15.6 mm at 0.3 / 0.5 / 1 / 2 / 3 m.

### Encoding (`encode.py`)

- **libaom** (`Libaom`, the default): `lossless=1`, AV1 Main 10-bit monochrome, so every code comes back exact; a fast
  `realtime` preset (`cpu-used 8`), since a lossless stream decodes to the same codes at any preset, only its size
  changes.
- **NVENC** (`Nvenc`, an explicit lossy option, recorded as `exact` false): `av1_nvenc`, constant QP 1, AV1 Main 10-bit 4:2:0; the codes ride in Y of P010
  (`code << 6`), chroma is neutral (512), and the viewer reads Y only. NVENC has no lossless AV1 mode: the driver rejects
  `-tune lossless` ("Lossless encoding not supported") and QP 0 ("Lossless Coding mode not supported"), so codes change
  by a few steps, most at edges (Measurements). It rejects frames below about 160x96 (128x128 fails on an RTX 5090).
  `-bf 0`, no lookahead, no scene cuts and forced IDR keep one picture per sample and a keyframe exactly every GOP.
- Both: a fixed GOP (`-g` and `-keyint_min`, default 10), so a seek decodes at most that many samples; full range,
  so no limited-range scaling touches the codes.

## Decoding and seeking

Decoding is synchronous in the visualizer (`src/decoder.rs`). Each entity keeps an index of its loaded rows in
decode order (sorted by time then row id, without their bytes, rebuilt when its sample chunks change), one rav1d
decoder, and the last decoded sample. Each draw reads only the rows from the keyframe before the cursor to the cursor,
and waits only for those chunks when the recording loads lazily. Playing forward decodes one sample per frame; a seek
decodes from that keyframe (at most one GOP). Samples may share a time point. An empty sample batch is a clear: the
entity shows nothing from there until its next sample, which still decodes from the history before the clear.

## What is lost compared with the in-tree route

The in-tree prototype (branch `pablo/depth-video-stream` in a Rerun checkout) adds a `RawLuma` decode output to
`re_video` and a built-in visualizer. Out of tree, these are lost:

- **2D hover depth readout**: picking uses the crate-private `PickableTexturedRect`. Hovering the image shows no depth.
- **Auto-framing and the empty-view overlay**: the scene bounds (`SpatialViewVisualizerData`) are not exported, so the
  views ignore the depth when they frame the scene. Set `VisualBounds2D` / `EyeControls3D`. A 2D view whose only
  content is the depth video also draws "No data available." over the image (`ui_2d.rs:411` checks the bounds). The
  `Pinhole` at the view origin does not help; a transparent `Boxes2D` over the image does (the comparison tool logs one). (gsplat works around the 3D framing with fallback
  providers for the eye; not done here.)
- **Typed SDK archetype**: no generated Python/C++ `DepthVideoStream`; the helper logs built-in components under the
  archetype's descriptors.
- **Stock viewer**: recordings render only in this binary; the stock viewer ignores the entity.
- **Shared video machinery**: no reuse of the viewer's video cache, decode-ahead thread, or video error UI.
- **Web**: the stock web viewer decodes through WebCodecs, which gives 8-bit RGBA. The canonical web build runs the
  same `re_rav1d` decoder in wasm instead and gets the same exact codes (`packages/canonical-viewer`). The in-tree
  branch has no web path.

## Measurements

### Log against linear codes, lossless (libaom)

2026-11-30, RTX 5090 host (pablo-dl-server). Every row encodes the same frames and compares the decoded depth with the
source; raw rows and the scripts are on the NAS scratch `depth-video-log/results/` (`sweep1.jsonl`, `sweep2.jsonl`).
Data: ARKitScenes 47115416 `arkit_depth` (1,499 frames, 256x192, LiDAR, 1.4-6.1 m p1-p99), HO-Cap subject_5
20231027_112303 camera 037522251142 (300 frames, 640x480, RealSense, 0.5-2.0 m), `lerobot/outdoor-depth` (181 frames,
1280x720, RealSense, 1.2-14 m), and the first 600 frames of `CarolinePascal/depth_dataset_video_20260628_201813`
(640x480, 0.26-1.6 m: their LeRobot 12-bit log HEVC decoded to metres with their `info.json` parameters, LeRobot's code
0 as no depth, then re-encoded here).

| Data | linear (unit = max / 1023): kB/frame, max / p99 / RMS mm | **log 0.1-20 m (default)** | log, LeRobot's 0.01-10 m, shift 3.5 |
|---|--:|--:|--:|
| ARKitScenes | 11.7, 4.7 / 4.7 / 2.7 | **10.5, 24 / 10.0 / 4.1** | 12.2, 8 / 4.7 / 2.4 |
| HO-Cap | 33.7, 1.0 / 1.0 / 0.6 | **26.1, 5 / 4.8 / 1.9** | 24.4, 3 / 3.4 / 1.8 |
| LeRobot outdoor | 247, 16 / 15.7 / 9.3 | **307, 12767 / 28 / 24** | 350, 22767 / 4186 / 730 |
| LeRobot table-top (Caroline) | 33.2, 5.3 / 4.8 / 2.7 | **65.1, 22 / 3.2 / 1.0** | 46.6, 7 / 3.1 / 1.5 |

The outdoor maximum of the default is the sensor's 32.767 m saturation value (0.0001 % of pixels) clamped to 20 m.
p99 error by depth, mm (% of depth):

| Data, depth bin | linear | **log 0.1-20 m** | LeRobot's |
|---|--:|--:|--:|
| HO-Cap 0.5-1 m | 1.0 (0.18) | **2.4 (0.26)** | 2.8 (0.49) |
| HO-Cap 1-2 m | 1.0 (0.09) | **4.9 (0.26)** | 3.4 (0.27) |
| Caroline 0-0.5 m | 4.9 (1.69) | **1.1 (0.26)** | 2.2 (0.76) |
| Caroline 0.5-1 m | 4.8 (0.93) | **2.0 (0.25)** | 2.8 (0.44) |
| ARKitScenes 2-3 m | 4.7 (0.22) | **6.8 (0.26)** | 4.0 (0.17) |
| ARKitScenes 3-5 m | 4.7 (0.14) | **10.1 (0.26)** | 4.8 (0.13) |
| outdoor 3-5 m | 15.6 (0.39) | **11.9 (0.25)** | 5.4 (0.12) |
| outdoor 10-20 m | 15.7 (0.15) | **35.8 (0.26)** | 6828 (40.6, clamped at 10 m) |

Linear codes win where the clip's whole range is short (HO-Cap stops at 2 m: 2 mm steps); log codes win near the
camera when the clip also holds far depths (Caroline), and never depend on the clip's largest depth. Log codes cost
size on noisy near-range sensors: finer near steps keep more sensor noise (Caroline 65.1 against 33.2 kB/frame), and
save it on ARKitScenes and HO-Cap. The source 16-bit PNGs of ARKitScenes are 28.0 kB/frame (below).

### NVENC (lossy) against libaom (lossless)

Default log codes with `NVENC_GUARD` on both encoders here, so the rows differ only by encoder (a lossless stream needs
no guard: the first table has the libaom default; the guard costs under 2 % in size and 5 % in RMS error). Encode fps is one stream through the
ffmpeg pipe; decode is ffmpeg's libdav1d on one thread (rav1d is its port). "Edge" pixels are valid pixels next to a
hole or a depth jump over 5 % in their 3x3 neighbourhood; "flying" pixels are off by more than max(10 mm, 2 % of depth).

| Data, encoder | kB/frame | encode fps | decode ms | codes changed | max / p99 / RMS mm | edge p99 mm | flying | false points |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ARKitScenes, libaom | 10.3 | 383 | 0.66 | 0 | 25 / 10.4 / 4.2 | 12.7 | 0 | 0 |
| ARKitScenes, NVENC QP 1 | 5.5 | 2,867 | 0.42 | 14.5 % | 444 / 19.8 / 6.3 | 56.6 | 0.050 % | 0 |
| ARKitScenes, NVENC QP 4 | 2.5 | 2,853 | 0.26 | 23.5 % | 370 / 23.7 / 7.3 | 62.2 | 0.063 % | 0 |
| HO-Cap, libaom | 26.0 | 149 | 1.73 | 0 | 5 / 4.8 / 2.0 | 4.7 | 0 | 0 |
| HO-Cap, NVENC QP 1 | 21.4 | 559 | 1.70 | 4.3 % | 84 / 9.2 / 2.8 | 11.1 | 0.008 % | 0 |
| HO-Cap, NVENC QP 4 | 14.3 | 553 | 1.38 | 8.1 % | 88 / 10.7 / 3.3 | 13.8 | 0.007 % | 0 |
| Caroline, libaom | 65.5 | 105 | 3.53 | 0 | 26 / 2.5 / 1.0 | 2.8 | 0 | 0 |
| Caroline, NVENC QP 1 | 33.4 | 918 | 2.40 | 6.8 % | 139 / 3.6 / 1.2 | 4.4 | 0 | 0 |
| Caroline, NVENC QP 4 | 22.4 | 917 | 1.97 | 12.0 % | 245 / 4.3 / 1.4 | 6.6 | 0.001 % | 0 |
| outdoor, libaom | 305.7 | 19 | 26.0 | 0 | 12767 / 25.8 / 23.7 | 31.3 | 0.002 % | 0 |
| outdoor, NVENC QP 1 | 160.8 | 123 | 16.4 | 13.2 % | 12874 / 51.5 / 26.1 | 79.3 | 0.002 % | 0 |
| outdoor, NVENC QP 4 | 117.0 | 90 | 12.6 | 19.0 % | 12874 / 62.8 / 27.4 | 95.1 | 0.002 % | 0 |

The host ran other jobs during these runs (load 10-38 on 32 cores), so encode fps are approximate; libaom shares the
CPU with them, NVENC does not.
NVENC changes 4-24 % of the codes, by 1-2 codes at p99 and up to 14-19. With log codes a code error is a fixed
fraction of depth (0.54 % per code with the guard), so the worst errors sit at far edges: ARKitScenes' 444 mm is an edge pixel at
8.98 m, 9 codes off; of its 4,625 pixels off by more than 100 mm (0.006 %), 83 % are edge pixels, median depth 5.0 m. Without the guard NVENC turns holes into false points at `depth_min` (HO-Cap QP 1: 139k in 300 frames;
linear codes at QP 1: 227k on HO-Cap, 329k on Caroline); with it, none. No valid pixel became a hole.

HO-Cap at capture scale, 8 cameras of 640x480 encoded at once (realtime = 8 x 30 = 240 frames/s):

| Encoder | frames/s, 8 cameras at once | x realtime | frames/s, one camera alone | kB/frame |
|---|--:|--:|--:|--:|
| **libaom lossless** (8 threads per camera, 32 cores) | **683** | **2.8** | 145 | 29.4 |
| NVENC QP 1, preset p4 | 540 | 2.2 | 566 | 23.7 |
| NVENC QP 1, preset p1 | 622 | 2.6 | 547 | 26.5 |

300 frames per camera, default log codes (NVENC with the guard), ffmpeg pipes, GPU lock held, another job using about
4 cores. The cameras share the GPU's encoders, so NVENC gains little from running them together, while libaom spreads
over the cores: on this 32-core host the lossless default keeps up with HO-Cap's 8 cameras with room to spare. NVENC
is the faster choice for one stream (3.9x) or a host with few cores.

### NVDEC and the viewer

- NVDEC (`av1_cuvid`, RTX 5090) returns the same codes as libdav1d for libaom (monochrome) and NVENC (4:2:0) streams,
  and for libaom that is every encoded code. The canonical viewer decodes with `re_rav1d` (CPU), native and wasm.
- `tests/test_viewer_pixels.py` draws an NVENC stream pixel-identical to stock Rerun drawing its decoded depths.
- `av1_nvenc` cannot write 12-bit: AV1 Main and its 4:2:0 path stop at 10 bits (`hevc_nvenc` writes 10-bit even from
  12/16-bit input). `hevc_nvenc -tune lossless` (P010, 10-bit) is exact, but the viewer decodes only AV1, so it is
  useful only as an archival or transcode step; not built here.

### Earlier: linear codes (2026-11-27)

Size, ARKitScenes 47115416 (`arkit_depth`, 1,499 frames of 256x192, 2026-11-27 canonical-viewer demo,
`sizes-compare.json` on the NAS scratch `canonical-viewer-demo/`). The same frames three ways:

| Storage | Arrow chunk bytes | Per frame | Optimized depth-only `.rrd` (LZ4) | Max error against the source mm |
|---|--:|--:|--:|--:|
| `DepthVideoStream`, AV1 10-bit lossless linear (libaom, GOP 10) | 17,509,656 | 11.7 kB | 17,539,505 | 4.74 mm (step 9.48 mm) |
| `EncodedDepthImage`, the source 16-bit PNGs | 41,960,351 | 28.0 kB | 42,039,397 | 0 |
| `DepthImage`, raw u16 | 147,405,746 | 98.3 kB | 95,254,146 | 0 |

So the video is 2.4x smaller than the PNGs and 8.4x smaller than raw u16 in Arrow bytes, 5.43x smaller than raw u16 on
disk.

Corpus estimate: a 10-capture sample of ARKitScenes v2 (36 conversions, 2026-11-27, `arkitscenes-depth-video-sample/REPORT.md`
on the NAS scratch) extrapolates the four depth layers from 1,954 GB to about 1,055 GB. Steps there are 3.3-15.5 mm on
`arkit_depth` and up to 48 mm on `gt_depth`.

Decode time per frame, steady state:

| Where | Clip | ms per frame |
|---|---|--:|
| Native `re_rav1d` (asm), the 10-capture sample (hosts per row in its report) | `arkit_depth` 256x192 | 0.8-1.2 (rav1d's thread count), 0.6-0.9 (one thread) |
| Web, `re_rav1d` in wasm, one thread ([#847](https://github.com/rerun-io/examples-monorepo/pull/847)) | a 640x480 lossless depth probe clip | iPad 5.3, iPhone 6.6, Chromium 7.6 |

Every web run decoded exact codes.

## TODO: LeRobot depth

LeRobot (v0.6.0+) stores depth as lossless 12-bit gray video (`gray12le`, HEVC by default, AV1 optional) with log
codes: `log(d + 3.5 m)` over 0.01-10 m, parameters in `meta/info.json`. Log codes here follow the same quantizer at 10
bits (above). Still open:

- [ ] Prove `re_rav1d` decodes 12-bit gray AV1 (profile 2) with exact codes, native and wasm (log codes here are 10-bit
      only; NVENC cannot write 12-bit AV1 or HEVC).
- [ ] A LeRobot reader: `videos/observation.images.*_depth` + `info.json` to `DepthVideoStream`. Their HEVC (x265
      4:0:0, which NVDEC does not decode) would be transcoded at ingest; Measurements has the 10-bit re-encode of
      `CarolinePascal/depth_dataset_video_20260628_201813`.
- [ ] Measure decode on iPad for log codes (the `F32` upload doubles the texture bytes).

## Checks

`pixi run -e depth-video-viewer-dev --frozen gate` runs Ruff, pyrefly, vulture, pytest, and
`depth-video-viewer-rust-check` (rustfmt, Clippy `-D warnings`, `cargo test`). The Rust test decodes a 24-frame
32x16 AV1 10-bit stream (`src/testdata/`, made with `encode_av1`) and checks every code, then seeks forward, across
GOPs and backward; store-backed tests cover clears and a lazily loaded recording whose later chunk is not loaded.
