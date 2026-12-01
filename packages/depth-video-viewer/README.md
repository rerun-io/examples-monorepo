# depth-video-viewer

A canonical-viewer extension that shows depth stored as AV1 10-bit monochrome lossless video (`DepthVideoStream`) in the
built-in 2D and 3D spatial views. In 2D the depth is a colormapped image; under a `Pinhole` in 3D it is a depth cloud,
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
(`re_rav1d`) and copies the Y plane as is, so every 10-bit code comes back exact. Linear codes then go through the same public upload
as `DepthImage` (`gpu_bridge::image_to_gpu`, an `R16Uint` texture), so the pixels equal those of a PNG
`EncodedDepthImage` of the same codes; log codes become metres first and upload as an `F32` depth image.

## Use

`rerun-canonical` draws `DepthVideoStream` (`pixi run -e canonical-viewer --frozen rerun-canonical -- recording.rrd`).
`tests/test_viewer_pixels.py` (`pixi run -e depth-video-viewer-dev --frozen tests-golden`) checks that it draws the
video pixel-identical to stock Rerun drawing the same depths, in 2D, as a 3D cloud and beside gsplat splats, for linear
codes (against a PNG `EncodedDepthImage` of the codes) and log codes (against an `F32` `DepthImage` of their float64
decode).

Log from Python with the stock rerun-sdk (`depth_video_viewer/log.py`, `encode.py`):

```python
from depth_video_viewer.encode import LinearCodes, encode_av1, to_codes
from depth_video_viewer.log import DepthVideoProperties, log_depth_video

codes, unit_mm = to_codes(depth_mm)  # (n, h, w) uint16 mm -> linear 10-bit codes and their unit
samples = encode_av1(codes, gop=10)  # one AV1 temporal unit per frame
log_depth_video("world/cam/pinhole/depth_video", samples, times_ns, DepthVideoProperties(LinearCodes(1000.0 / unit_mm)))
```

Log codes instead: `log = LogCodes(depth_min=..., depth_max=...)` (metres), `codes = to_log_codes(depth_m, log)` and
`DepthVideoProperties(log)`.

`tools/make_comparison_rrd.py` builds a test recording from a published millimetre depth layer: raw uint16 mm
(`DepthImage`), the PNG layer as published and the `DepthVideoStream`, with a per-pixel error map |video - raw| in mm
and per-frame max/p99 error plots (the PNG error is zero by construction). Its default blueprint shows raw / PNG /
video in 2D and as 3D clouds from one eye, then the error map and the plot; view names carry bytes per frame and the largest error. It also logs the 10-bit codes
as 16-bit PNG (`depth_codes_png`), which the viewer must draw pixel-identical to the video.

## The archetype

`DepthVideoStream` uses built-in component types: `codec` (`VideoCodec`, required, AV1 only), `sample`
(`VideoSample`, one temporal unit per frame), `meter` (`DepthMeter`, codes per meter; default 1000), `use_log`
(`Bool`) with `depth_min` and `depth_max` (`Scalar`, metres) for log codes, `colormap` (default: Rerun's depth
colormap), `depth_range` (`ValueRange` in decoded units: codes for linear codes, default `[0, 2^bit_depth - 1]`;
metres for log codes, default `[depth_min, depth_max]`) and `point_fill_ratio` (`FillRatio`). A recording without
`use_log` is read as linear codes. The descriptors are those of the in-tree prototype, `rerun.archetypes.DepthVideoStream` /
`DepthVideoStream:<field>`, so one recording works in both viewers.

Encoding (`encode.py`): libaom with `lossless=1`, so every code comes back exact; a fast `realtime` preset
(`cpu-used 8`), since a lossless stream decodes to the same codes at any preset, only its size changes; a fixed GOP (`-g` and
`-keyint_min`, default 10), so a seek decodes at most that many samples; `gray10le` input in full range, so no
limited-range scaling touches the codes. Codes are linear in depth with a per-recording unit, `meter = 1000 / unit_mm`;
code 0 means no depth, so depths below half a unit are rejected (`to_codes`).

Log codes (`LogCodes`, an option) follow LeRobot's depth quantizer (`lerobot.datasets.depth_utils`, shift 0) at 10
bits, with code 0 kept for no depth: with `a = ln(depth_min)` and `b = ln(depth_max)`, depth `d` gets code
`1 + rint(1022 (ln d - a) / (b - a))`, so the step is a fixed fraction of depth. The viewer decodes them on the CPU
through a table of the 1024 depths computed in float64 and rounded once to `f32` (`src/codes.rs`; its test checks
values printed by the Python reference): Rerun's depth shaders only scale samples linearly, and WGSL's `exp` is not
exact.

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

Size, ARKitScenes 47115416 (`arkit_depth`, 1,499 frames of 256x192, 2026-11-27 canonical-viewer demo,
`sizes-compare.json` on the NAS scratch `canonical-viewer-demo/`). The same frames three ways:

| Storage | Arrow chunk bytes | Per frame | Optimized depth-only `.rrd` (LZ4) | Max error against the source mm |
|---|--:|--:|--:|--:|
| `DepthVideoStream`, AV1 10-bit lossless (libaom, GOP 10) | 17,509,656 | 11.7 kB | 17,539,505 | 4.74 mm (step 9.48 mm) |
| `EncodedDepthImage`, the source 16-bit PNGs | 41,960,351 | 28.0 kB | 42,039,397 | 0 |
| `DepthImage`, raw u16 | 147,405,746 | 98.3 kB | 95,254,146 | 0 |

So the video is 2.4x smaller than the PNGs and 8.4x smaller than raw u16 in Arrow bytes, 5.43x smaller than raw u16 on
disk. The step is the capture's maximum depth / 1023, so the error varies by capture. The decoded codes always equal
the encoded codes.

Corpus estimate: a 10-capture sample of ARKitScenes v2 (36 conversions, 2026-11-27, `arkitscenes-depth-video-sample/REPORT.md`
on the NAS scratch) extrapolates the four depth layers from 1,954 GB to about 1,055 GB. Steps there are 3.3-15.5 mm on
`arkit_depth` and up to 48 mm on `gt_depth`.

Decode time per frame, steady state:

| Where | Clip | ms per frame |
|---|---|--:|
| Native `re_rav1d` (asm), the 10-capture sample (hosts per row in its report) | `arkit_depth` 256x192 | 0.8-1.2 (rav1d's thread count), 0.6-0.9 (one thread) |
| Web, `re_rav1d` in wasm, one thread ([#847](https://github.com/rerun-io/examples-monorepo/pull/847)) | a 640x480 lossless depth probe clip | iPad 5.3, iPhone 6.6, Chromium 7.6 |

Every web run decoded exact codes.

### Log against linear codes

2026-11-30, lossless libaom, 10 bits, the same frames each way; error against the source, p99 / RMS mm, and kB per
frame. Data: ARKitScenes 47115416 `arkit_depth` (1,499 frames, 256x192, 1.4-6.1 m p1-p99), HO-Cap subject_5
20231027_112303 one camera (300 frames, 640x480, 0.5-2.0 m), `lerobot/outdoor-depth` (181 frames, 1280x720, 1.2-14 m),
and 600 frames of `CarolinePascal/depth_dataset_video_20260628_201813` (640x480, 0.26-1.6 m; its LeRobot 12-bit log
HEVC decoded to metres with its `info.json` parameters, then re-encoded). Rows and scripts: NAS scratch
`depth-video-log/results/`.

| Data | linear (unit = max / 1023) | log, the clip's own min-max | log, fixed 0.1-20 m |
|---|--:|--:|--:|
| ARKitScenes | **4.7 / 2.7**, 11.7 kB | 4.6 / 1.9, 13.2 kB | 10.0 / 4.1, 10.5 kB |
| HO-Cap | **1.0 / 0.6**, 33.7 kB | 1.5 / 0.6, 33.5 kB | 4.8 / 1.9, 26.1 kB |
| LeRobot outdoor | **15.7 / 9.3**, 247 kB | 17.1 / 5.3, 320 kB | 28 / 24, 307 kB |
| LeRobot table-top | 4.8 / 2.7, **33.2 kB** | **2.0 / 0.8**, 67.8 kB | 3.2 / 1.0, 65.1 kB |

Log codes over the clip's own range halve the error near the camera (HO-Cap below 1 m: 0.4-0.8 mm against 1.0 mm;
table-top below 0.5 m: 1.0 against 4.9 mm) and raise it far away (up to 1.9x), and they cost size on noisy sensors (2x on the
table-top data). They do not beat linear codes overall, so linear stays the default and log codes are an option for
near-range work. A fixed range has a larger error than the clip's own on every dataset (and LeRobot's own 10 m end clamps 4.6 %
of the outdoor pixels).

NVENC and NVDEC (RTX 5090, driver 580): `av1_nvenc` has no lossless mode (the driver rejects `-tune lossless` and
QP 0); at QP 1 it changes 4-15 % of the codes, by up to 19, and turns holes into small codes, which become false points
at the camera. NVDEC (`av1_cuvid`) decodes libaom streams to exactly the encoded codes, as rav1d does. For speed, libaom
lossless encodes HO-Cap's 8 cameras of 640x480 at 683 frames/s together on 32 cores, 2.8x realtime.

## TODO: 12-bit and log codes (LeRobot depth)

LeRobot (v0.6.0+) stores depth as lossless 12-bit gray video (`gray12le`, HEVC by default, AV1 optional) with log
codes: `log(d + 3.5 m)` over 0.01-10 m, parameters in `meta/info.json`. Reading it needs:

- [ ] Prove `re_rav1d` decodes 12-bit gray AV1 (profile 2) with exact codes, native and wasm.
- [x] Add a code mode to the archetype: linear (`meter`) or log (`depth_min`, `depth_max`), decoded on the CPU. Add
      `shift` with the LeRobot reader.
- [ ] A LeRobot reader: `videos/observation.images.*_depth` + `info.json` to `DepthVideoStream`. HEVC is transcoded
      at ingest to AV1 12-bit lossless with the same codes (no exact HEVC decode on the web).
- [x] Measure 10-bit linear and log on the same frames and choose the default: linear (above).
- [ ] 12-bit linear and log, and decode time of log codes on iPad (the `F32` upload doubles the texture bytes).

Test data: [`CarolinePascal/depth_dataset_video_20260628_201813`](https://huggingface.co/datasets/CarolinePascal/depth_dataset_video_20260628_201813)
(LeRobot's default format, 640x480, 3,191 frames) and [`lerobot/outdoor-depth`](https://huggingface.co/datasets/lerobot/outdoor-depth)
(raw mm PNG, the source of LeRobot's depth benchmark), plus ARKitScenes 47115416 for our 10-bit baseline.

## Checks

`pixi run -e depth-video-viewer-dev --frozen gate` runs Ruff, pyrefly, vulture, pytest, and
`depth-video-viewer-rust-check` (rustfmt, Clippy `-D warnings`, `cargo test`). The Rust test decodes a 24-frame
32x16 AV1 10-bit stream (`src/testdata/`, made with `encode_av1`) and checks every code, then seeks forward, across
GOPs and backward; store-backed tests cover clears and a lazily loaded recording whose later chunk is not loaded.
