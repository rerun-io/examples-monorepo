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
  streams use `NVENC_GUARD` = 32: the largest code a hole became on real depth was 18 (linear codes, outdoor) and
  12 (log codes, QP 1-4), and 22 on a synthetic noise band.

Log codes decode on the CPU: a table of the 1024 depths computed in float64 (libm `ln`/`exp`, as the Python reference
`LogCodes.metres_per_code`) and rounded once to `f32`, so every decoded depth is the `f32` nearest the float64 reference
(`codes::tests` checks values the Python encoder printed). Rerun's depth shaders only scale samples linearly; decoding
there would need a patch to both the rectangle and the depth-cloud shader, WGSL's `exp` is not exact, and the CPU table
costs one lookup per pixel per decoded frame. The texture is `F32`, twice the bytes of the `U16` codes.

### Defaults: libaom lossless, log codes 0.1-20 m, shift 0

MEASUREMENTS_DEFAULTS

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
