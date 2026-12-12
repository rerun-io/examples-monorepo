# depth-video-viewer

A canonical-viewer extension that shows depth stored as AV1 or H.265 video (`DepthVideoStream`) in the
built-in 2D and 3D spatial views. In 2D the depth is a colormapped image; under a `Pinhole` in 3D it is a depth cloud,
exactly as for `DepthImage`/`EncodedDepthImage`.

It is an out-of-tree extension of the canonical viewer (`packages/canonical-viewer`): the library exports
`EXTENSION`, which adds visualizers to `Spatial2DView` and `Spatial3DView` through `App::extend_view_class`, and
`rerun-canonical` lists it beside gsplat; there is no standalone binary. Rerun's crates come from git tag `0.44.0`
(not on crates.io), redirected to the canonical viewer's patched checkout (`canonical-viewer-prepare`), with a
`[patch.crates-io]` for its unreleased egui. It relies on one of those patches,
`re_view_spatial-0.44.0-pickable-rect-exports.patch` (below, "Hover depth readout").

The Rust archetype, decoder and visualizer and the Python `log.py` are out-of-tree scaffolding for checking depth as
video end to end. They are deleted once `DepthVideoStream` ships in Rerun; the encoder settings, the comparison tool
and the evidence stay here.

## Why an extension

Stock Rerun keeps only 8 bits of 10-bit AV1 luma: rav1d decodes 10-bit streams in every build, and `re_video` then
right-shifts the samples to 8 bits (`decode/av1.rs:295-297`, TODO #7594). This extension decodes with the same crate
(`re_rav1d`) and copies the Y plane as is, so every 10-bit code comes back exact. The codes then go through the same public upload
as `DepthImage` (`gpu_bridge::image_to_gpu`, an `R16Uint` texture), so the pixels equal those of a PNG
`EncodedDepthImage` of the same codes.

## Use

`rerun-canonical` draws `DepthVideoStream` (`pixi run -e canonical-viewer --frozen rerun-canonical -- recording.rrd`).
`tests/test_viewer_pixels.py` (`pixi run -e depth-video-viewer-dev --frozen tests-golden`) checks that it draws the
video pixel-identical to a PNG `EncodedDepthImage` of the same codes, in 2D, as a 3D cloud and beside gsplat splats.

Log from Python with the stock rerun-sdk (`depth_video_viewer/log.py`, `encode.py`):

```python
from depth_video_viewer.encode import LinearCodes, encode_av1, to_codes
from depth_video_viewer.log import DepthVideoProperties, log_depth_video

codes, unit_mm = to_codes(depth_mm)  # (n, h, w) uint16 mm -> linear 10-bit codes and their unit
samples = encode_av1(codes, gop=10)  # one AV1 temporal unit per frame
log_depth_video("world/cam/pinhole/depth_video", samples, times_ns, DepthVideoProperties(LinearCodes(meter=1000.0 / unit_mm)))
```

`tools/make_comparison_rrd.py` builds a test recording from a published millimetre depth layer: raw uint16 mm
(`DepthImage`), the PNG layer as published and the `DepthVideoStream`, with a per-pixel error map |video - raw| in mm
and per-frame max/p99 error plots (the PNG error is zero by construction). Its default blueprint shows raw / PNG /
video in 2D and as 3D clouds from one eye, then the error map and the plot; view names carry bytes per frame and the largest error. It also logs the 10-bit codes
as 16-bit PNG (`depth_codes_png`), which the viewer must draw pixel-identical to the video.

## The archetype

`DepthVideoProperties` defaults to `rr.components.VideoCodec.AV1`. For H.265, set `codec=rr.components.VideoCodec.H265`
and supply Annex B access units in presentation order without B-frames. Playback requires native FFmpeg.
`LinearCodes(meter=...)` and `LogCodes(depth_min, depth_max)` reserve zero for missing depth.
`LeRobotCodes(depth_min, depth_max, shift, use_log)` maps zero to the minimum. Always include `shift`, even
when zero. Logarithmic and LeRobot mappings use metres for `depth_range`.

For segmentation, `EncodedSegmentationImage` carries individual PNG masks and `SegmentationVideoStream`
carries lossless AV1 or H.265 class IDs. Both use the annotation context for class colours.

`DepthVideoStream` uses built-in component types: `codec` (`VideoCodec`, required, AV1 or H265), `sample`
(`VideoSample`, one sample per frame), `meter` (`DepthMeter`, defaults to 1000 codes per metre for linear streams), `colormap`
(default: Rerun's depth colormap), `depth_range` (`ValueRange` in codes for linear depth, default `[0, 2^bit_depth - 1]`), `point_fill_ratio`
(`FillRatio`; default 1), `magnification_filter` (`MagnificationFilter`; default nearest, as for `DepthImage`) and
`color_reference` (`EntityPath`, below). The descriptors are those of the in-tree prototype,
`rerun.archetypes.DepthVideoStream` / `DepthVideoStream:<field>`, so one recording works in both viewers.

As for the built-in depth archetypes, the defaults are component fallbacks (`register_fallbacks`) and the archetype is in
the viewer's reflection (`App::add_archetype_reflection`): the selection panel shows each value in effect and offers the
editors of `meter`, `colormap`, `depth_range`, `point_fill_ratio` and `magnification_filter`, and blueprint overrides of
them apply.

**Colour from a registered image.** `color_reference` names an entity whose `VideoStream` is registered to the depth
(same camera, same pixel grid up to a scale), following Rerun's `VideoFrameReference::video_reference` idiom. The 3D
cloud then takes each point's colour from that frame at the same time instead of the colormap; 2D keeps the colormap.
The frame is the one at the depth sample's time (not the cursor's: the streams may differ in rate), from the viewer's
`VideoStreamCache` through a player per depth entity and colour video, so neither a 2D view of the same video at the
cursor nor a second depth stream coloured by the same video makes them seek each other. Loading, retries and buffering
follow Rerun's video visualizer; while the colour decoder is behind (after a seek), the cloud keeps the colormap rather
than paint an older frame. A frame within the decoder's tolerance (a few frames off while it catches up) is drawn, as
Rerun's video visualizer draws it, so playback does not flash to the colormap. The cloud draws with `src/color_cloud.rs` + `shader/color_depth_cloud.wgsl`, a
port of Rerun's depth-cloud renderer with one colour texture added (its `TODO(cmc): albedo textures`), registered with
the extension; clouds without a reference keep Rerun's renderer. Until the colour frame has decoded, the cloud uses
the colormap. The selection panel switches it per view: its "Color reference" dropdown offers "Colormap" and every
video stream in the recording, and the choice is a blueprint override. A recording can carry the reference in its own small layer (one static row per depth entity), so a
published depth layer gains colour without being rewritten.

Encoding (`encode.py`): libaom with `lossless=1`, so every code comes back exact; a fast `realtime` preset
(`cpu-used 8`), since a lossless stream decodes to the same codes at any preset, only its size changes; a fixed GOP (`-g` and
`-keyint_min`, default 10), so a seek decodes at most that many samples; `gray10le` input in full range, so no
limited-range scaling touches the codes. Codes are linear in depth with a per-recording unit, `meter = 1000 / unit_mm`;
code 0 means no depth, so depths below half a unit are rejected (`to_codes`).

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

- **Hover depth readout in 3D**: the 3D tooltip finds depth clouds through the stock depth visualizers' own output type
  (`DepthImageVisualizerOutput`, looked up by their identifiers), so hovering the cloud shows the entity and pixel but no
  depth value. 2D has the full readout (below); a 3D one needs a larger Rerun patch.
- **Auto-framing in 3D**: the 3D views ignore the depth cloud when they frame the scene; set `EyeControls3D`. In 2D the
  depth frame counts in the scene bounds (below).
- **Typed SDK archetype**: no generated Python/C++ `DepthVideoStream`; the helper logs built-in components under the
  archetype's descriptors.
- **Stock viewer**: recordings render only in this binary; the stock viewer ignores the entity.
- **Draw order in 2D**: the 2D views rank layers from a fixed list of built-in visualizers
  (`re_view_spatial::visualizers_processing_draw_order`), so `DepthVideoStream` has no `draw_order` field. It reads the
  public ranking and sits behind every ranked layer, as `DepthImage`'s default draw order does; placing it between
  built-in layers needs a hook in Rerun.
- **Smaller differences from `DepthImage`**: the default depth range is the stream's full code range, not the frame's
  data range (our codes already span the capture's depth); a visible time range shows one sample, not several; the 2D
  view heuristics (splitting images by size) and bounds-driven defaults (image plane distance, axis length) do not
  count the depth video. The automatic opacity of overlaid images does, in 2D (below).
- **Shared video machinery**: the depth decodes in this crate (no decode-ahead thread or video error UI); only the
  `color_reference` frames come from the viewer's video cache.
- **Web**: the stock web viewer decodes through WebCodecs, which gives 8-bit RGBA. The canonical web build runs the
  same `re_rav1d` decoder in wasm instead and gets the same exact codes (`packages/canonical-viewer`). The in-tree
  branch has no web path.

## Hover depth readout

In 2D the visualizer hands its rectangle to the view as a stock `PickableTexturedRect` inside the
`SpatialViewVisualizerData` it attaches to its output, with the decoded codes as a CPU `ImageInfo` of kind depth, as
`DepthImage` does. The view then treats it like a PNG `EncodedDepthImage` of the same codes: hovering shows the
tooltip (entity path, zoomed patch, "Position", "Depth" = code / meter, "Val" = the 10-bit code), clicking selects the
entity, hovering projects the depth into linked 3D views, and the depth frame counts in the 2D scene bounds (no "No data
available." overlay when it is the only content). The types are `pub(crate)` or in a private module in Rerun 0.44, so
the canonical viewer exports them (`re_view_spatial-0.44.0-pickable-rect-exports.patch`).

Because the view now counts a depth image, a colour image or video in the **same 2D view** drops to 50 % opacity by
default, as it does over a PNG depth image (stock `fallback_opacity_for_image_kind`: colour is 0.5 when the view drew a
depth image in the last frame; a segmentation image is 0.5 beside any colour or depth image). Before this change the
colour video stayed opaque and hid the depth. This is stock parity and intended. A view that must keep the colour opaque
sets `opacity` on it or leaves the depth out of that view (the dataforge camera panes keep colour and depth in separate
panes). Before/after, one 2D view with an AV1 colour video and the depth video
([released canonical_015a91b_8](https://artifacts.ilish-ruler.ts.net/depth-video-hover/opacity-video-and-depth-video-before-fleet-canonical_015a91b_8.png),
[this change](https://artifacts.ilish-ruler.ts.net/depth-video-hover/opacity-video-and-depth-video-after-branch.png),
tailnet-only).

Test: `tests/test_viewer_hover.py` (golden) runs rerun-canonical headless with the depth alone in a 2D view (no other
entity, no visual bounds) and drives it through `rerun-canonical mcp` (egui toolset over stdio). It hovers a source
pixel at frame 3 (first GOP) and at frame 12 (after a seek into the second GOP) and requires the video's tooltip to
equal the PNG recording's (Position, Depth, Val; Val = the logged code), with no "No data available.". Against the
released `canonical_015a91b_8` it fails: no tooltip, and the view shows "No data available.".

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

## LeRobot depth

`tools/import_lerobot_depth.py` reads a LeRobot v3 HEVC video and its mapping from `meta/info.json`.
It re-encodes 12-bit luma losslessly without B-frames. Copy mode requires an initial keyframe and
at most 1,000 samples per GOP. The importer checks every recovered code and reports a separate
difference in millimetres across all 4,096 codes. This compares LeRobot float32 arithmetic with a
Python implementation of the viewer's float64 formula rounded to float32.

The importer includes RGB only for a declared single episode when both first files span the whole
episode with matching frame rates and presentation timestamps. Otherwise it skips the RGB candidate
and prints the reason. A short preview alone cannot establish alignment across feature files.

Remaining work

- [ ] Prove `re_rav1d` decodes 12-bit gray AV1 (profile 2) with exact codes, native and wasm.
- [ ] Measure 10-bit linear, 12-bit linear and 12-bit log on the same frames (size, error in mm, decode time; native
      and iPad), then choose the default for our own encodes. `encode.py` already uses libaom, which writes 12-bit.

Test data: [`CarolinePascal/depth_dataset_video_20260628_201813`](https://huggingface.co/datasets/CarolinePascal/depth_dataset_video_20260628_201813)
(LeRobot's default format, 640x480, 3,191 frames) and [`lerobot/outdoor-depth`](https://huggingface.co/datasets/lerobot/outdoor-depth)
(raw mm PNG, the source of LeRobot's depth benchmark), plus ARKitScenes 47115416 for our 10-bit baseline.

## Checks

`pixi run -e depth-video-viewer-dev --frozen gate` runs Ruff, pyrefly, vulture, pytest, and
`depth-video-viewer-rust-check` (rustfmt, Clippy `-D warnings`, `cargo test`). The Rust test decodes a 24-frame
32x16 AV1 10-bit stream (`src/testdata/`, made with `encode_av1`) and checks every code, then seeks forward, across
GOPs and backward; store-backed tests cover clears and a lazily loaded recording whose later chunk is not loaded.
