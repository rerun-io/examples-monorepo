# depth-video-viewer

Canonical-viewer extension (Rerun `0.46.1`) adding two archetypes to 2D and 3D spatial views:

- **`DepthVideoStream`**: 10-bit AV1 (native + web) and 12-bit H.265 (native) luma depth streams decoded losslessly into `L16` / `F32` textures (linear, log, or LeRobot mappings), with optional `color_reference` RGB point-cloud coloring.
- **`EncodedSegmentationImage`**: lossless grayscale or indexed PNG class-ID masks rendered through Rerun's `AnnotationContext` with `opacity` and `draw_order`.

## Logging & Tools

```python
from depth_video_viewer.encode import LinearCodes, encode_av1, to_codes
from depth_video_viewer.log import DepthVideoProperties, log_depth_video

codes, unit = to_codes(depth_mm)
log_depth_video("camera/depth", encode_av1(codes), times_ns, DepthVideoProperties(LinearCodes(1000.0 / unit)))
```

- `tools/make_comparison_rrd.py`: compares raw `DepthImage`, PNG `EncodedDepthImage`, and AV1 `DepthVideoStream`.
- `tools/import_lerobot_depth.py`: imports LeRobot 12-bit HEVC depth into an optimized `.rrd` with lossless round-trip verification.
- Tests: `pixi run -e depth-video-viewer-dev --frozen gate` (unit + integration), `tests-golden` (pixel goldens on `rerun-canonical`).

## Log against linear codes (why linear is the default)

Measured 2026-11-30: lossless libaom, 10 bits, the same frames each way. Each cell gives the error against the source
as p99 / RMS in mm, then kB per frame. Rows and scripts: NAS scratch `depth-video-log/results/`.

| Data | linear (unit = max / 1023) | log, the clip's own min-max | log, fixed 0.1-20 m |
|---|--:|--:|--:|
| ARKitScenes 47115416 `arkit_depth` (256x192, 1.4-6.1 m) | **4.7 / 2.7**, 11.7 | 4.6 / 1.9, 13.2 | 10.0 / 4.1, 10.5 |
| HO-Cap subject_5 20231027_112303, one camera (640x480, 0.5-2.0 m) | **1.0 / 0.6**, 33.7 | 1.5 / 0.6, 33.5 | 4.8 / 1.9, 26.1 |
| `lerobot/outdoor-depth` (1280x720, 1.2-14 m) | **15.7 / 9.3**, 247 | 17.1 / 5.3, 320 | 28 / 24, 307 |
| `CarolinePascal/depth_dataset_video_20260628_201813` (640x480, 0.26-1.6 m) | 4.8 / 2.7, **33.2** | **2.0 / 0.8**, 67.8 | 3.2 / 1.0, 65.1 |

Log codes over the clip's own range halve the error near the camera (HO-Cap below 1 m: 0.4-0.8 mm against 1.0 mm;
table-top below 0.5 m: 1.0 mm against 4.9 mm). Far away, the error is up to 1.9x larger, and on noisy sensors the
files are up to 2x larger. Log codes do not beat linear codes overall, so `LogCodes` is an option for near-range work.

NVENC and NVDEC (RTX 5090, driver 580): `av1_nvenc` has no lossless mode. At QP 1 it changes 4-15 % of the codes, by up
to 19, and turns holes into small codes, which show as false points at the camera. NVDEC (`av1_cuvid`) decodes libaom
streams to exactly the encoded codes. libaom lossless encodes HO-Cap's 8 cameras (640x480) at 683 frames/s on 32 cores,
2.8x realtime.
