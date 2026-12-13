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
