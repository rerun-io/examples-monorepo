# WebKit: iPad, iPhone, Safari

Rerun (0.44 through 0.46) picks the web backend by user agent and sends every WebKit browser to WebGL, and iPadOS Safari sends the
Mac user agent. On WebGL gsplat falls back to its non-compute renderer: the console warns "Gaussian compute fallback:
... requires eight storage buffers ...", the view says "using the native Gaussian renderer", and ASOG draws speckled.
The canonical `webkit-webgpu` patch (README "Rerun patches", PR #876) gives WebGPU back to iPadOS and iOS by testing
`window.safari`, which only desktop Safari has.

Expected backends: iPadOS and iOS Safari with WebGPU get WebGPU; desktop Safari stays on WebGL; Safari 17 (iPad 6th
gen) has no WebGPU, so WebGL and the fallback are correct there. `renderer=webgpu` in the viewer URL requests WebGPU
for a manual check.

Prove a WebKit change from cheap to real:

1. `packages/canonical-viewer/tests/test_webkit_backend.py` (integration, macOS only): Playwright WebKit on a
   `canonical-viewer-web-build` output in `CANONICAL_WEB_VIEWER_DIR`. It deletes `window.safari` to stand in for
   iPadOS. Red without the patch, green with it.
2. Simulators: the iOS simulator tools.
3. Real devices on USB at `pablos-mac-mini`, through the ios-device-control skill: iPad mini 8 (iPad19,2, Developer
   Mode on) for WebGPU, iPad 6th gen (iPad7,5, iPadOS 17.7.11, Developer Mode off) for WebGL. Console logs through
   `pymobiledevice3 webinspector` need Safari's Web Inspector and Remote Automation on; screenshots need Developer
   Mode and a mounted DDI, so ask Pablo before you enable Developer Mode on the iPad 6th gen.

Done: the Playwright test is green; on the iPad mini 8 the splats draw with compute (no "Gaussian compute fallback"
in the console, a screenshot of clean ASOG); the iPad 6th gen shows the expected WebGL fallback, not a blank view.
