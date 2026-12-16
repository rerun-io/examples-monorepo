# slam-rs on iPad and iPhone

Two native iOS apps (`project.yml`, generated with XcodeGen) powered by `crates/slam-rs-ios` (CPU estimator + CubeCL/Metal GPU frontend + direct `rerun+http` catalog reader with Apple VideoToolbox hardware AV1/H.264/H.265 decode + loop closing/GBA backend):

- **`SlamViewer`** (`com.emve.SlamViewer`): `slam-rs` + the canonical native Rerun viewer (`librerun_ios.a`) in one process, supporting two modes:
  1. **Live:** mono-inertial on the iPad's rear wide camera (`1920x1440` luma area-downscaled 3x to `640x480`, attached camera intrinsics / cached ARKit K, single-AF lock, 1/250 s max exposure) + CoreMotion raw 100 Hz gyro & accelerometer, either **`slam-rs only`** (`AVFoundation`, no ARKit load) or **side-by-side with `ARKit`** (`ARSession` frames + live SE(3)/Sim(3) drift readout). Records each run as an `ipad-live` 5-layer dataforge segment (`base`, `video_wide` H.264, `sensor_metadata`, `trail`, `slam_rs`) with gravity-upright rotation.
  2. **Catalog streaming:** reads any `exoego:v2` segment directly over `rerun+http` on the device (`slam_rs::catalog::reader`, plain HTTP/2 channel, no host proxy) with pipelined VideoToolbox hardware AV1/H.264/H.265 decoding. Supports stereo-inertial (`dataforge-euroc-small / euroc__MH_01_easy`), mono-inertial (`dataforge-arkitscenes-small / arkitscenes__41126458`), and custom segments.
  - Both modes render live on the iPad (3D trajectory, sparse landmark map, camera frustum, 2D tracked keypoints, IMU plots) and can simultaneously stream to an **external Rerun viewer** (`rerun+http://<host>:<port>/proxy`) via the Settings sheet or `-external_viewer <host:port>`.
- **`SlamNative`** (`com.emve.SlamNative`): headless benchmark & telemetry runner over direct `rerun+http` catalog segments or local clip directories (`result.json` with full stage breakdown + `poses.csv`).

## Requirements

- macOS with Xcode, `xcodegen` (`/opt/homebrew/bin/xcodegen`), and rustup 1.98+ with `aarch64-apple-ios` and `aarch64-apple-ios-sim`.
- Patched kornia crates (`pixi run -e kornia-staging kornia-staging-patch-deps`).
- `apple/Signing.local.xcconfig` (`DEVELOPMENT_TEAM = <team id>`, git-ignored).
- Canonical `librerun_ios.a` for `SlamViewer` (`RERUN_IOS_LIB=<path>`, or default prebuilt path on the Mac mini).

## Build and install

```sh
cd packages/slam-rs/apple

# SlamViewer (in-app native Rerun viewer + Live + Direct Catalog streaming)
scripts/build-viewer.sh <device udid>
scripts/build-viewer.sh sim <booted simulator udid>

# SlamNative (headless benchmark runner)
scripts/build-install.sh <device udid> gpu-wgpu,backend,catalog
scripts/build-install.sh sim <booted simulator udid> gpu-wgpu,backend,catalog
```

## Quick how-to on the iPad

1. Open **SLAM Viewer** on the iPad.
2. **Live mode:** choose `Live` (toggle `+ ARKit` to compare against ARKit side-by-side), tap **Start**, hold still 0.5 s for gravity orientation, then walk around — trajectory, 3D map, and 2D keypoints update live at 60 fps.
3. **Catalog streaming:** choose `Catalog`, pick `EuRoC MH_01` (stereo) or `ARKit 41126458` (mono) — or tap the sliders button to enter any `rerun+http` catalog host, dataset, and segment — then tap **Start**.
4. **Stream to an external Rerun viewer:** tap the sliders button, enter `<host>:<port>` (e.g. `my-mac.ts.net:9876`) under *Optional External Rerun Viewer*, and tap **Start**.
5. **Unattended CLI launches (`devicectl`):**
   ```sh
   # Live (slam-rs only or + ARKit)
   xcrun devicectl device process launch --terminate-existing --device <udid> com.emve.SlamViewer -- \
     -auto live -arkit 1 -backend gpu -threads 1 -duration_s 30

   # Direct rerun+http catalog streaming (+ optional external viewer)
   xcrun devicectl device process launch --terminate-existing --device <udid> com.emve.SlamViewer -- \
     -auto catalog -preset euroc -catalog pablo-dl-server.ilish-ruler.ts.net:51235 \
     -external_viewer pablo-dl-server.ilish-ruler.ts.net:9879 -backend gpu -threads 1 -pace 60

   # Headless SlamNative direct catalog benchmark
   xcrun devicectl device process launch --console --device <udid> com.emve.SlamNative -- \
     -catalog pablo-dl-server.ilish-ruler.ts.net:51235 -dataset dataforge-euroc-small \
     -segment euroc__MH_01_easy -downscale 1 -config euroc_config.json \
     -backend gpu -threads 1 -pace max -autoquit 1
   ```
