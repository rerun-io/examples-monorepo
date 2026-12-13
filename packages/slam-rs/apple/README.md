# slam-rs on iPad and iPhone

Two Xcode apps (`project.yml`, generated with XcodeGen):

- **SlamNative**: slam-rs replays a clip on the device and writes its run. No viewer.
- **SlamViewer**: slam-rs and the canonical Rerun viewer in one app. *Replay* plays a clip; *Live* runs slam-rs on the
  camera and the IMU, alone or side by side with ARKit. The viewer shows the run while it records.

slam-rs runs as the static library of `crates/slam-rs-ios` (Rust, CPU estimator, wgpu/Metal frontend). The viewer is
the canonical viewer (`packages/canonical-viewer`, crate `rust/crates/ios`): every Rerun patch and every extension of
the desktop and web builds, plus the iOS patches (registry: "Rerun patches" in `packages/canonical-viewer/README.md`).

## Requirements

- A Mac with Xcode, XcodeGen (`/opt/homebrew/bin/xcodegen`) and a signing identity. The scripts run there; they start
  `xcodebuild` in a paseo terminal, because only the Aqua session can unlock the login keychain to sign.
- `Signing.local.xcconfig` (team id), copied from `/Volumes/cvbuild/robocap-ipad/ios/` when absent.
- The device paired with that Mac (`xcrun devicectl list devices`), unlocked, Developer Mode on.
- Rust 1.98 with the `aarch64-apple-ios` and `aarch64-apple-ios-sim` standard libraries: the `canonical-viewer-ios`
  pixi environment, or the Mac mini's rustup (`/Volumes/cvbuild/rustup`, toolchain `1.98.1`).

## Build and install

```bash
# The canonical viewer as librerun_ios.a (device or simulator).
pixi run -e canonical-viewer-ios canonical-viewer-ios-build device
pixi run -e canonical-viewer-ios canonical-viewer-ios-build sim

# SlamViewer: builds slam-rs-ios and librerun_ios.a, links, signs and installs.
scripts/build-viewer.sh <device udid>
scripts/build-viewer.sh sim <booted simulator udid>
NO_INSTALL=1 scripts/build-viewer.sh <device udid>     # build only (the device is in use)
RERUN_IOS_LIB=<path> scripts/build-viewer.sh ...        # link a prebuilt viewer library

# SlamNative (replay only).
scripts/build-install.sh <device udid>
```

Do not install while a run is in progress: the install ends the app.

## Use

Open SlamViewer. The bar at the top has *Replay | Live*, the *with ARKit* toggle and *Start/Stop*.

- **Live**: hold the device still for half a second at *Start*: the app reads the orientation from gravity and keeps
  the layout for the run. Then move it; until slam-rs has enough motion the bar says "initializing - move the iPad".
  With ARKit on, ARKit runs beside slam-rs and the bar shows the drift between them.
- **Replay**: push a clip first (`scripts/push-clip.sh`), then *Start*.
- Unattended: `xcrun devicectl device process launch --device <udid> com.emve.SlamViewer -- -auto live -arkit 1 -duration_s 30`.
  Launch detached; `--console` with a timeout kills the app when the timeout ends.

Each live run is a folder `Documents/runs/live-<slam|arkit>-<stamp>/`: a dataforge segment of dataset `ipad-live`
(one `.rrd` per layer: `base`, `video_wide`, `sensor_metadata`, `trail`, `slam_rs`) and `log.txt`.

## Pull runs

From dl-server (the Mac copies the runs out of the app's container and streams them here):

```bash
pixi run -e slam-rs-dev --frozen python packages/slam-rs/apple/host/pull_runs.py
```

It prints one row per new run (tracked frames, fps, track time, ARKit drift) from the `slam_rs` layer's summary.
To open a run, register its layer files on a catalog with their layer names, or open the `.rrd` files in the viewer.
