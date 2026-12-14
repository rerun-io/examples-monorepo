# SlamNative: the slam-rs replay on an iPhone or iPad

SlamNative runs the slam-rs VIO natively on iOS (`crates/slam-rs-ios`, CPU or the CubeCL frontend on Metal) over a
clip copied to the device, and writes its run (`result.json`, `poses.csv`) for you to copy back. The clip is a catalog
segment written to disk by the replay CLI with the same reader, so the device needs no network.

## Requirements

- macOS with Xcode, `xcodegen` (`brew install xcodegen`) and rustup with the iOS targets
  (`rustup target add aarch64-apple-ios aarch64-apple-ios-sim`).
- The patched kornia sources: from the workspace root, `pixi run -e kornia-staging kornia-staging-patch-deps`.
- For a device: a paired iPhone or iPad (`xcrun devicectl list devices` prints its UDID) and an Apple team id in
  `apple/Signing.local.xcconfig` (git-ignored): `DEVELOPMENT_TEAM = <team id>`.

## Build and install

```sh
cd packages/slam-rs/apple
scripts/build-install.sh <udid> gpu-wgpu          # Rust library, xcodegen, signed build, install
```

Without a device, check that it builds: `scripts/build-rust.sh gpu-wgpu aarch64-apple-ios-sim`, then
`xcodegen generate` and `xcodebuild -project SlamNative.xcodeproj -scheme SlamNative -destination 'generic/platform=iOS Simulator'
CODE_SIGNING_ALLOWED=NO ARCHS=arm64 SLAM_LIB_DIR=<target>/aarch64-apple-ios-sim/release build`.

## Make a clip, replay it, copy the run back

The clip comes from any catalog that holds the segment (the CLI needs `--features catalog`; see
[crates/slam-rs-cli](../crates/slam-rs-cli/README.md)). For ARKitScenes, use the values of slam.toml's `[arkitscenes]`:

```sh
slam-rs clip --catalog rerun+http://<host>:51235 --dataset dataforge-arkitscenes --segment arkitscenes__40777079 \
  --cameras cam_00 --downscale 3 --imu-noise 0.0036,0.0072,2.55e-06,1.05e-05 --imu-time-shift-ns 0 --out clips/40777079
scripts/push-clip.sh <udid> clips/40777079 arkitscenes
scripts/run-replay.sh <udid> arkitscenes runs/40777079 -backend gpu
```

App arguments (after `--` in `devicectl device process launch`): `-clip <name>` (default `arkitscenes`),
`-backend cpu|gpu|auto`, `-threads n`, `-pace <fps>|max`, `-max_frames n`, `-config <file in Resources>` (default
`mono_phone_config.json`), `-autoquit 1`.
