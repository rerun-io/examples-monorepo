# robocap-live-app

The RoboCap live view on an iPad or iPhone, all in Rerun. On the cap, `robocap-panel` (`:8090`, built in
`packages/robocap-live/crates/robocap-panel`) starts `robocap-live` through `robocap-panel handoff`, writing the
run's `.rrd` (`FileSink`) and serving the same stream on a cap-local gRPC server (`:9877`). The app's Rerun web
viewer reads that server: six 1080p colour cameras, the SLAM rig and trajectory, both hands, the IMU and the
magnetometer.

| Part | What it does |
|---|---|
| `ios/` | `RoboCapLive`, a SwiftUI app: Start/Stop and the cap's state on top (talking to `robocap-panel` on `:8090`), the canonical Rerun web viewer (`WKWebView`, bundled `npm/`) below. `viewer.html` waits for `:9877`, reconnects when the stream ends or stalls, and reports render and decode rates. |
| `scripts/` | `deploy-cap.sh` (copy `robocap-live` + `robocap-panel` to the cap's `/root/robocap-live/test/`), `build-ios.sh` (build and optionally install on the Mac mini via shared `scripts/ios/`). |

```bash
pixi run -e robocap-cross --frozen robocap-live-build-arm      # robocap-live + robocap-panel for the cap
pixi run -e robocap-live --frozen robocap-live-app-deploy-cap --cap b   # from a host with robocap-ssh
pixi run -e robocap-live --frozen robocap-live-app-ios-install
```

The cap's `robocap-live` links Rerun 0.46.1 with `packages/canonical-viewer/patches/rerun-0.46.1-proxy-slow-reader.patch`
(`robocap-live-patch-deps`): a reader that stops reading (a sleeping iPad, a frozen process) skips its oldest messages
instead of blocking the stream, so the file and every other viewer keep going.
