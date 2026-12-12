# robocap-live-app

The RoboCap live view on an iPad or iPhone, all in Rerun. On the cap, one Rerun stream from `robocap-live` writes the
run's `.rrd` (a `FileSink`) and serves the same stream on a cap-local gRPC server (`:9877`). The app's Rerun web viewer
reads that server: six 1080p colour cameras, the SLAM rig and trajectory, both hands, the IMU and the magnetometer.

| Part | What it does |
|---|---|
| `go/cmd/robocap-live-ctl` | Run control on the cap (`:8091`, beside the stock `robocap-panel` on `:8090`). A start runs `robocap-live` through `robocap-panel handoff`, with `--save` and `--grpc-server-port 9877`; `/api/status` is the panel's status plus the run. |
| `ios/` | `RoboCapLive`, a SwiftUI app: Start/Stop and the cap's state on top, the canonical Rerun web viewer (WKWebView, bundled `npm/`) below. `viewer.html` waits for `:9877`, reconnects when the stream ends or stalls, and reports render and decode rates (`rrprobe.js`). |
| `scripts/` | `build-ctl.sh` (host + linux-arm64), `deploy-cap.sh` (copy to the cap's `/root/robocap-live/test/`), `build-ios.sh` (build and install on the Mac mini). |

```bash
pixi run -e robocap-live-app-dev --frozen gate                 # build the ctl, go vet + go test
pixi run -e robocap-cross --frozen robocap-live-build-arm      # robocap-live for the cap
pixi run -e robocap-live-app --frozen robocap-live-app-deploy-cap --cap b   # from a host with robocap-ssh
pixi run -e robocap-live-app --frozen robocap-live-app-ios-install
```

The cap's `robocap-live` links Rerun 0.44.0 with `packages/canonical-viewer/patches/rerun-0.44.0-proxy-slow-reader.patch`
(`robocap-live-patch-deps`): a reader that stops reading (a sleeping iPad, a frozen process) skips its oldest messages
instead of blocking the stream, so the file and every other viewer keep going.
