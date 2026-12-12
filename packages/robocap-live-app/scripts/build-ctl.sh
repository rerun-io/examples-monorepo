#!/usr/bin/env bash
# Build robocap-live-ctl (static, CGO_ENABLED=0) for this host and for the cap (linux-arm64) into bin/.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$here/go"
mkdir -p "$here/bin"
CGO_ENABLED=0 go build -trimpath -o "$here/bin/robocap-live-ctl" ./cmd/robocap-live-ctl
CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -trimpath -o "$here/bin/robocap-live-ctl-arm64" ./cmd/robocap-live-ctl
ls -lh "$here/bin/robocap-live-ctl" "$here/bin/robocap-live-ctl-arm64"
