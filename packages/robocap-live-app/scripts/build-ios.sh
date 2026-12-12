#!/usr/bin/env bash
# Sync ios/ to the Mac mini, stage canonical Rerun web viewer + phone blueprint,
# build via xcodegen + xcodebuild in an Aqua Paseo terminal (login keychain signing),
# and optionally install. Usage: scripts/build-ios.sh [--install] [--debug|--release]
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MAC_HOST=${MAC_HOST:-mac-mini}
MAC_DIR=${MAC_DIR:-/Volumes/cvbuild/robocap-ipad/ios}
IPAD_UDID=${IPAD_UDID:-00008160-001E28D011400036}
PHONE_RBL=${PHONE_RBL:-$here/ios/Resources/viewer/robocap-phone.rbl}
VIEWER_NPM=${VIEWER_NPM:-$here/../canonical-viewer/target/web/npm}
CONFIG=Release INSTALL=0
for arg in "$@"; do
    case "$arg" in
        --install) INSTALL=1 ;; --debug) CONFIG=Debug ;; --release) CONFIG=Release ;;
        *) echo "unknown arg: $arg" >&2; exit 2 ;;
    esac
done
if [[ ! -f "$VIEWER_NPM/re_viewer_bg.wasm" || ! -f "$VIEWER_NPM/index.js" ]]; then
    echo "missing canonical web viewer bundle in $VIEWER_NPM (expected index.js + re_viewer_bg.wasm)." >&2
    echo "build it with: pixi run -e canonical-viewer-web --frozen canonical-viewer-web-build <stock-0.44.0-dir> packages/canonical-viewer/target/web" >&2
    echo "or pass VIEWER_NPM=/path/to/web/npm" >&2
    exit 1
fi

ssh "$MAC_HOST" "mkdir -p '$MAC_DIR/Resources/viewer/npm' '$MAC_DIR/build'"
rsync -av --delete --exclude 'build/' --exclude '*.xcodeproj/' --exclude 'Info.plist' \
    --exclude 'Signing.local.xcconfig' --exclude 'Resources/viewer/npm/' --exclude 'Resources/viewer/robocap-phone.rbl' \
    "$here/ios/" "${MAC_HOST}:${MAC_DIR}/"
[[ -f "$PHONE_RBL" ]] && rsync -a "$PHONE_RBL" "${MAC_HOST}:${MAC_DIR}/Resources/viewer/robocap-phone.rbl" || true
rsync -a --delete "$VIEWER_NPM/" "${MAC_HOST}:${MAC_DIR}/Resources/viewer/npm/"

ssh "$MAC_HOST" "bash -lc '
set -euo pipefail
export PATH=\"\$HOME/.local/bin:\$HOME/.pixi/bin:/opt/homebrew/bin:\$PATH\"
cd \"$MAC_DIR\"
[[ -f Signing.local.xcconfig ]] || cp /Volumes/srprof/ios-native/repo/ios-native/Signing.local.xcconfig Signing.local.xcconfig
xcodegen generate
rm -f build/xcodebuild.log build/xcodebuild.rc
printf \"#!/bin/zsh\ncd %q && xcodebuild -project RoboCapLive.xcodeproj -scheme RoboCapLive -configuration %s -destination id=%s -derivedDataPath build/dd -allowProvisioningUpdates -allowProvisioningDeviceRegistration build > build/xcodebuild.log 2>&1; echo \\\$? > build/xcodebuild.rc\n\" \"$MAC_DIR\" \"$CONFIG\" \"$IPAD_UDID\" > build/run-build.sh
TID=\$(paseo terminal create --cwd \"$MAC_DIR\" --name robocap-ios-build --json | python3 -c \"import sys,json; print(json.load(sys.stdin)[\\\"id\\\"])\")
trap \"rc=\\\$?; paseo terminal kill \$TID >/dev/null 2>&1 || true; exit \\\$rc\" EXIT
paseo terminal send-keys \"\$TID\" \"bash $MAC_DIR/build/run-build.sh\" Enter
while [[ ! -f build/xcodebuild.rc ]]; do sleep 2; done
RC=\$(cat build/xcodebuild.rc); tail -n 60 build/xcodebuild.log
[[ \"\$RC\" == 0 ]] || { grep -E \"error:|BUILD FAILED\" build/xcodebuild.log | tail -n 30 || true; exit \"\$RC\"; }
'"
if (( INSTALL )); then
    ssh "$MAC_HOST" "xcrun devicectl device install app --device '$IPAD_UDID' '$MAC_DIR/build/dd/Build/Products/${CONFIG}-iphoneos/RoboCapLive.app'"
fi
