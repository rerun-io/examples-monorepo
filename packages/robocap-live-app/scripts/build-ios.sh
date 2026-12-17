#!/usr/bin/env bash
# Sync ios/ and shared scripts/ios/ to the Mac mini, stage the canonical Rerun web viewer + phone blueprint,
# generate the phone layout .rbl (dataforge env), build via xcodegen + shared scripts/ios/signing.sh (login keychain or Paseo GUI session), and optionally install.
# Usage: scripts/build-ios.sh [--sim] [--install] [--debug|--release]
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd "$here/../.." && pwd)
MAC_HOST=${MAC_HOST:-mac-mini}
MAC_DIR=${MAC_DIR:-/Volumes/cvbuild/robocap-ipad}
IPAD_UDID=${IPAD_UDID:-${IOS_DEVICE_UDID:-}}
# Mirror the repo layout under MAC_DIR: ios/project.yml includes ../../../scripts/ios/ats.json.
IOS_DIR="$MAC_DIR/packages/robocap-live-app/ios"
VIEWER_NPM=${VIEWER_NPM:-$here/../canonical-viewer/target/web/npm}
CONFIG=Release INSTALL=0 SIM=0
for arg in "$@"; do
    case "$arg" in
        --install) INSTALL=1 ;; --debug) CONFIG=Debug ;; --release) CONFIG=Release ;; --sim) SIM=1 ;;
        *) echo "unknown arg: $arg" >&2; exit 2 ;;
    esac
done
if [[ "${NO_INSTALL:-0}" == "1" ]]; then
    INSTALL=0
fi
if (( ! SIM )) && [[ -z "$IPAD_UDID" ]]; then
    echo "error: set IPAD_UDID=<device udid> for device builds (or pass --sim for an unsigned simulator build)" >&2
    exit 2
fi
if [[ ! -f "$VIEWER_NPM/re_viewer_bg.wasm" || ! -f "$VIEWER_NPM/index.js" ]]; then
    echo "missing canonical web viewer bundle in $VIEWER_NPM (expected index.js + re_viewer_bg.wasm)." >&2
    echo "build it with: pixi run -e canonical-viewer-web --frozen canonical-viewer-web-build <stock-0.46.1-dir> packages/canonical-viewer/target/web" >&2
    echo "or pass VIEWER_NPM=/path/to/web/npm" >&2
    exit 1
fi

# The phone layout comes from dataforge's build_phone_blueprint on every build (viewer.html opens it when layout=phone).
phone_rbl="$here/ios/build/robocap-phone.rbl"
rm -f "$phone_rbl"
pixi run --manifest-path "$repo/pixi.toml" -e dataforge --frozen robocap-phone-blueprint "$phone_rbl"
if [[ ! -s "$phone_rbl" ]]; then
    echo "error: robocap-phone-blueprint wrote no $phone_rbl" >&2
    exit 1
fi

ssh "$MAC_HOST" "mkdir -p '$IOS_DIR/Resources/viewer/npm' '$IOS_DIR/build' '$MAC_DIR/scripts/ios'"
rsync -a "$repo/scripts/ios/" "${MAC_HOST}:${MAC_DIR}/scripts/ios/"
rsync -av --delete --exclude 'build/' --exclude '*.xcodeproj/' --exclude 'Info.plist' \
    --exclude 'Signing.local.xcconfig' --exclude 'Resources/viewer/npm/' --exclude 'Resources/viewer/robocap-phone.rbl' \
    "$here/ios/" "${MAC_HOST}:${IOS_DIR}/"
rsync -a "$phone_rbl" "${MAC_HOST}:${IOS_DIR}/Resources/viewer/robocap-phone.rbl"
rsync -a --delete "$VIEWER_NPM/" "${MAC_HOST}:${IOS_DIR}/Resources/viewer/npm/"

ssh "$MAC_HOST" "bash -lc '
set -euo pipefail
export PATH=\"\$HOME/.local/bin:\$HOME/.pixi/bin:/opt/homebrew/bin:\$PATH\"
source \"$MAC_DIR/scripts/ios/signing.sh\"
cd \"$IOS_DIR\"
if (( $SIM )); then
    : > Signing.local.xcconfig
    xcodegen generate
    ios_xcodebuild_unsigned \"$IOS_DIR/build/dd\" \
        -project RoboCapLive.xcodeproj -scheme RoboCapLive -configuration \"$CONFIG\" \
        -destination \"generic/platform=iOS Simulator\"
else
    ios_ensure_signing \"$IOS_DIR\"
    xcodegen generate
    ios_xcodebuild_signed \"$MAC_DIR\" \"$IOS_DIR\" \"$IOS_DIR/build/dd\" robocap-ios-build com.emve.RoboCapLive \
        -project RoboCapLive.xcodeproj -scheme RoboCapLive -configuration \"$CONFIG\" \
        -destination \"id=$IPAD_UDID\" -derivedDataPath build/dd -allowProvisioningDeviceRegistration
fi
'"
if (( INSTALL && ! SIM )); then
    ssh "$MAC_HOST" "xcrun devicectl device install app --device '$IPAD_UDID' '$IOS_DIR/build/dd/Build/Products/${CONFIG}-iphoneos/RoboCapLive.app'"
fi
