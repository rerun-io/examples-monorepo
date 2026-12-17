#!/usr/bin/env bash
# Sync ios/ and shared scripts/ios/ to the Mac mini, stage the canonical Rerun web viewer + screen layouts,
# generate the screen layouts (dataforge env), build via xcodegen + shared scripts/ios/signing.sh (login keychain or Paseo GUI session), and optionally install.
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

# The screen layouts come from dataforge (blueprints.ScreenShape) on every build; the app opens robocap-<shape>.rbl for each
# shape its selector (scripts/ios/ScreenShape.swift) can return, so every one of those files must exist.
layouts_dir="$here/ios/build/layouts"
rm -rf "$layouts_dir"
pixi run --manifest-path "$repo/pixi.toml" -e dataforge --frozen robocap-layouts "$layouts_dir"
mapfile -t shapes < <(sed -nE 's/^ *case [A-Za-z]+ = "([^"]+)".*/\1/p' "$repo/scripts/ios/ScreenShape.swift")
(( ${#shapes[@]} > 0 )) || { echo "error: no shapes in scripts/ios/ScreenShape.swift" >&2; exit 1; }
for shape in "${shapes[@]}"; do
    [[ -s "$layouts_dir/robocap-$shape.rbl" ]] || { echo "error: robocap-layouts wrote no robocap-$shape.rbl" >&2; exit 1; }
done

ssh "$MAC_HOST" "mkdir -p '$IOS_DIR/Resources/viewer/npm' '$IOS_DIR/build' '$MAC_DIR/scripts/ios'"
rsync -a "$repo/scripts/ios/" "${MAC_HOST}:${MAC_DIR}/scripts/ios/"
rsync -av --delete --exclude 'build/' --exclude '*.xcodeproj/' --exclude 'Info.plist' \
    --exclude 'Signing.local.xcconfig' --exclude 'Resources/viewer/npm/' --exclude 'Resources/viewer/layouts/' \
    "$here/ios/" "${MAC_HOST}:${IOS_DIR}/"
rsync -a --delete "$layouts_dir/" "${MAC_HOST}:${IOS_DIR}/Resources/viewer/layouts/"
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
