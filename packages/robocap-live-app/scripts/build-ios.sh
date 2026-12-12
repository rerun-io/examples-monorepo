#!/usr/bin/env bash
# Sync RoboCapLive Xcode project to the Mac mini (/Volumes/cvbuild/robocap-ipad/ios),
# stage the canonical Rerun 0.44 web viewer assets, run xcodegen + xcodebuild inside a
# Mac mini Paseo Aqua terminal (so the logged-in login keychain signs the app), and
# optionally install onto Pablo's iPad mini A20 Pro.
#
# Usage: scripts/build-ios.sh [--install] [--debug|--release]
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MAC_HOST=${MAC_HOST:-mac-mini}
MAC_DIR=${MAC_DIR:-/Volumes/cvbuild/robocap-ipad/ios}
IPAD_UDID=${IPAD_UDID:-00008160-001E28D011400036}
# DataForge's phone blueprint (robocap_live_display --phone-blueprint), bundled next to the viewer.
PHONE_RBL=${PHONE_RBL:-/tmp/rr-live/robocap-phone.rbl}
# The canonical web viewer's npm/ (on the Mac): build it with the zero-copy patch (canonical-viewer-web-build) and copy it there.
VIEWER_NPM=${VIEWER_NPM:-/tmp/rl-web/npm}
CONFIG=Release
INSTALL=0

for arg in "$@"; do
    case "$arg" in
        --install) INSTALL=1 ;;
        --debug) CONFIG=Debug ;;
        --release) CONFIG=Release ;;
        *) echo "unknown arg: $arg" >&2; exit 2 ;;
    esac
done

echo "== Syncing ios/ -> ${MAC_HOST}:${MAC_DIR}"
ssh "$MAC_HOST" "mkdir -p '$MAC_DIR'"
rsync -av --delete \
    --exclude 'build/' \
    --exclude '*.xcodeproj/' \
    --exclude 'Signing.local.xcconfig' \
    --exclude 'Resources/viewer/npm/' \
    --exclude 'Resources/viewer/robocap-phone.rbl' \
    "$here/ios/" "${MAC_HOST}:${MAC_DIR}/"

if [[ -f "$PHONE_RBL" ]]; then
    rsync -a "$PHONE_RBL" "${MAC_HOST}:${MAC_DIR}/Resources/viewer/robocap-phone.rbl"
else
    echo "warning: $PHONE_RBL missing; the phone layout falls back to the recording's blueprint" >&2
fi

echo "== Staging signing + canonical Rerun web viewer + building (${CONFIG}) in Aqua on ${MAC_HOST}"
ssh "$MAC_HOST" "bash -lc '
set -euo pipefail
export PATH=\"\$HOME/.local/bin:\$HOME/.pixi/bin:/opt/homebrew/bin:\$PATH\"
cd \"$MAC_DIR\"
if [[ ! -f Signing.local.xcconfig ]]; then
    cp /Volumes/srprof/ios-native/repo/ios-native/Signing.local.xcconfig Signing.local.xcconfig
fi
mkdir -p Resources/viewer/npm
rsync -a --delete $VIEWER_NPM/ Resources/viewer/npm/
xcodegen generate

LOG=\"$MAC_DIR/build/xcodebuild.log\"
DONE=\"$MAC_DIR/build/xcodebuild.rc\"
mkdir -p \"$MAC_DIR/build\"
rm -f \"\$LOG\" \"\$DONE\"

cat > \"$MAC_DIR/build/run-build.sh\" <<\"EOF\"
#!/bin/zsh
set -u
export PATH=\"\$HOME/.local/bin:\$HOME/.pixi/bin:/opt/homebrew/bin:\$PATH\"
cd \"$MAC_DIR\"
xcodebuild \\
    -project RoboCapLive.xcodeproj \\
    -scheme RoboCapLive \\
    -configuration $CONFIG \\
    -destination id=$IPAD_UDID \\
    -derivedDataPath build/dd \\
    -allowProvisioningUpdates \\
    -allowProvisioningDeviceRegistration \\
    build > \"$MAC_DIR/build/xcodebuild.log\" 2>&1
RC=\$?
echo \"\$RC\" > \"$MAC_DIR/build/xcodebuild.rc\"
EOF
chmod +x \"$MAC_DIR/build/run-build.sh\"

TID=\$(paseo terminal create --cwd \"$MAC_DIR\" --name robocap-ios-build --json | python3 -c \"import sys,json; print(json.load(sys.stdin)[\\\"id\\\"])\")
trap \"paseo terminal kill \$TID >/dev/null 2>&1 || true\" EXIT
paseo terminal send-keys \"\$TID\" \"bash $MAC_DIR/build/run-build.sh\" Enter
while [[ ! -f \"\$DONE\" ]]; do
    sleep 2
done
RC=\$(cat \"\$DONE\")
tail -n 60 \"\$LOG\"
if [[ \"\$RC\" != \"0\" ]]; then
    echo \"=== ERRORS ===\"
    grep -E \"error:|BUILD FAILED\" \"\$LOG\" | tail -n 30 || true
    exit \"\$RC\"
fi
'"

if (( INSTALL )); then
    echo "== Installing RoboCapLive.app onto iPad ($IPAD_UDID)"
    ssh "$MAC_HOST" "xcrun devicectl device install app --device '$IPAD_UDID' '$MAC_DIR/build/dd/Build/Products/${CONFIG}-iphoneos/RoboCapLive.app'"
fi
